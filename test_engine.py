"""Engine tests that can fail (added after the 12-04 blind review). Each one asserts that a rule actually moves positions,
not only that result files agree with themselves. Run: python test_engine.py   (about 2 minutes; needs data/panel.npz and data/inc_gbdt.npy)"""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import neg2y as G

INC = np.load(G.H / 'data' / 'inc_gbdt.npy').astype(float)
W0 = G.OOS0                     # a window where the k=4 rule holds several coins
W1 = G.OOS0 + 24 * 20


def _held_at(t):
    r = G.run(INC, start=W0, end=t + 1, add_mode='size_inc:4', log_from=t)
    return r['tlog'][-1]['targets']


def _cut_feed(n, t0, t1):
    """Blank coin n's perp bars t0..t1-1 in the engine's arrays; returns a restore function."""
    saved = {k: getattr(G, k)[:, n].copy() for k in ('fc', 'fc1', 'valid', 'sq1', 'fq1', 'last_fc', 'last_fc1')}
    G.fc[t0:t1, n] = np.nan; G.fc1[t0 + 1:t1 + 1, n] = np.nan
    G.valid[t0 + 1:t1 + 1, n] = False; G.sq1[t0 + 1:t1 + 1, n] = 0.0; G.fq1[t0 + 1:t1 + 1, n] = 0.0
    G.last_fc[:, n] = G.ffill2(G.fc[:, n:n + 1])[:, 0]; G.last_fc1[:, n] = G.shift(G.last_fc[:, n:n + 1], 1)[:, 0]
    def restore():
        for k, v in saved.items():
            getattr(G, k)[:, n] = v
    return restore


def test_feed_gap_keeps_position():
    """A bar or two missing is a data gap, not a delisting: the position (and the coin debt) must stay on the book (Codex review of cff8db4)."""
    t_cut = W0 + 24 * 10
    held = _held_at(t_cut - 1)
    assert held, 'no position in the test window'
    coin = max(held, key=held.get); n = G.COINS.index(coin)
    restore = _cut_feed(n, t_cut, t_cut + 1)                    # one missing hour, then the feed resumes
    try:
        r = G.run(INC, start=W0, end=t_cut + 3, add_mode='size_inc:4', log_from=t_cut)
        q_gap = r['tlog'][1]['targets'].get(coin, 0.0)          # the hour the bar is missing
        assert q_gap == held[coin], f'{coin} cut from {held[coin]:.0f} to {q_gap:.0f} by a one-hour gap'
        assert r['hits']['feed_gap_hold'] > 0 and r['forced_exits'] == 0, r['hits']
    finally:
        restore()


def test_feed_stop_settles():
    """A perp that has really stopped (final settlement known) must be closed, not frozen forever (blind review M1)."""
    t_cut = W0 + 24 * 10
    held = _held_at(t_cut)
    coin = max(held, key=held.get); n = G.COINS.index(coin)
    restore = _cut_feed(n, t_cut, G.T); was_stopped = G.contract_stopped[t_cut:, n].copy()
    G.contract_stopped[t_cut:, n] = True  # effective stop known at this hour
    try:
        r = G.run(INC, start=W0, end=W1, add_mode='size_inc:4', log_from=W1 - 1)
        assert coin not in r['tlog'][-1]['targets'], f'{coin} still held after its contract ended'
        assert r['hits']['stale_feed_close'] > 0
    finally:
        restore(); G.contract_stopped[t_cut:, n] = was_stopped


def replay_gap_fixture(*, end, missing_from, missing_to=None, recovery_close=99.0,
                       settlement_mark=None, logged=False):
    # Same market history across both branches, apart from the deliberately varied bars.
    hours = 520
    prices = np.full((hours, 1), 99.0)
    prices[missing_from:missing_to] = np.nan
    if missing_to is not None:
        prices[missing_to] = recovery_close
    events = np.zeros_like(prices)
    events[::8] = -0.002
    marks = {}
    if settlement_mark is not None:
        marks['funding_mark'] = np.full_like(prices, np.nan)
        marks['funding_mark'][200] = settlement_mark
    with TemporaryDirectory() as directory:
        path = Path(directory) / 'panel.npz'
        np.savez(path, coins=['BTCUSDT'], start='2024-11-01T00:00:00Z',
                 sc=np.full_like(prices, 100.), fc=prices, sq=np.full_like(prices, 1e6),
                 fq=np.full_like(prices, 1e6), oih=np.full_like(prices, 1e8),
                 prem=np.full_like(prices, -.01), ivh=np.where(events != 0, 8., 0.),
                 ev=events, r8=np.full_like(prices, -.002), hs_s=[.0001], hs_f=[.0001],
                 borrow=[True], **marks)
        spec = spec_from_file_location('gap_fixture_engine', G.__file__)
        module = module_from_spec(spec)
        with patch.dict('os.environ', {'PANEL': str(path)}):
            spec.loader.exec_module(module)
        try:
            return module.run(np.full_like(prices, .2), start=100, end=end,
                              add_mode='size_inc:4', log_from=100 if logged else None)
        finally:
            module.Z.close()


def test_future_outage_cannot_change_earlier_positions():
    continuous = replay_gap_fixture(end=140, missing_from=520, logged=True)
    later_outage = replay_gap_fixture(end=140, missing_from=300, logged=True)
    assert continuous['tlog'][-1]['targets']['BTCUSDT'] > 0
    assert later_outage['tlog'] == continuous['tlog']
    np.testing.assert_array_equal(later_outage['cum'], continuous['cum'])
    gap = replay_gap_fixture(end=310, missing_from=300, logged=True)
    assert gap['tlog'][-1]['targets'] == gap['tlog'][199]['targets']
    assert gap['tlog'][-1]['marks']['BTCUSDT'] == 99.
    assert gap['forced_exits'] == 0


def test_settlement_at_open_ignores_recovery_close():
    def settle(price, mark=None):
        return replay_gap_fixture(end=201, missing_from=199, missing_to=200,
                                  recovery_close=price, settlement_mark=mark)
    proxy, moved = settle(99.), settle(109.)
    assert moved['fund'] == proxy['fund'] and moved['pair'] > proxy['pair']
    assert proxy['hits']['funding_gap_proxy'] == 1
    official, official_moved = settle(99., 103.), settle(109., 103.)
    assert official['hits']['funding_gap_proxy'] == 0
    assert official['fund'] == official_moved['fund'] and official['fund'] > proxy['fund']
    assert settle(109., np.nan)['fund'] == proxy['fund']


def test_catalogue_stop_effective_time_and_relisting():
    symbol = G.COINS[0]
    base = G.S0.value // 10**6
    hour_ms = 3_600_000
    episodes = [[base, base + 20 * hour_ms + 1], [base + 25 * hour_ms, None]]
    with patch.dict(G.U[symbol], {'fut_eps': episodes}):
        stopped = G.stopped_contract_hours()[:, 0]
    assert not stopped[:21].any() and stopped[21:25].all() and not stopped[25:].any()


def test_trim_counts_net_change():
    """trim_cut counts attempts; trim_net_cut / trim_half count rounds where the position really fell / reached the kept share.
    Codex's independent count for the 20%/4h halving rule out of sample: 226 attempts, 107 net cuts, 23 to half or below."""
    r = G.run(INC, start=G.OOS0, add_mode='size_inc:4', crash_trim=(0.20, 4, 0.5))
    h = r['hits']
    assert (h['trim_fired'], h['trim_cut'], h['trim_net_cut'], h['trim_half']) == (226, 226, 107, 23), h


def test_rule_counters_fire():
    """Every optional rule must report that it fired and moved something in a volatile window; a rule that never fires is untested."""
    r = G.run(INC, start=W0, end=W0 + 24 * 120, add_mode='size_inc:4', crash_trim=(0.10, 4, 0.5), move_filter=(0.10, 4), guard_oi=True)
    h = r['hits']
    assert h['trim_fired'] >= h['trim_cut'] >= h['trim_net_cut'] >= h['trim_half'] and h['trim_net_cut'] > 0, h
    assert h['move_block'] > 0, h
    assert h['oi_guard_block'] > 0, h


def test_default_run_unchanged():
    """The fixes must not move the archived headline (k=4 negative leg, 2024-11..2026-10)."""
    r = G.run(INC, add_mode='size_inc:4'); c = r['cum']; s = G.OOS0 - G.IS0
    assert abs(c[s - 1] / 1e4 - 982.43) < 0.01 and abs((c[-1] - c[s - 1]) / 1e4 - 1560.05) < 0.01, (c[s - 1], c[-1])
    assert r['forced_exits'] == 0


def test_heat_start():
    """The income model cannot score anything before it has 500 matured outcomes; the report must disclose this (DISCLOSURES.md)."""
    first = int(np.argmax((np.isfinite(INC) & G.CAND).any(1)))
    assert first > G.IS0, 'model scores from the first in-sample hour: heat-start note in DISCLOSURES.md is stale'
    assert np.isnan(INC[G.IS0:first]).all()


if __name__ == '__main__':
    for t in [test_future_outage_cannot_change_earlier_positions, test_settlement_at_open_ignores_recovery_close,
              test_catalogue_stop_effective_time_and_relisting, test_heat_start, test_feed_gap_keeps_position, test_feed_stop_settles, test_trim_counts_net_change, test_rule_counters_fire, test_default_run_unchanged]:
        t(); print('ok', t.__name__, flush=True)
