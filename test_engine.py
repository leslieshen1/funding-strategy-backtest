"""Engine tests that can fail (added after the 12-04 blind review). Each one asserts that a rule actually moves positions,
not only that result files agree with themselves. Run: python test_engine.py   (about 2 minutes; needs data/panel.npz and data/inc_gbdt.npy)"""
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
    held = _held_at(t_cut)
    assert held, 'no position in the test window'
    coin = max(held, key=held.get); n = G.COINS.index(coin)
    restore = _cut_feed(n, t_cut, t_cut + 1)                    # one missing hour, then the feed resumes
    try:
        r = G.run(INC, start=W0, end=t_cut + 3, add_mode='size_inc:4', log_from=t_cut)
        q_gap = r['tlog'][1]['targets'].get(coin, 0.0)          # the hour the bar is missing
        assert q_gap >= 0.99 * held[coin], f'{coin} cut from {held[coin]:.0f} to {q_gap:.0f} by a one-hour gap'
        assert r['hits']['feed_gap_hold'] > 0 and r['forced_exits'] == 0, r['hits']
    finally:
        restore()


def test_feed_stop_settles():
    """A perp that has really stopped (final settlement known) must be closed, not frozen forever (blind review M1)."""
    t_cut = W0 + 24 * 10
    held = _held_at(t_cut)
    coin = max(held, key=held.get); n = G.COINS.index(coin)
    restore = _cut_feed(n, t_cut, G.T); dl0 = G.dl[n]; G.dl[n] = t_cut  # last trading hour = t_cut
    try:
        r = G.run(INC, start=W0, end=W1, add_mode='size_inc:4', log_from=W1 - 1)
        assert coin not in r['tlog'][-1]['targets'], f'{coin} still held after its contract ended'
        assert r['hits']['stale_feed_close'] > 0
    finally:
        restore(); G.dl[n] = dl0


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
    for t in [test_heat_start, test_feed_gap_keeps_position, test_feed_stop_settles, test_trim_counts_net_change, test_rule_counters_fire, test_default_run_unchanged]:
        t(); print('ok', t.__name__, flush=True)
