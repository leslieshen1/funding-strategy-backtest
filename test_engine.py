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


def test_stale_feed_forces_exit():
    """A coin whose perp feed stops while held must be closed (blind review M1: before the fix the position froze forever)."""
    t_cut = W0 + 24 * 10
    held = _held_at(t_cut)
    assert held, 'no position in the test window'
    coin = max(held, key=held.get); n = G.COINS.index(coin)
    saved = {k: getattr(G, k)[:, n].copy() for k in ('fc', 'fc1', 'valid', 'sq1', 'fq1')}
    try:
        G.fc[t_cut:, n] = np.nan; G.fc1[t_cut + 1:, n] = np.nan
        G.valid[t_cut + 1:, n] = False; G.sq1[t_cut + 1:, n] = 0.0; G.fq1[t_cut + 1:, n] = 0.0
        r = G.run(INC, start=W0, end=W1, add_mode='size_inc:4', log_from=W1 - 1)
        assert coin not in r['tlog'][-1]['targets'], f'{coin} still held after its feed stopped'
        assert r['hits']['stale_feed_close'] > 0
    finally:
        for k, v in saved.items():
            getattr(G, k)[:, n] = v


def test_rule_counters_fire():
    """Every optional rule must report that it fired and moved something in a volatile window; a rule that never fires is untested."""
    r = G.run(INC, start=W0, end=W0 + 24 * 120, add_mode='size_inc:4', crash_trim=(0.10, 4, 0.5), move_filter=(0.10, 4), guard_oi=True)
    h = r['hits']
    assert h['trim_fired'] > 0 and h['trim_cut'] > 0, h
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
    for t in [test_heat_start, test_stale_feed_forces_exit, test_rule_counters_fire, test_default_run_unchanged]:
        t(); print('ok', t.__name__, flush=True)
