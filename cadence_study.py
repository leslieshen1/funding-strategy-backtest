"""How much does sending the negative-leg target every 4 hours (instead of re-deciding every hour) cost, and what does sizing by
perp volume only (instead of the thinner of spot/perp) do?  12-04 question from the live-integration thread.

All variants use V2 rules (k=4 target sizing), the same income predictions, costs and capacity unless stated. The engine is patched in
memory only; the archived engine is untouched.

  hourly          archived behaviour: every hour re-check the signal and add up to 3% of the last hour's thinner-leg volume
  4h_recheck      at each 4-hour boundary fix a plan = min(room to target, 4 x hourly step); the executor fills it at <= one hourly
                  step per hour; every hour the signal is re-checked and the unfilled plan is cancelled if the entry signal is gone.
                  Exits are evaluated hourly.
  4h_norecheck    same plan, but the unfilled plan keeps filling for the 4 hours even if the signal disappears. Exits hourly.
  4h_all          everything decided at 4-hour boundaries: plan as above without re-check, and exit locks only at boundaries.
  perp_hourly     capacity and hourly step from perp volume only (OI 5%, perp 24h volume 5%, 3% of the perp's hourly volume)
  perp_4h_recheck perp-only capacity with the 4h_recheck execution
Spot impact is still charged on spot volume (Y=1.0 x sigma x sqrt(x / spot ADV)), so perp-only sizing pays for its own spot footprint.
Usage: python cadence_study.py VARIANT [cost_mult]   (one variant per call; appends a row to results/CADENCE_STUDY.jsonl)
       python cadence_study.py --table              (prints the table)"""
import inspect, json, sys, textwrap
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent
OUT = H / 'results' / 'CADENCE_STUDY.jsonl'
VARIANTS = {
    'hourly': dict(cad=1, recheck=True, exit4=False, perp=False),
    '4h_recheck': dict(cad=4, recheck=True, exit4=False, perp=False),
    '4h_recheck_live_clock': dict(cad=4, recheck=True, exit4=False, perp=False, off=3),
    '4h_norecheck': dict(cad=4, recheck=False, exit4=False, perp=False),
    '4h_all': dict(cad=4, recheck=False, exit4=True, perp=False),
    'hourly_spread4': dict(cad=1, recheck=True, exit4=False, perp=False, spread=4),
    '4h_recheck_entry_any': dict(cad=4, recheck=True, exit4=False, perp=False, entry_any=True),
    'perp_hourly': dict(cad=1, recheck=True, exit4=False, perp=True),
    'perp_4h_recheck': dict(cad=4, recheck=True, exit4=False, perp=True),
}
LABEL = {'hourly': '每小时决策（回测原版）', '4h_recheck': '4 小时目标 + 每小时复核信号', '4h_norecheck': '4 小时目标，不复核（信号消失仍做完）',
         '4h_all': '4 小时目标，退出也每 4 小时才判断', '4h_recheck_live_clock': '同上，但按线上窗口时刻（北京 03/07/11/15/19/23 点）', '4h_recheck_entry_any': '4 小时目标 + 每小时复核，新币任意小时可入场（诊断）', 'hourly_spread4': '每小时发目标，每笔增量执行端用 4 小时匀速做完，信号消失撤未成交部分', 'perp_hourly': '按合约成交额定容量，每小时决策', 'perp_4h_recheck': '按合约成交额定容量，4 小时目标 + 每小时复核'}


def patched_run():
    sys.path.insert(0, str(H))
    import neg2y as G
    src = textwrap.dedent(inspect.getsource(G.run))

    def sub(a, b):
        nonlocal src
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    sub("    for i, t in enumerate(range(start, end)):\n",
        "    plan = np.zeros(N); split = dict(spot_part=[], perp_part=[]); pend = np.zeros((N, max(SPREAD, 1)))\n    for i, t in enumerate(range(start, end)):\n        bnd = ((t - start) % CAD == OFF % CAD)\n")
    sub("        locked |= lock_now\n", "        if EXIT4 and not bnd: lock_now = lock_now & False\n        locked |= lock_now\n")
    sub("        capt = np.minimum(oi_frac * np.nan_to_num(oi1[t]), vol_frac * np.minimum(v24s[t], v24f[t]))\n",
        "        capt = np.minimum(oi_frac * np.nan_to_num(oi1[t]), vol_frac * (v24f[t] if PERP else np.minimum(v24s[t], v24f[t])))\n")
    sub("        step = pov * np.nan_to_num(np.minimum(sq1[t], fq1[t]))\n",
        "        step = pov * np.nan_to_num(fq1[t] if PERP else np.minimum(sq1[t], fq1[t]))\n")
    sub("        add = np.where(ok, np.minimum(room, step), 0.0)\n",
        """        if CAD == 1 and SPREAD > 1:
            pend = np.where((ok & ~locked & valid[t])[:, None], pend, 0.0)                 # signal gone -> cancel what is still pending
            new = np.where(ok, np.minimum(np.maximum(0.0, room - pend.sum(1)), step), 0.0)
            pend = pend + (new / SPREAD)[:, None]                                         # each hourly increment worked over SPREAD hours
            add = pend[:, 0].copy(); pend = np.roll(pend, -1, axis=1); pend[:, -1] = 0.0
        elif CAD == 1:
            add = np.where(ok, np.minimum(room, step), 0.0)
        else:
            if bnd:
                plan = np.where(ok, np.minimum(room, CAD * step), 0.0)       # target for the next CAD hours, from data known now
            elif RECHECK:
                plan = np.where(ok, plan, 0.0)                               # signal gone -> cancel the unfilled part
            if ENTRY_ANY and not bnd:
                plan = np.where(ok & (q == 0) & (plan == 0), np.minimum(room, CAD * step), plan)
            plan = np.where(locked | ~valid[t], 0.0, plan)
            add = np.minimum(np.minimum(plan, step), room + 0.0 * plan)      # executor pace: one hourly step at most
            plan = np.maximum(0.0, plan - add)
        if add.any():
            fill = add > 0; vs = np.nan_to_num(sq1[t][fill]); split['spot_part'].extend((add[fill] / np.where(vs > 0, vs, np.nan)).tolist())
""")
    sub("    if log_from is not None: return dict(tlog=tlog,", "    if log_from is not None: return dict(split=split, tlog=tlog,")
    sub("                hourly=cum, hits=hits, forced_exits=forced)", "                hourly=cum, hits=hits, forced_exits=forced, split=split)")
    return G, src


def run_variant(name, cost_mult=1.0):
    G, src = patched_run()
    v = VARIANTS[name]
    scope = dict(vars(G), CAD=v['cad'], RECHECK=v['recheck'], EXIT4=v['exit4'], PERP=v['perp'], ENTRY_ANY=v.get('entry_any', False), SPREAD=v.get('spread', 1), OFF=v.get('off', 0))
    exec(src, scope)
    inc = np.load(H / 'data' / 'inc_gbdt.npy').astype(float)
    r = scope['run'](inc, add_mode='size_inc:4', cost_mult=cost_mult)
    c = r['cum']; s = G.OOS0 - G.IS0
    sp = np.array(r['split']['spot_part']); sp = sp[np.isfinite(sp)]
    row = dict(variant=name, cost_mult=cost_mult, is_wan=round(c[s - 1] / 1e4, 2), oos_wan=round((c[-1] - c[s - 1]) / 1e4, 2),
               two_year_wan=round(c[-1] / 1e4, 2), fund_wan=round(r['fund'] / 1e4, 2), cost_wan=round(r['cost'] / 1e4, 2),
               pair_wan=round(r['pair'] / 1e4, 2), traded_yi=round(r['traded'] / 1e8, 2), avg_ntl_wan=round(r['avg_ntl'] / 1e4, 1),
               max_ntl_wan=round(r['max_ntl'] / 1e4, 1), episodes=r['episodes'],
               add_spot_share_p50=round(float(np.median(sp)) * 100, 2) if sp.size else None,
               add_spot_share_p95=round(float(np.percentile(sp, 95)) * 100, 2) if sp.size else None)
    with OUT.open('a') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps(row, ensure_ascii=False), flush=True)


ORDER = [('hourly', 1.0), ('hourly_spread4', 1.0), ('4h_recheck', 1.0), ('4h_recheck_live_clock', 1.0), ('4h_norecheck', 1.0), ('4h_all', 1.0), ('4h_recheck_entry_any', 1.0),
         ('perp_hourly', 1.0), ('perp_4h_recheck', 1.0), ('hourly', 1.5), ('perp_hourly', 1.5)]


def table():
    rows = {}
    for line in OUT.read_text().splitlines():
        d = json.loads(line); rows[(d['variant'], d['cost_mult'])] = d
    OUT.write_text(''.join(json.dumps(rows[k], ensure_ascii=False) + '\n' for k in ORDER if k in rows))   # canonical order
    L = ['# 负向 target 下发频率与容量口径（V2，k=4）', '',
         '万 U，负向单腿模型净收益，2024-11 至 2026-10，binance-2y-v1，币安双腿，借币 2000 万。成本档"×1.5"为压力档。'
         '"单次加仓占现货成交额"是每次加仓金额 ÷ 上一小时币安现货成交额。生成：`python cadence_study.py VARIANT [cost]`，再 `--table`。', '',
         '| 方案 | 成本档 | 样本内 | 样本外 | 两年 | 相对同成本档每小时版 | 折合年化变化（4000 万分母） | 资金费 | 成本 | 平均 / 峰值仓位 | 单次加仓占现货成交额（中位 / 95 分位） |',
         '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k in ORDER:
        if k not in rows: continue
        n, cm = k; d = rows[k]; b = rows.get(('hourly', cm))
        rel = (d['two_year_wan'] / b['two_year_wan'] - 1) * 100 if b else float('nan')
        pp = (d['two_year_wan'] - b['two_year_wan']) / 4000 * 100 / 2 if b else float('nan')
        L.append(f"| {LABEL[n]} | {'基准' if cm == 1 else f'×{cm}'} | {d['is_wan']} | {d['oos_wan']} | {d['two_year_wan']} | {rel:+.1f}% | {pp:+.2f} pp | {d['fund_wan']} | {d['cost_wan']} | "
                 f"{d['avg_ntl_wan']} / {d['max_ntl_wan']} | {d['add_spot_share_p50']}% / {d['add_spot_share_p95']}% |")
    txt = '\n'.join(L) + '\n'
    (H / 'results' / 'CADENCE_STUDY.md').write_text(txt); print(txt)


if __name__ == '__main__':
    if sys.argv[1] == '--table':
        table()
    elif sys.argv[1] == '--all':                                  # full replay: every variant in canonical order, then the table
        import subprocess
        OUT.unlink(missing_ok=True)
        for n, cm in ORDER:
            subprocess.run([sys.executable, '-W', 'ignore', __file__, n, str(cm)], check=True, cwd=str(H))
        table()
    else:
        run_variant(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 1.0)
