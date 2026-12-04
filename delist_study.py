"""Sensitivity (not a bias estimate) for the delisting rule and the end-of-window borrow list (blind-review M1, corrected after Codex 12-04).

The borrow list `data/borrow_list.txt` is an end-of-window snapshot, so the 78 coins whose perp died inside the window are absent from it
and never enter the negative universe. PROTOCOL says the pool "includes those delisted during the window"; it does not. This script asks
two questions:

1. Model-free: how many coin-hours of those coins would have passed the raw entry gates (r8 < -0.10%/8h, basis <= -0.30%, 24h settled
   funding < 0) inside the window, and what did their funding/basis actually pay over the next 24 hours compared with the coins we do trade?
2. Full engine with r7 income (cheap; GBDT income cannot score those coins because it was trained with the restricted universe), with and
   without BORROW_EXTRA=1.

Run: python delist_study.py            (prints the model-free part, then shells out for the engine part)
Writes results/DELIST_STUDY.txt."""
import os, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))


def model_free():
    import neg2y as G
    fin = np.array([np.where(np.isfinite(G.fc[:, n]))[0].max() if np.isfinite(G.fc[:, n]).any() else -1 for n in range(G.N)])
    dead = fin < G.END - 72                              # no perp close in the last 72 hours of the window (not proof of the reason)
    live = G.borrow.astype(bool) & ~dead                 # the coins the frozen strategy can actually trade
    win = slice(G.IS0, G.END)
    raw = (G.r8 < -0.001) & (G.basis <= -0.003) & (G.sum24 < 0) & G.valid
    raw_w = raw[win]
    dead_hours = int(raw_w[:, dead].sum()); live_hours = int(raw_w[:, live].sum())
    cs = G.cs_ev
    fwd = np.full(cs.shape, np.nan)
    fwd[:-24] = -(cs[24:] - cs[:-24])                    # what the long perp RECEIVES over the next 24 hours (exchange rate sign flipped)
    f24 = fwd[win]
    md, ml = raw_w[:, dead], raw_w[:, live]
    fd, fl = f24[:, dead][md], f24[:, live][ml]
    return dict(coins=G.N, dead_coins=int(dead.sum()), dead_hours=dead_hours, live_hours=live_hours,
                dead_f24=float(np.nanmedian(fd)) if fd.size else float('nan'),
                live_f24=float(np.nanmedian(fl)) if fl.size else float('nan'),
                dead_mean=float(np.nanmean(fd)) if fd.size else float('nan'),
                live_mean=float(np.nanmean(fl)) if fl.size else float('nan'))


def engine(extra):
    os.environ['BORROW_EXTRA'] = '1' if extra else '0'
    import neg2y as G
    inc, _ = G.income('r7')
    out = {}
    for label, kw in [('RC2 规则', {}), ('目标加仓 k=6', dict(add_mode='size_inc:6'))]:
        r = G.run(inc, **kw); cum = r['cum']; s = G.OOS0 - G.IS0
        out[label] = dict(is_wan=float(cum[s - 1] / 1e4), oos_wan=float((cum[-1] - cum[s - 1]) / 1e4),
                          forced=int(r['forced_exits']), delist_lock=int(r['hits']['delist_lock']))
    return out


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] in ('0', '1'):
        print(repr(engine(sys.argv[1] == '1'))); sys.exit()
    eng = {}
    for extra in (False, True):
        p = subprocess.run([sys.executable, '-W', 'ignore', __file__, '1' if extra else '0'], capture_output=True, text=True, cwd=str(H), env={**os.environ})
        eng[extra] = (eval(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 and p.stdout.strip() else None, p)
    m = model_free()
    lines = ['下架币与借币清单的敏感性（盲审 M1，12-04 按 Codex 复核更正口径）', '',
             '借币清单是期末快照。面板里有一批币在窗口结束前至少 72 小时就没有合约收盘价（多半是下架，但最后一条行情本身不能证明原因），它们都不在清单里。', '',
             f"面板币数 {m['coins']}，其中这类币 {m['dead_coins']} 个；负向候选条件命中（模型无关，仅原始门槛）：",
             f"  借币清单内的币：{m['live_hours']:,} 个币·小时",
             f"  这 78 个币：{m['dead_hours']:,} 个币·小时" if m['dead_hours'] else '  下架币：0 个币·小时',
             f"接下来 24 小时永续多头收到的资金费（毛收入，正=多头收钱），中位数 / 均值：",
             f"  借币清单内：{m['live_f24']*100:.4f}% / {m['live_mean']*100:.4f}%",
             f"  这 78 个币：{m['dead_f24']*100:.4f}% / {m['dead_mean']*100:.4f}%" if m['dead_hours'] else '  下架币：无样本',
             '', '同一引擎、r7 收入模型、6 倍成本定仓，币池含 / 不含这些币（冻结的 GBDT + 4 倍版本无法直接跑：模型在受限币池上训练，不能给这些币打分）：']
    for extra, name in [(False, '仅借币清单（现行）'), (True, '加上这些币（BORROW_EXTRA=1）')]:
        d, p = eng[extra]
        if d is None:
            lines.append(f"{name}: 失败（返回码 {p.returncode}）{p.stderr.strip().splitlines()[-1] if p.stderr.strip() else ''}"); continue
        for rule, v in d.items():
            lines.append(f"{name} | {rule}: 样本内 {v['is_wan']:.2f} 万，样本外 {v['oos_wan']:.2f} 万，"
                         f"下架锁定 {v['delist_lock']} 次，强制平仓 {v['forced']} 次")
    lines += ['', '解读：这只是敏感性。r7 / 6 倍的扩池结果不能确定冻结 V2（GBDT / 4 倍）的幸存者偏差方向；要定方向，需要把这些币放进训练和打分重新做一遍 GBDT。']
    txt = '\n'.join(lines) + '\n'
    (H / 'results' / 'DELIST_STUDY.txt').write_text(txt)
    print(txt)
