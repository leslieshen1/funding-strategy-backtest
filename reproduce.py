"""Replay the packaged funding study into a fresh directory or list result producers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
GRIDS = {'core': 27, 'exit': 4, 'cap': 6}
GRID_FILES = [f'DEEPNEG_{part}_gbdt.jsonl' for part in GRIDS]
WF = 'wf.py ' + ' '.join('results/' + name for name in GRID_FILES)
STDOUT_STEPS = {'neg_grid2_wf.py', 'final_v3_stress.py', 'add_sizing_wf.py', 'crash_exit_study.py'}
# In execution order. Outputs are paths relative to results/.
STEPS = [
    # 1. data and the report's base runs
    ('build_from_datapack.py', []),
    *[(f'run_neg.py {model}', [f'NEG_{model}_{case}.json' for case in ('main', 'oi2.5')])
      for model in ('r7', 'gbdt')],
    ('make_budget.py', []),
    ('scen_neg.py', ['NEG_scen.json']),
    ('final_numbers.py', ['FINAL_NUMBERS.csv', 'FINAL_POS_DAILY.csv']),
    ('risk_summary.py', []),
    ('tables.py', ['INCOME_DECOMPOSITION.csv', 'MARGIN_OCCUPANCY.csv', 'POSITIVE_RATIO.csv']),
    # 2. positive-leg studies of the 11-30 report
    ('deep_posrule.py', ['DEEP_POSRULE.csv']),
    ('beat_hold.py', ['BEAT_HOLD.csv']),
    ('zero_cost_baskets.py', ['ZERO_COST_BASKETS.csv']),
    ('qlock.py', ['QLOCK.csv']),
    ('extreme_pos.py', ['EXTREME_POS.csv']),
    ('explore.py select', ['EXPLORE_select.csv']),
    # 3. negative parameter surface (writes data/inc_broad_gbdt.npy, needed by neg_grid2.py)
    *[(f'deep_neg.py {part} gbdt', [name]) for part, name in zip(GRIDS, GRID_FILES)],
    (WF, ['DEEPNEG_summary.txt']),
    # 4. 12-01 .. 12-03 studies
    ('spot_collateral.py', ['SPOT_COLLATERAL.csv']),
    ('pos_entry_exit.py', ['POS_ENTRY_EXIT.csv']),
    ('positive_leverage.py', ['POSITIVE_LEVERAGE.csv']),
    ('idle_conversion.py', ['IDLE_CONVERSION.csv']),
    ('idle_conversion.py excl', ['IDLE_CONVERSION_EXCL_NEG.csv']),
    ('new_rules_combined.py', ['NEW_RULES_COMBINED.csv']),
    ('neg_grid2.py entry', ['NEGGRID2_entry.jsonl']),
    ('neg_grid2.py exit', ['NEGGRID2_exit.jsonl']),
    ('neg_grid2.py scale', ['NEGGRID2_scale.jsonl']),
    ('neg_grid2.py adds', ['NEGGRID2_adds.jsonl']),
    ('neg_grid2.py combo', ['NEGGRID2_combo.jsonl']),
    ('neg_grid2_wf.py', ['NEGGRID2_summary.txt']),
    ('pos_grid2.py panel', ['POSGRID2_panel.csv']),
    ('pos_grid2.py history', ['POSGRID2_history.csv']),
    ('final_v3.py', ['FINAL_V3.csv']),
    ('final_v3_stress.py', ['FINAL_V3_stress.txt']),
    ('add_rules_study.py', ['ADD_RULES.csv']),
    ('add_sizing_wf.py', ['ADD_SIZING_WF.txt']),
    ('pos_best.py', ['POS_BEST_panel.csv', 'POS_BEST_history.csv']),
    ('final_v4.py', ['FINAL_V4.csv', 'FINAL_V4_DAILY.csv']),
    ('final_v5_checks.py', ['FINAL_V5_CHECKS.csv', 'FINAL_V5_MONTHLY.csv']),
    ('crash_exit_study.py', ['CRASH_EXIT.txt']),
    ('test_results.py', []),
    ('capital_scenarios.py', ['CAPITAL_PRIORITY_SCENARIOS.json']),
    ('test_capital_priority.py', []),
]


def verify_pack(pack):
    manifest = json.loads((ROOT / 'datapack/MANIFEST.json').read_text())
    for name, spec in manifest['files'].items():
        digest = hashlib.sha256()
        with (pack / name).open('rb') as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != spec['sha256']:
            raise ValueError(f'Data pack checksum mismatch: {name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--list', action='store_true', help='check the reference inventory and list its commands')
    mode.add_argument('--work-dir', type=Path, help='new directory for an independent full run')
    parser.add_argument('--resume', action='store_true', help='continue in an existing work dir (skip the copy; run --from..--to)')
    parser.add_argument('--from', dest='first', type=int, default=0, help='first step index (0-based)')
    parser.add_argument('--to', dest='last', type=int, default=10**9, help='last step index (inclusive)')
    args = parser.parse_args()
    outputs = [name for _, names in STEPS for name in names]
    reference = sorted(p.name for p in (ROOT / 'results').iterdir() if p.is_file() and not p.name.startswith('.'))
    if sorted(outputs) != reference:
        missing, extra = sorted(set(outputs) - set(reference)), sorted(set(reference) - set(outputs))
        msg = f'Producer list does not match the packaged reference results (missing {missing}, unlisted {extra})'
        if args.list:
            raise ValueError(msg)
        print('warning:', msg, flush=True)
    for command, names in STEPS:
        if not (ROOT / command.split()[0]).is_file():
            raise FileNotFoundError(command.split()[0])
        if args.list:
            if command == WF or command in STDOUT_STEPS:
                print(f'python {command} > results/{names[0]}')
            else:
                print(f'python {command}', ', '.join('results/' + name for name in names), sep='    ')
    if args.list:
        return
    if not os.environ.get('DATAPACK'):
        parser.error('set DATAPACK to the unpacked binance-2y-v1 directory')
    pack = Path(os.environ['DATAPACK']).expanduser().resolve(strict=True)
    verify_pack(pack)
    work = args.work_dir.expanduser().resolve()
    if work.is_relative_to(ROOT) or work.is_relative_to(pack):
        parser.error('choose a new directory outside the checkout and the data pack')
    if not args.resume:
        work.mkdir(parents=True, exist_ok=False)
        for script in ROOT.glob('*.py'):
            shutil.copy2(script, work)
        (work / 'data').mkdir()
        (work / 'results').mkdir()
        for name in ('borrow_list.txt', 'half_spreads.csv'):
            shutil.copy2(ROOT / 'data' / name, work / 'data')
        for series in ('quarterly', 'wbeth', 'funding_btceth'):
            shutil.copytree(ROOT / 'data' / series, work / 'data' / series)
    env = os.environ.copy()
    for override in ('ENTRY_THR', 'BASIS_THR', 'EXIT_R8', 'MIRROR', 'LIVE_END', 'PANEL'):
        env.pop(override, None)
    env.update(DATAPACK=str(pack), BUDGET='inf')
    for k, (command, names) in enumerate(STEPS):
        if not (args.first <= k <= args.last):
            continue
        print(f'>>> [{k}] {command}', flush=True)
        result = subprocess.run([sys.executable, *command.split()], cwd=work, env=env,
                                check=True, stdout=subprocess.PIPE if (command == WF or command in STDOUT_STEPS) else None)
        if command == WF or command in STDOUT_STEPS:
            (work / 'results' / names[0]).write_bytes(result.stdout)
        for name in names:
            if not (work / 'results' / name).stat().st_size:
                raise ValueError(f'Empty result: {name}')
        if command.startswith('deep_neg.py'):
            grid = (work / 'results' / names[0]).read_text().splitlines()
            configs = {json.dumps(json.loads(row)['cfg'], sort_keys=True) for row in grid}
            if len(configs) != GRIDS[command.split()[1]] or len(configs) != len(grid):
                raise ValueError(f'Incomplete parameter grid: {names[0]}')
    print(f'Replayed steps {args.first}..{min(args.last, len(STEPS) - 1)} of {len(STEPS)} in {work}')


if __name__ == '__main__':
    main()
