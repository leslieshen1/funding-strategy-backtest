"""Synthetic chronological checkpoints for the offline allocator; all monetary figures are USDT."""
import copy
import json
from pathlib import Path

from capital_priority import replay

ROOT = Path(__file__).resolve().parent


def initial():
    # Fictional wallets; cash/margin headrooms overlap under one shared risk limit.
    account = dict(version='V2', snapshot_id='demo-0', as_of_ms=1000, valid_until_ms=2000,
                   additional_negative_room_u=20000000, reconciled=True, complete_positions=True, pending=False,
                   wallets={'spot': {'pool': 'account', 'headroom': 20000000, 'senior': 0},
                            'um': {'pool': 'account', 'headroom': 10000000, 'senior': 0}},
                   pool_headroom={'account': 20000000},
                   coins={'EXAMPLE': dict(received_qty=0, returned_qty=0, sold_qty=0,
                         requested_not_settled_qty=5000000, free_owned_by_strategy_qty=0,
                         perp_long_native_qty=0, perp_mark_per_native_u=1, common_step_qty=1, hedge_tolerance_qty=0,
                         recall_qty=0, stress_buyback_cash_per_coin='1.20', buyback_quote_depth_qty=5000000,
                         cash_wallet='spot', margin_wallet='um', incremental_margin_per_coin=1,
                         entry_cash_cost_per_coin='0.01')},
                   positive=dict(cash_wallet='spot', margin_wallet='um', entry_cash_per_u=1,
                                 entry_margin_per_u='0.4', release_cash_per_u='0.99',
                                 release_margin_per_u='0.4', confirmed_exit_capacity_u=10000000,
                                 switch_cost_and_foregone_per_u='0.005', hedges_reconciled=True,
                                 assets={'BTC': {'held_u': 0}, 'WBETH': {'held_u': 0}}))
    signals = dict(version=account['version'], snapshot_id=account['snapshot_id'],
                   as_of_ms=1000, valid_until_ms=2000,
                   negative={'EXAMPLE': dict(desired_qty=2000000, next_total_qty=2500000,
                                             expected_net_per_coin='0.05', increase_allowed=True)},
                   positive={'BTC': 15000000, 'WBETH': 5000000})
    return {'account': account, 'signals': signals}


def checkpoints():
    request = initial()
    yield 'requested_only', copy.deepcopy(request)
    a = request['account']
    c = a['coins']['EXAMPLE']
    c.update(received_qty=1000000, free_owned_by_strategy_qty=1000000,
             requested_not_settled_qty=4000000)
    yield 'first_million_settled', copy.deepcopy(request)
    # An independent account checkpoint. The paired positive holdings are already open.
    c.update(received_qty=3000000, free_owned_by_strategy_qty=3000000,
             requested_not_settled_qty=2000000)
    a['wallets']['spot']['headroom'] = 1000000
    a['wallets']['um']['headroom'] = 1000000
    a['pool_headroom']['account'] = 1700000
    a['positive']['assets'] = {'BTC': {'held_u': 9750000}, 'WBETH': {'held_u': 3250000}}
    yield 'negative_opportunity_positive_already_held', copy.deepcopy(request)
    a['pending'] = True
    yield 'positive_trim_in_flight', copy.deepcopy(request)
    a['pending'] = False
    # New reconciled cash and positions, supplied by the account rather than inferred from the plan.
    a['wallets']['spot']['headroom'] = 4500000
    a['wallets']['um']['headroom'] = 2500000
    a['pool_headroom']['account'] = 5600000
    a['positive']['assets'] = {'BTC': {'held_u': 6750000}, 'WBETH': {'held_u': 2250000}}
    yield 'confirmed_funds_rechecked', copy.deepcopy(request)
    c.update(sold_qty=2000000, perp_long_native_qty=2000000, free_owned_by_strategy_qty=1000000,
             recall_qty=1800000)
    a['wallets']['spot']['headroom'] = 1800000
    yield 'partial_recall_cash_short', copy.deepcopy(request)


def main():
    records, names = [], []
    for i, (case, batch) in enumerate(checkpoints()):
        for section in batch.values():
            section.update(snapshot_id='example-' + str(i), as_of_ms=1000+1000*i,
                           valid_until_ms=2000+1000*i)
        records.append({'decision_ms': 1000+1000*i, **batch})
        names.append(case)
    results = [{'case': name, **row} for name, row in zip(names, replay(records))]
    dst = ROOT / 'results' / 'CAPITAL_PRIORITY_SCENARIOS.json'
    dst.write_text(json.dumps(results, indent=2, default=str, allow_nan=False) + '\n')
    return results


if __name__ == '__main__':
    for row in main():
        print(row['case'], row['status'])
