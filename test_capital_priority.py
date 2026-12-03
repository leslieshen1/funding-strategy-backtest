"""Regression tests for the two sleeves sharing cash, margin and borrowed coins."""
import copy
import unittest
from decimal import Decimal as D

from capital_priority import plan, replay
from capital_scenarios import checkpoints, initial


def run(batch):
    return plan(batch['account'], batch['signals'], 1000)


def basket(result):
    return sum(row['funded_target_u'] for row in result['positive'].values())


def case(n):
    return list(checkpoints())[n][1]


def tick(batch, number):
    data = copy.deepcopy(batch)
    time = 1000 + number * 1000
    for obj in data.values():
        obj.update(snapshot_id=str(number), as_of_ms=time, valid_until_ms=time + 1000)
    return dict(decision_ms=time, **data)


class CapitalPriorityTests(unittest.TestCase):
    def test_receipts_not_requests_and_native_units(self):
        b = case(1)
        c = b['account']['coins']['EXAMPLE']
        self.assertEqual(run(case(0))['negative']['EXAMPLE']['funded_total_qty'], 0)
        self.assertEqual(run(b)['negative']['EXAMPLE']['funded_total_qty'], 1000000)
        c.update(returned_qty=150000, perp_mark_per_native_u=10)
        b['account']['additional_negative_room_u'] = 7999
        self.assertEqual(run(b)['negative']['EXAMPLE']['funded_total_qty'], 799)

    def test_zero_portfolio_room_does_not_starve_positive(self):
        b = case(1)
        b['account']['additional_negative_room_u'] = 0
        r = run(b)
        self.assertEqual(r['negative']['EXAMPLE']['portfolio_limited_qty'], 1000000)
        self.assertEqual(basket(r), basket(run(initial())))

    def test_headrooms_are_overlapping(self):
        b = initial()
        r = run(b)
        self.assertLessEqual(basket(r) * D('1.4'), 20000000)
        self.assertGreater(basket(r), 14285714)
        self.assertTrue(all(v >= 0 for v in r['incremental_room_u'].values()))

    def test_negative_releases_settle_before_reuse(self):
        waiting = run(case(2))
        coin = waiting['negative']['EXAMPLE']
        self.assertEqual(coin['funded_total_qty'], 769230)
        self.assertEqual(coin['conditional_qty_after_settlement'], 1230770)
        self.assertEqual(waiting['positive_switch_trim_u'], 2500000)
        self.assertEqual(waiting['closing_credit_used_now_u'], 0)
        self.assertEqual(run(case(3))['status'], 'WAIT_FRESH_RECONCILED_SNAPSHOT')
        self.assertEqual(run(case(4))['negative']['EXAMPLE']['funded_total_qty'], 2000000)

    def test_unprofitable_rotation(self):
        b = case(2)
        b['account']['positive']['switch_cost_and_foregone_per_u'] = '1'
        r = run(b)
        self.assertEqual(r['positive_switch_trim_u'], 0)
        self.assertEqual(r['negative']['EXAMPLE']['conditional_qty_after_settlement'], 0)

    def test_pending_positive_switch_keeps_shared_margin_for_better_coin(self):
        b = case(2)
        a, signals = b['account'], b['signals']['negative']
        a['wallets']['secondary'] = {'pool': 'independent', 'headroom': 5000000, 'senior': 0}
        a['pool_headroom']['independent'] = 5000000
        a['coins']['SECOND'] = dict(a['coins']['EXAMPLE'], cash_wallet='secondary')
        signals['SECOND'] = dict(signals['EXAMPLE'], expected_net_per_coin='0.02')
        r = run(b)
        first, second = r['negative']['EXAMPLE'], r['negative']['SECOND']
        self.assertEqual(first['funded_total_qty'] + first['conditional_qty_after_settlement'], 2000000)
        available_margin = D(1000000) + r['positive_switch_trim_u'] * D('0.4')
        promised = sum(row['funded_total_qty'] + row.get('conditional_qty_after_settlement', 0)
                       for row in (first, second))
        self.assertLessEqual(promised, available_margin)

    def test_unavailable_wallet_cannot_force_a_useless_trim(self):
        b = case(2)
        a = b['account']
        a['wallets']['remote'] = {'pool': 'elsewhere', 'headroom': 0, 'senior': 0}
        a['pool_headroom']['elsewhere'] = 0
        a['coins']['EXAMPLE']['cash_wallet'] = 'remote'
        r = run(b)
        self.assertEqual(r['positive_switch_trim_u'], 0)
        self.assertEqual(r['negative']['EXAMPLE']['funded_total_qty'], 0)

    def test_reserve_next_negative_slice(self):
        b = case(4)
        r = run(b)
        c = r['negative']['EXAMPLE']
        self.assertEqual(c['next_slice_reserved_qty'], 500000)
        b['account']['additional_negative_room_u'] = 2000001
        self.assertEqual(run(b)['negative']['EXAMPLE']['next_slice_reserved_qty'], 1)

    def test_negative_edge_is_local_to_that_coin(self):
        b = case(1)
        b['account']['coins']['BAD'] = copy.deepcopy(b['account']['coins']['EXAMPLE'])
        b['signals']['negative']['BAD'] = dict(b['signals']['negative']['EXAMPLE'],
                                               expected_net_per_coin='-0.01')
        r = run(b)
        self.assertEqual(r['negative']['EXAMPLE']['funded_total_qty'], 1000000)
        self.assertEqual(r['negative']['BAD']['funded_total_qty'], 0)
        b['signals']['negative']['BAD']['expected_net_per_coin'] = 'NaN'
        with self.assertRaises(ValueError):
            run(b)

    def test_recall_before_new_risk_even_when_signal_expired(self):
        b = case(5)
        b['signals']['valid_until_ms'] = 1000
        r = run(b)
        c = r['negative']['EXAMPLE']
        self.assertEqual(r['status'], 'REPAIR_FIRST')
        self.assertEqual((c['return_from_inventory_qty'], c['recall_buyback_qty'],
                          c['funded_total_qty']), (1000000, 800000, 1200000))
        self.assertEqual(r['positive_safety_trim_u'], D('606060.61'))
        self.assertFalse(r['signal_fresh'])

    def test_equivalence_of_shared_control_for_both_versions(self):
        b = case(2)
        expected = run(b)
        for source in b.values():
            source['version'] = 'V1'
        self.assertEqual(expected['negative'], run(b)['negative'])
        self.assertEqual(expected['positive'], run(b)['positive'])

    def test_lots_gates_no_positive_edge_and_future_signal(self):
        b = case(1)
        p = b['signals']['negative']['EXAMPLE']
        p.update(increase_allowed=False)
        self.assertEqual(run(b)['negative']['EXAMPLE']['funded_total_qty'], 0)
        p.update(increase_allowed=True, expected_net_per_coin='0', desired_qty=2123)
        self.assertEqual(run(b)['negative']['EXAMPLE']['funded_total_qty'], 0)
        p['expected_net_per_coin'] = '0.05'
        b['account']['coins']['EXAMPLE']['common_step_qty'] = 1000
        self.assertEqual(run(b)['negative']['EXAMPLE']['funded_total_qty'], 2000)
        b['signals']['as_of_ms'] = 1001
        self.assertEqual(run(b)['status'], 'HOLD_STALE_SIGNAL')

    def test_risk_quotes_cannot_be_synthesized(self):
        b = case(5)
        b['account']['coins']['EXAMPLE']['buyback_quote_depth_qty'] = 1999999
        r = run(b)
        self.assertIn('UNCOVERED_BUYBACK:EXAMPLE', r['issues'])
        self.assertEqual(r['status'], 'RISK_REVIEW')
        b = case(1)
        b['account']['coins']['EXAMPLE']['buyback_quote_depth_qty'] = 501
        self.assertEqual(run(b)['negative']['EXAMPLE']['funded_total_qty'], 501)

    def test_incomplete_position_or_mismatch(self):
        b = initial()
        b['account']['complete_positions'] = False
        self.assertEqual(run(b)['positive'], {})
        b['account']['complete_positions'] = True
        b['account']['coins']['EXAMPLE']['perp_long_native_qty'] = 1
        self.assertEqual(run(b)['status'], 'RISK_REVIEW')
        b['signals']['snapshot_id'] = 'wrong'
        with self.assertRaises(ValueError):
            run(b)

    def test_signal_trim_beyond_exit_depth_is_disclosed(self):
        b = case(2)
        b['signals']['positive'] = {'BTC': 0, 'WBETH': 0}
        b['account']['positive']['confirmed_exit_capacity_u'] = 125000
        r = run(b)
        self.assertEqual(r['positive_signal_trim_observable_now_u'], 125000)
        self.assertEqual(r['positive_signal_trim_outside_depth_u'], 12875000)

    def test_replay_debt_cannot_disappear_or_regress(self):
        prev = tick(case(1), 1)
        for change in ('drop', 'revise'):
            nxt = tick(case(1), 2)
            if change == 'drop':
                nxt['account']['coins'].clear()
            else:
                nxt['account']['coins']['EXAMPLE']['received_qty'] -= 1
            with self.assertRaises(ValueError):
                replay([prev, nxt])
        with self.assertRaises(ValueError):
            replay([prev, prev])

    def test_replay_pending_snapshot_does_not_advance_receipts(self):
        r = replay([tick(case(1), 1), tick(case(3), 2), tick(case(1), 3)])
        self.assertEqual([x['status'] for x in r], ['OK', 'WAIT_FRESH_RECONCILED_SNAPSHOT', 'OK'])
        self.assertTrue(all(x['submission_allowed'] is False for x in r))


if __name__ == '__main__':
    unittest.main()
