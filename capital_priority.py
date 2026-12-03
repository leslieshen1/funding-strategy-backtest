"""Offline allocation of confirmed inventory and stressed wallet headroom. No publisher."""
import argparse
import copy
import json
import sys
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path

ZERO = Decimal(0)
ONE = Decimal(1)


def finite(value):
    if isinstance(value, bool):
        raise ValueError("boolean amount")
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError('a finite number is required')
    return result


def amount(value):
    result = finite(value)
    if result < 0:
        raise ValueError("a finite nonnegative amount is required")
    return result


def positive(value):
    result = amount(value)
    if result == 0:
        raise ValueError("a positive amount is required")
    return result


def lots(qty, step):
    return (qty / step).to_integral_value(rounding=ROUND_FLOOR) * step


def use(room, rates, quantity):
    for key, rate in rates.items():
        room[key] -= quantity * rate


def capacity(room, rates):
    return min(max(ZERO, room[key]) / rate for key, rate in rates.items() if rate > 0)


def wallet_rates(wallets, cash_wallet, cash, margin_wallet, margin):
    # A physical U can support a wallet limit and a shared-pool limit simultaneously.
    rates = {}
    for name, value in [(cash_wallet, cash), (margin_wallet, margin)]:
        for key in ['wallet/' + name, 'pool/' + wallets[name]['pool']]:
            rates[key] = rates.get(key, ZERO) + value
    return rates


def release_for(room, requirement, releases, max_exit):
    """Minimum paired positive notional whose confirmed net proceeds cover the deficit."""
    wanted = ZERO
    possible = True
    for key in room:
        deficit = max(ZERO, requirement.get(key, ZERO) - room[key])
        rate = releases.get(key, ZERO)
        if deficit and rate == 0:
            possible = False
        elif deficit:
            wanted = max(wanted, deficit / rate)
    # U notional is budgeted to cents. Never overstate what a sub-cent release will fund.
    rounded = wanted.quantize(Decimal('.01'), rounding=ROUND_CEILING)
    return min(rounded, max_exit), possible and rounded <= max_exit


def allocation(s, decision_ms):
    if s['version'] not in ('V1', 'V2') or not s['snapshot_id']:
        raise ValueError('unknown version or missing snapshot identity')
    out = {'version': s['version'], 'snapshot_id': s['snapshot_id'],
           'submission_allowed': False, 'status': 'OK', 'negative': {}, 'positive': {}}
    if not all(type(t) is int for t in (s['as_of_ms'], decision_ms, s['valid_until_ms'])):
        raise ValueError('invalid snapshot time')
    if (not s['as_of_ms'] <= decision_ms < s['valid_until_ms']
            or s['reconciled'] is not True or s['pending'] is not False):
        return {**out, 'status': 'WAIT_FRESH_RECONCILED_SNAPSHOT',
                'recalls_to_review': {c: amount(a['recall_qty']) for c, a in s['coins'].items()
                                      if amount(a['recall_qty']) > 0}}
    wallets = s['wallets']
    # Headroom is incremental to current positions. "senior" excludes the native
    # buyback liability calculated below and includes earmarks for the next decision.
    room = {'pool/' + k: amount(v) for k, v in s['pool_headroom'].items()}
    for k, w in wallets.items():
        room['wallet/' + k] = amount(w['headroom'])
    for k, w in wallets.items():
        use(room, wallet_rates(wallets, k, ONE, k, ZERO), amount(w['senior']))

    basket = s['positive']
    entry = wallet_rates(wallets, basket['cash_wallet'], positive(basket['entry_cash_per_u']),
                         basket['margin_wallet'], positive(basket['entry_margin_per_u']))
    if amount(basket['entry_cash_per_u']) < ONE:
        raise ValueError('positive spot purchases must be cash-funded')
    release = wallet_rates(wallets, basket['cash_wallet'], amount(basket['release_cash_per_u']),
                           basket['margin_wallet'], amount(basket['release_margin_per_u']))
    if amount(basket['release_cash_per_u']) > ONE:
        raise ValueError('positive sale proceeds exceed notional')
    held = {k: amount(v['held_u']) for k, v in basket['assets'].items()}
    desired = {k: amount(v['desired_u']) for k, v in basket['assets'].items()}
    kept = {k: min(held[k], desired[k]) for k in held}
    ordinary_trim = sum(held[k] - kept[k] for k in held)
    exit_cap = min(sum(held.values()), amount(basket['confirmed_exit_capacity_u']))
    room['negative/additional_notional'] = amount(s['additional_negative_room_u'])
    opportunities = []
    standby = []
    issues = []
    if basket['hedges_reconciled'] is not True:
        issues.append('POSITIVE_HEDGE_MISMATCH')
    for coin, a in sorted(s['coins'].items()):
        owed = amount(a['received_qty']) - amount(a['returned_qty'])
        sold = amount(a['sold_qty'])
        recall = amount(a['recall_qty'])
        if not ZERO <= sold <= owed or recall > owed:
            raise ValueError('invalid confirmed inventory: ' + coin)
        free = min(amount(a['free_owned_by_strategy_qty']), owed - sold)
        step = positive(a['common_step_qty'])
        tolerance = amount(a['hedge_tolerance_qty'])
        if tolerance >= step or abs(amount(a['perp_long_native_qty']) - sold) > tolerance:
            issues.append('NEGATIVE_HEDGE_MISMATCH:' + coin)
        # Repay every outstanding native coin under stress. Locked collateral
        # cannot be treated as a coin immediately available to return.
        missing_native = owed - free
        quote_missing = a['stress_buyback_cash_per_coin'] is None or a['buyback_quote_depth_qty'] is None
        buyback = ZERO if quote_missing else amount(a['stress_buyback_cash_per_coin'])
        depth = ZERO if quote_missing else amount(a['buyback_quote_depth_qty'])
        if missing_native and (not buyback or missing_native > depth):
            issues.append('UNCOVERED_BUYBACK:' + coin)
        reserve_rates = wallet_rates(wallets, a['cash_wallet'], buyback, a['margin_wallet'], ZERO)
        use(room, reserve_rates, missing_native)
        need_to_buy = max(ZERO, recall - free)
        cover = min(sold, need_to_buy)
        desired_qty = sold if a['desired_qty'] is None else amount(a['desired_qty'])
        ceiling = max(ZERO, sold - cover) if recall else sold + free
        inventory_ceiling = ceiling
        ceiling = min(ceiling, sold + (max(ZERO, depth - missing_native) if buyback else ZERO))
        if a['increase_allowed'] is not True:
            ceiling = min(ceiling, sold)
        target = min(ceiling, desired_qty)
        allowed = min(sold, target)
        if allowed < sold:
            allowed = lots(allowed, step)
        out['negative'][coin] = {
            'outstanding_qty': owed, 'free_qty': free, 'desired_qty': desired_qty,
            'funded_total_qty': allowed, 'coin_limited_qty': max(ZERO, desired_qty - (sold + free)) if not recall else ZERO,
            'return_from_inventory_qty': min(recall, free), 'recall_buyback_qty': need_to_buy,
            'unquoted_additional_qty': max(ZERO, min(desired_qty, inventory_ceiling) -
                                           (sold + (max(ZERO, depth - missing_native) if buyback else ZERO))),
            'blocked_or_reserved_native_qty': owed - sold - free,
            'pending_borrow_credited_qty': ZERO, 'waiting_for_funds_qty': ZERO}
        wanted = lots(max(ZERO, target - sold), step)
        horizon = max(ZERO, min(ceiling, amount(a['next_total_qty'])) - max(sold, target))
        if not (wanted or horizon):
            continue
        margin = positive(a['incremental_margin_per_coin'])
        cash = buyback + amount(a['entry_cash_cost_per_coin'])
        rates = wallet_rates(wallets, a['cash_wallet'], cash, a['margin_wallet'], margin)
        rates['negative/additional_notional'] = positive(a['perp_mark_per_native_u'])
        net = finite(a['expected_net_per_coin'])
        if net <= 0:
            out['negative'][coin]['no_positive_edge_qty'] = wanted
            continue
        standby.append((net / (cash + margin), coin, rates, step, horizon))
        if wanted:
            opportunities.append((net / (cash + margin), coin, wanted, step, rates, net))

    if issues:
        return {**out, 'status': 'RISK_REVIEW', 'issues': issues,
                'negative': {key: {**row, 'funded_total_qty': min(row['funded_total_qty'], amount(s['coins'][key]['sold_qty']))}
                             for key, row in out['negative'].items()},
                'recalls_to_review': {c: amount(a['recall_qty']) for c, a in s['coins'].items()
                                      if amount(a['recall_qty']) > 0}}

    # Current room never receives the proceeds of a target. The separate projected
    # account is used solely to decide whether to trim the positive basket.
    virtual = room.copy()
    use(virtual, release, -min(ordinary_trim, exit_cap))
    remaining_exit = max(ZERO, exit_cap - ordinary_trim)
    safety_trim, safe_after_trim = release_for(virtual, {}, release, remaining_exit)
    use(virtual, release, -safety_trim)
    remaining_exit -= safety_trim
    safety_deficit = {k: -v for k, v in room.items() if v < 0}
    if safety_deficit:
        out['status'] = 'REPAIR_FIRST'
    switch_trim = ZERO
    negative_unfunded = False
    for _, coin, wanted, step, rates, net in sorted(opportunities, key=lambda o: (-o[0], o[1])):
        notional_key = 'negative/additional_notional'
        admitted = lots(min(wanted, max(ZERO, virtual[notional_key]) / rates[notional_key]), step)
        row = out['negative'][coin]
        row['portfolio_limited_qty'] = wanted - admitted
        wanted = admitted
        now = ZERO if safety_deficit else lots(min(wanted, capacity(room, rates), capacity(virtual, rates)), step)
        use(room, rates, now)
        use(virtual, rates, now)
        row['funded_total_qty'] += now
        residual = wanted - now
        row['waiting_for_funds_qty'] = residual
        negative_unfunded |= bool(row['portfolio_limited_qty'])
        if not residual:
            continue
        negative_unfunded = True
        if safety_deficit:
            continue
        # Plan only a switch that can finance additional negative quantity within the
        # observation window, after reserving all higher-priority opportunities.
        already = lots(min(residual, capacity(virtual, rates)), step)
        use(virtual, rates, already)
        after_exit = virtual.copy()
        use(after_exit, release, -remaining_exit)
        gain_qty = lots(min(residual - already, capacity(after_exit, rates)), step)
        if gain_qty:
            trim, possible = release_for(virtual, {k: v * gain_qty for k, v in rates.items()},
                                         release, remaining_exit)
            if possible and net * gain_qty > trim * amount(basket['switch_cost_and_foregone_per_u']):
                use(virtual, release, -trim)
                use(virtual, rates, gain_qty)
                switch_trim += trim
                remaining_exit -= trim
            else:
                gain_qty = ZERO
        row['conditional_qty_after_settlement'] = already + gain_qty

    extra_trim = safety_trim + switch_trim
    kept_total = sum(kept.values())
    if kept_total and extra_trim:
        kept = {k: v * (ONE - extra_trim / kept_total) for k, v in kept.items()}
    increases = {k: max(ZERO, desired[k] - held[k]) for k in held}
    # Only lend the positive sleeve resources left over after negative reservations.
    # An unfilled qualified candidate reserves the resources it still requires;
    # unrelated wallets can still support positive positions.
    residual_room = room.copy()
    for _, coin, _, _, rates, _ in opportunities:
        contingent = out['negative'][coin].get('conditional_qty_after_settlement', ZERO)
        use(residual_room, rates, contingent)
    for _, coin, rates, step, horizon in sorted(standby, key=lambda o: (-o[0], o[1])):
        reserved_qty = lots(min(horizon, capacity(residual_room, rates)), step)
        use(residual_room, rates, reserved_qty)
        out['negative'][coin]['next_slice_reserved_qty'] = reserved_qty
    can_add = (not safety_deficit and not extra_trim
               and all(residual_room[k] > 0 for k in entry if entry[k] > 0))
    incremental = min(sum(increases.values()), capacity(residual_room, entry)) if can_add else ZERO
    scale = incremental / sum(increases.values()) if incremental else ZERO
    out['positive'] = {k: {'held_u': held[k], 'funded_target_u': kept[k] + increases[k] * scale}
                       for k in held}
    for row in out['positive'].values():
        if row['funded_target_u'] != row['held_u']:
            row['funded_target_u'] = lots(row['funded_target_u'], Decimal('0.01'))
    applied_increase = sum(max(ZERO, row['funded_target_u'] - row['held_u'])
                           for row in out['positive'].values())
    use(room, entry, applied_increase)
    if out['status'] == 'OK' and negative_unfunded:
        out['status'] = 'NEGATIVE_CAPITAL_LIMITED'
    out.update(safety_deficit_u=safety_deficit, positive_safety_trim_u=safety_trim,
               positive_switch_trim_u=switch_trim, positive_signal_trim_u=ordinary_trim,
               positive_signal_trim_observable_now_u=min(ordinary_trim, exit_cap),
               positive_signal_trim_outside_depth_u=max(ZERO, ordinary_trim - exit_cap),
               safety_deficit_fully_releasable=safe_after_trim, closing_credit_used_now_u=ZERO,
               incremental_room_u=room)
    return out



def plan(account, signals, decision_ms):
    """Bind a signal to actual positions and its decision window before applying limits."""
    state = copy.deepcopy(account)
    if not state['snapshot_id'] or state['version'] not in ('V1', 'V2'):
        raise ValueError('invalid account/version identity')
    if signals['version'] != state['version'] or signals['snapshot_id'] != state['snapshot_id']:
        raise ValueError('signals do not match the account snapshot and policy')
    for source in (state, signals):
        if not all(type(source[k]) is int for k in ('as_of_ms', 'valid_until_ms')):
            raise ValueError('invalid time in account or signals')
    fresh = signals['as_of_ms'] <= decision_ms < signals['valid_until_ms']
    state['reconciled'] = state['reconciled'] is True and state['complete_positions'] is True
    for key, coin in state['coins'].items():
        proposal = signals['negative'].get(key) if fresh else None
        coin.update(desired_qty=None, next_total_qty=0, expected_net_per_coin=0, increase_allowed=False)
        if proposal is not None:
            coin.update({k: proposal[k] for k in ('desired_qty', 'next_total_qty',
                                                  'expected_net_per_coin', 'increase_allowed')})
    basket = state['positive']['assets']
    if set(signals['positive']) - set(basket):
        raise ValueError('positive target missing its confirmed position and wallet')
    for key, row in basket.items():
        row['desired_u'] = signals['positive'].get(key, row['held_u']) if fresh else row['held_u']
    result = allocation(state, decision_ms)
    if not fresh and result['status'] == 'OK':
        result['status'] = 'HOLD_STALE_SIGNAL'
    result['signal_fresh'] = fresh
    # Candidates without an account row never manufacture a tradeable balance.
    result['unconfirmed_inventory_candidates'] = sorted(set(signals['negative']) - set(state['coins'])) if fresh else []
    return result


def replay(records):
    """Replay one policy in decision order. Only reconciled snapshots advance the borrow ledger."""
    seen = set()
    ledger = {}
    last_time = None
    last_snapshot_time = None
    version = None
    rows = []
    for record in records:
        account, decision = record['account'], record['decision_ms']
        identity = account['snapshot_id']
        if last_time is not None and decision <= last_time:
            raise ValueError('replay decision times must increase')
        if identity in seen or (version is not None and account['version'] != version):
            raise ValueError('duplicate snapshot or mixed replay policy')
        result = plan(account, record['signals'], decision)
        if result['status'] != 'WAIT_FRESH_RECONCILED_SNAPSHOT':
            if last_snapshot_time is not None and account['as_of_ms'] <= last_snapshot_time:
                raise ValueError('reconciled account times must increase')
            for coin, (received, returned) in ledger.items():
                now = account['coins'].get(coin)
                if now is None:
                    if received > returned:
                        raise ValueError('outstanding native debt disappeared: ' + coin)
                elif amount(now['received_qty']) < received or amount(now['returned_qty']) < returned:
                    raise ValueError('confirmed cumulative receipts or returns regressed: ' + coin)
            for coin, data in account['coins'].items():
                ledger[coin] = (amount(data['received_qty']), amount(data['returned_qty']))
            last_snapshot_time = account['as_of_ms']
        seen.add(identity)
        version, last_time = account['version'], decision
        rows.append(result)
    if not rows:
        raise ValueError('empty account replay')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--at-ms', type=int, help='historical decision time for one snapshot')
    mode.add_argument('--timeline', action='store_true', help='replay JSON Lines with decision_ms')
    args = parser.parse_args()
    try:
        with args.snapshot.open() as source:
            if args.timeline:
                output = replay(json.loads(line, parse_float=Decimal) for line in source if line.strip())
            else:
                batch = json.load(source, parse_float=Decimal)
                output = plan(batch['account'], batch['signals'], args.at_ms)
    except (ValueError, KeyError, TypeError, ArithmeticError, OSError) as exc:
        print(json.dumps({'status': 'INVALID_INPUT', 'submission_allowed': False, 'error': str(exc)}))
        return 2
    print(json.dumps(output, indent=2, default=str, allow_nan=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
