"""One atomic after-close observation/settlement cycle; never submits orders."""
from dataclasses import asdict
from datetime import date, timedelta
import json
from pathlib import Path
import numpy as np
from rl_stocks.core.contracts import canonical, digest, utcnow
from rl_stocks.data.storage.immutable import load
from rl_stocks.data.validation.bars import timestamp
from rl_stocks.environment.accounting.portfolio import Portfolio
from rl_stocks.environment.execution.simulator import Simulator, SimulationConfig
from rl_stocks.inference.bundle import FrozenPolicy
from rl_stocks.inference.shadow.features import latest_features
from rl_stocks.inference.shadow.journal import transaction, get, set_value, records
from rl_stocks.inference.shadow.protocol import read_protocol
from rl_stocks.risk.decisions import decode, GeometryError


def next_session(session):
    import exchange_calendars as xc
    day = date.fromisoformat(session)
    calendar = xc.get_calendar('XNYS', start=str(day-timedelta(days=10)),
                               end=str(day+timedelta(days=15)))
    target = calendar.next_session(session)
    return str(target.date()), calendar.session_open(target).isoformat()


def economic(bar):
    return {k: v for k, v in asdict(bar).items()
            if k not in ('retrieved_time', 'revision', 'available_time')}


def merged_bars(protocol, snapshots, now):
    """Admit only fully received batches, preserving each bar's market clock.

    The receipt time gates the entire decision. Replacing individual publication
    times with one download timestamp would erase the ordering of warmup bars.
    """
    values = {}
    campaign = digest(protocol)
    for index, path in enumerate([protocol['snapshot'], *snapshots]):
        bars, provenance = load(path)
        if index and provenance.get('kind') == 'shadow-receipt':
            if (provenance.get('campaign') != campaign
                    or provenance.get('correction_policy') != protocol.get('receipt_correction_policy')):
                raise ValueError('receipt campaign or correction policy mismatch')
            requested = timestamp(provenance['requested_at'])
            batch_time = timestamp(provenance['observed_at'])
            if not requested <= batch_time <= now or any(
                    timestamp(b.retrieved_time) > batch_time or timestamp(b.available_time) > requested
                    for b in bars):
                raise ValueError('invalid receipt completion time')
        for bar in bars:
            if bar.symbol not in protocol['required_symbols']:
                raise ValueError('unexpected snapshot symbol')
            expected = protocol['feed_contract']
            if (bar.provider, bar.feed, bar.adjustments) != (
                    expected['provider'], expected['feed'], expected['adjustments']):
                raise ValueError('provider/feed/adjustment mismatch')
            if max(timestamp(bar.retrieved_time), timestamp(bar.available_time)) > now:
                raise ValueError('future/uncompleted snapshot bar')
            key = (bar.symbol, bar.session)
            if key in values:
                if economic(values[key]) != economic(bar):
                    raise ValueError(f'revised observed history: {key}; manual audit required')
            else:
                values[key] = bar
    return sorted(values.values(), key=lambda b: (b.symbol, b.session))


def save_sim(sim):
    portfolio = asdict(sim.portfolio)
    portfolio['events'] = []  # fills are durable in the append-only session record
    return {'portfolio': portfolio, 'protection': sim.protection,
            'near_done': sim.near_done, 'last_protective_action': sim.last_protective_action}


def restore_sim(value, config):
    sim = Simulator(config)
    if value:
        sim.portfolio = Portfolio(**value['portfolio'])
        sim.protection = tuple(value['protection']) if value['protection'] else None
        sim.near_done = value['near_done']
        sim.last_protective_action = (tuple(value['last_protective_action'])
                                      if value['last_protective_action'] else None)
    return sim


def observation(policy, features, sim, price, atr=None):
    p = sim.portfolio
    equity = p.equity(price)
    if equity <= 0:
        raise ValueError('nonpositive shadow equity; manual review required')
    from rl_stocks.environment.observations.state import portfolio_state
    profile = policy.manifest['metadata'].get('observation', {}).get('profile', 'legacy')
    state = portfolio_state(sim, price, atr, profile)
    return policy.normalizer.transform(features, policy.manifest['names'])+state


def input_summary(policy, obs):
    """Describe the frozen features before the account state, without changing a decision."""
    names = policy.manifest['names']
    values = np.asarray(obs[:len(names)], dtype=float)
    if values.shape != (len(names),) or not np.isfinite(values).all():
        raise ValueError('invalid normalized input')
    maximum = int(np.argmax(np.abs(values)))
    return {'count': len(names), 'max_abs': float(abs(values[maximum])),
            'max_feature': names[maximum], 'over_five': int((np.abs(values) > 5).sum()),
            'sha256': digest(values.tolist())}


def check_previous(day, protocol):
    """Match every outstanding request to its immutable journal record."""
    accounts = {(arm['name'], s): arm['bundle_id'] for arm in protocol['arms']
                for s in protocol['symbols']}
    requests = {(d['arm'], d['symbol']): d for d in day['decisions']}
    if (set(accounts) != set(requests) or len(accounts) != len(day['decisions'])
            or any(requests[k]['bundle_id'] != v for k, v in accounts.items())):
        raise ValueError('incomplete or changed journal decisions')
    return requests


def tick(root, snapshot, *, now=None, policy_loader=FrozenPolicy):
    """Use only a previously journaled signal for this session's simulated fills."""
    root = Path(root)
    current = timestamp(now or utcnow())
    protocol = read_protocol(root)
    snapshot = str(Path(snapshot).resolve())
    with transaction(root/'journal.sqlite3') as db:
        if get(db, 'campaign') != root.name:
            raise ValueError('journal campaign mismatch')
        previous_records = records(db)
        settled = sum(bool(r['settlements']) for r in previous_records)
        if settled >= protocol['review_sessions']:
            return {'status': 'review_due', 'settled_sessions': settled}
        final = bool(previous_records) and settled + 1 == protocol['review_sessions']
        prior = check_previous(previous_records[-1], protocol) if previous_records else {}
        snapshots = get(db, 'snapshots', [])
        bars = merged_bars(protocol, [*snapshots, snapshot], current)
        by_symbol = {}
        for bar in bars:
            by_symbol.setdefault(bar.symbol, {})[bar.session] = bar
        latest = {s: max(by_symbol.get(s, {}), default='') for s in protocol['required_symbols']}
        if len(set(latest.values())) != 1:
            raise ValueError('incomplete current symbol/context coverage')
        session = next(iter(latest.values()))
        if not session:
            raise ValueError('no complete session')
        if previous_records and session == previous_records[-1]['session']:
            return {'status': 'already_recorded', 'session': session}
        if previous_records and current <= timestamp(previous_records[-1]['observed_at']):
            raise ValueError('nonmonotonic observation clock')
        if previous_records and session < previous_records[-1]['session']:
            raise ValueError('out-of-order session')
        if timestamp(protocol['not_before']) >= timestamp(by_symbol[protocol['symbols'][0]][session].event_time):
            raise ValueError('pre-registration bars are warmup only')
        following, execution_open = next_session(session)
        if current >= timestamp(execution_open):
            raise ValueError('missed next-session decision deadline; no backfilled decisions')
        for symbol in protocol['required_symbols']:
            bar = by_symbol[symbol][session]
            if (current-timestamp(bar.available_time)).total_seconds() > protocol['max_age_seconds']:
                raise ValueError(f'stale current bar: {symbol}')
        if previous_records and next_session(previous_records[-1]['session'])[0] != session:
            raise ValueError('missed observed session; manual review required, no gap execution')
        # Require continuous exchange-session context after the frozen bootstrap.
        # Gaps in the pre-existing audited archive remain part of its provenance.
        import exchange_calendars as xc
        bootstrap, _ = load(protocol['snapshot'])
        start = min(max(b.session for b in bootstrap if b.symbol == s)
                    for s in protocol['required_symbols'])
        calendar = xc.get_calendar('XNYS', start=start, end=session)
        expected = {str(s.date()): (timestamp(calendar.session_open(s).isoformat()),
                                    timestamp(calendar.session_close(s).isoformat()))
                    for s in calendar.sessions if start < str(s.date()) <= session}
        for symbol in protocol['required_symbols']:
            if not expected.keys() <= set(by_symbol[symbol]):
                raise ValueError(f'missing forward context sessions: {symbol}')
            if {s for s in by_symbol[symbol] if s > start} != expected.keys():
                raise ValueError(f'unexpected forward context sessions: {symbol}')
            for day, times in expected.items():
                bar = by_symbol[symbol][day]
                if (timestamp(bar.open_time), timestamp(bar.event_time)) != times:
                    raise ValueError('bar does not match exchange open/close')
        features_cache = {}
        policies = []
        for arm in protocol['arms']:
            manifest_path = Path(arm['bundle'])/'manifest.json'
            manifest = json.loads(manifest_path.read_text())
            if digest(manifest) != arm['manifest_sha256']:
                raise ValueError('registered manifest changed')
            policy = policy_loader(arm['bundle'], manifest['feature_schema'], protocol['feed_contract']['feed'])
            feature_key = (manifest['feature_schema'], tuple(manifest['names']),
                           digest(manifest['data_manifest']))
            if feature_key not in features_cache:
                features_cache[feature_key] = latest_features(bars, manifest, session)
            policies.append((arm, policy, features_cache[feature_key]))
        config = SimulationConfig(**protocol['simulation'])
        record = {'session': session, 'observed_at': current.isoformat(),
                  'snapshot': snapshot, 'snapshot_id': Path(snapshot).name,
                  'latest_retrieval': max(by_symbol[s][session].retrieved_time
                                          for s in protocol['required_symbols']),
                  'oldest_available': min(by_symbol[s][session].available_time
                                          for s in protocol['required_symbols']),
                  'decisions': [], 'settlements': [], 'baselines': []}
        for arm, policy, features in policies:
            for symbol in protocol['symbols']:
                key = 'stream:'+arm['name']+':'+symbol
                value = get(db, key, {})
                sim = restore_sim(value.get('sim'), config)
                bar = by_symbol[symbol][session]
                pending = value.get('pending')
                if bool(pending) != bool(previous_records):
                    raise ValueError('missing or unexpected pending decision')
                if pending:
                    committed = prior[arm['name'], symbol]
                    fields = ('decision_session', 'execution_session', 'execution_open',
                              'recorded_at', 'action', 'atr')
                    if (not value.get('sim') or pending != {k: committed[k] for k in fields}
                            or timestamp(pending['execution_open']) != timestamp(bar.open_time)):
                        raise ValueError('pending decision differs from committed action')
                    if pending['decision_session'] != previous_records[-1]['session']:
                        raise ValueError('pending decision does not match last journal session')
                    if pending['execution_session'] != session or timestamp(pending['recorded_at']) >= timestamp(bar.open_time):
                        raise ValueError('signal not recorded before matching execution open')
                    previous = by_symbol[symbol][pending['decision_session']]
                    info = sim.advance(pending['action'], previous, bar, pending['atr'])
                    info.update(source_decision_recorded_at=pending['recorded_at'],
                                arm=arm['name'], family=arm['family'], seed=arm['seed'],
                                symbol=symbol, session=session, price=bar.close,
                                events=list(sim.portfolio.events))
                    record['settlements'].append(info)
                if final:
                    set_value(db, key, {'sim': save_sim(sim), 'pending': None,
                                        'memory': value.get('memory')})
                    continue
                vector, atr = features[symbol]
                obs = observation(policy, vector, sim, bar.close, atr)
                inputs = input_summary(policy, obs)
                memory = value.get('memory')
                if policy.manifest['metadata']['algorithm'] == 'recurrent_ppo':
                    state = tuple(np.array(x, dtype=np.float32) for x in memory) if memory else None
                    action, state = policy.predict_recurrent(obs, state=state, episode_start=state is None)
                    memory = [x.tolist() for x in state]
                else:
                    action = policy.predict(obs)
                action = [float(x) for x in action]
                if len(action) != 4 or not all(np.isfinite(action)):
                    raise ValueError('invalid policy action')
                recorded = timestamp(now or utcnow())
                if recorded < current or recorded >= timestamp(execution_open):
                    raise ValueError('prediction outside next-session decision window')
                proposal = None
                rejection = None
                try:
                    proposal = asdict(decode(action, symbol, recorded.isoformat(), execution_open,
                                             bar.close, atr, sim.portfolio.equity(bar.close),
                                             sim.portfolio.quantity))
                except GeometryError:
                    rejection = 'nonpositive_protective_price'
                pending = {'decision_session': session, 'execution_session': following,
                           'execution_open': execution_open, 'recorded_at': recorded.isoformat(),
                           'action': action, 'atr': atr}
                record['decisions'].append({**pending, 'arm': arm['name'], 'symbol': symbol,
                                           'bundle_id': arm['bundle_id'], 'proposal': proposal,
                                           'inputs': inputs,
                                           'rejected': rejection})
                set_value(db, key, {'sim': save_sim(sim), 'pending': pending, 'memory': memory})
        # One independent buy-and-hold account per stock; same initial equity/costs.
        if previous_records:
            for symbol in protocol['symbols']:
                value = get(db, 'baseline:'+symbol)
                if bool(value) != bool(settled):
                    raise ValueError('missing or unexpected baseline state')
                p = Portfolio(**value) if value else Portfolio(cash=config.initial_equity)
                bar = by_symbol[symbol][session]
                p.corporate_action(bar)
                if value is None:
                    shares = int(p.cash/(bar.open*(1+(config.fee_bps+config.impact_bps)/10000)))
                    p.trade(shares, bar.open, bar.open_time, 'buy_hold', config.fee_bps, config.impact_bps)
                p.age += 1
                record['baselines'].append({'symbol': symbol, 'session': session,
                                            'equity': p.equity(bar.close), 'costs': p.costs,
                                            'open': bar.open, 'close': bar.close,
                                            'dividend': bar.dividend, 'split': bar.split,
                                            'cash_equity': config.initial_equity})
                value = asdict(p)
                value['events'] = []
                set_value(db, 'baseline:'+symbol, value)
        db.execute('INSERT INTO sessions VALUES (?,?)', (session, canonical(record).decode()))
        if snapshot not in snapshots:
            snapshots.append(snapshot)
        set_value(db, 'snapshots', snapshots)
        # A slow prediction or write must never carry an uncommitted signal into the open.
        finished = timestamp(now or utcnow())
        if (finished >= timestamp(execution_open)
                or any(timestamp(d['recorded_at']) > finished for d in record['decisions'])):
            raise ValueError('batch missed next-session decision deadline')
        return {'status': 'recorded', 'session': session, 'decisions': len(record['decisions']),
                'settlements': len(record['settlements']),
                'settled_sessions': settled+bool(record['settlements'])}
