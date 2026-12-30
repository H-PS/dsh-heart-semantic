"""Audit the exposed LINKS18 regression on the pinned 1.4.0 route. No fitting."""
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from time import process_time_ns, perf_counter_ns

from scripts import eval_links18 as frozen, eval_selection12 as inventory, test_eval_links18 as oracle
from s90_integrated import decoder

ENGINE = 'e0140a4dd64d71177a6705a85adb741a95d32aba60690cbb8591a33134425cbc'
CHECKS = {
    'scripts/test_eval_links18.py': '60b51e9047445ac75d549e745b3889d0c69edcdff02e75613a8ec48a15c5a9ad',
    'scripts/eval_selection12.py': 'f03f877e03f33d3616e14ef68d3df8f7f26b51d9790b2610859e46f25d89de41',
}
VIEWS = ('core', 'attention', 'emotion', 'life')
require = oracle.require


def identity():
    for path, expected in CHECKS.items():
        require(frozen.digest(oracle.ROOT / path) == expected, 'audit dependency drift')
    pin = inventory.fingerprint(oracle.ROOT)
    require(pin['files_sha256'] == ENGINE and pin['adapter'] is None, 'engine drift')
    rows = oracle.independently_read()
    return rows, dict(pin, freeze_sha256=oracle.PIN, audit_dependencies=CHECKS,
                      script_sha256=frozen.digest(__file__))


def upstream(item, origin):
    """Undo only the public route's provenance envelope, without mutating the output."""
    require(item.get('provenance') == origin, 'wrapper provenance drift')
    copy = dict(item)
    copy['provenance'] = copy.pop('upstream_provenance')
    require(copy['provenance']['route'] == 's90_lanes.joint', 'upstream drift')
    if 'arguments' in copy:
        copy['arguments'] = [upstream(a, origin) for a in copy['arguments']]
    return copy


def tables(turns, result):
    """Check exported tables on *all* turns, not just last-turn scoring keys."""
    oracle.check_route(result, 's90-engine/1.4.0')

    def argument(p, record):
        a = inventory.span(record['span'], turns)
        require(a[0] <= p[0] and record['role'] in inventory.ROLES, 'future or invalid role')
        return p, record['role'], a

    def key(record):
        p = inventory.span(record['predicate'], turns)
        return argument(p, record) if 'role' in record else p

    data = {}
    for name in ('events', 'candidates', 'argument_candidates', 'triples'):
        items = result[name]
        data[name] = {key(item): upstream(item, result['provenance']) for item in items}
        require(len(items) == len(data[name]), 'duplicate semantic key')
    events, proposals = data['events'], data['candidates']
    pool, triples = data['argument_candidates'], data['triples']
    require(not any(item.get('arguments') for item in proposals.values()), 'decorated proposal')
    require(events.keys() <= proposals.keys() and all(k[0] in proposals for k in pool),
            'missing predicate proposal')
    require(all(type(e['memory_eligible']) is bool for e in events.values()), 'eligibility type')
    rows = [argument(p, arg) for p, event in events.items() for arg in event['arguments']]
    require(len(rows) == len(triples) and set(rows) == triples.keys() <= pool.keys(),
            'event/triples/pool disagreement')
    views = result['consumer_views']
    require(views.keys() == set(VIEWS), 'missing consumer')
    visible = {}
    for name, view in views.items():
        for table, records in view.items():
            require(table in ('events', 'candidates', 'argument_candidates'), 'unrecognised view')
            keys = {key(item) for item in records}
            require(len(keys) == len(records) and all(data[table].get(key(item)) == item for item in records),
                    'consumer content drift')
            if table == 'events':
                visible[name] = keys
    require(visible.keys() == set(VIEWS) and visible['core'] == events.keys(), 'missing consumer event table')
    return data, visible


def breakdown(rows, outputs):
    """Separate predicate rejection and pool absence even when both apply."""
    count = Counter(dict.fromkeys(('wrong', 'memory_eligible_wrong', 'unknown_wrong',
                                   'asserted_factuality_wrong', *(name + '_wrong' for name in VIEWS)), 0))
    cells = defaultdict(lambda: Counter(dict.fromkeys(
        ('selected_offered', 'selected_absent', 'missed_offered', 'missed_absent', 'gold', 'tp'), 0)))
    for (_, turns, _, gold), result in zip(rows, outputs, strict=True):
        data, visible = tables(turns, result)
        events = data['events']
        for name, records in data.items():
            count[name] += len(records)
        for key in gold:
            predicate, _, span = key
            offered = key in data['argument_candidates']
            emitted = predicate in events
            label = ('selected' if emitted else 'missed') + ('_offered' if offered else '_absent')
            gap = predicate[0] - span[0]
            for group in ('all', 'gap_1' if gap == 1 else 'gap_2_4' if gap <= 4 else 'gap_ge_5'):
                cells[group][label] += 1
                cells[group]['gold'] += 1
                cells[group]['tp'] += key in data['triples']
        for key in data['triples']:
            p, _, a = key
            if p[0] != len(turns) - 1 or a[0] == p[0] or key in gold:
                continue
            event = events[p]
            count['wrong'] += 1
            count['memory_eligible_wrong'] += event['memory_eligible'] is True
            count['unknown_wrong'] += event['status'] == 'unknown'
            count['asserted_factuality_wrong'] += event['factuality'] == 'asserted'
            for name in VIEWS:
                count[name + '_wrong'] += p in visible[name]
    return dict(all_turn_tables_and_last_turn_errors=dict(count), gold_history=dict(cells))


def audit():
    rows, pin = identity()
    direct, wall, cpu = [], [], []
    for _, turns, _, _ in rows:
        inputs = deepcopy(turns)
        start, tick = perf_counter_ns(), process_time_ns()
        result = decoder.decode_dialogue(inputs, route='s90-engine')
        cpu.append((process_time_ns() - tick) * 1e-6)
        wall.append((perf_counter_ns() - start) * 1e-6)
        require(inputs == turns, 'mutated input')
        direct.append(result)
    diagnostics = breakdown(rows, direct)
    scores, speakers = oracle.recompute(rows, direct)
    wrong = diagnostics['all_turn_tables_and_last_turn_errors']['wrong']
    require(wrong == scores['history']['fp'], 'false link count mismatch')

    # Repeat in reverse order and with arbitrary bijective relabeling of non-special
    # speakers. The text, speaker equivalence relation and turn order stay fixed.
    rename = {'甲': 'guest-3', '乙': 'guest-1', '丙': 'guest-2'}
    changes = Counter()
    for label, names in [('reversed_calls', {}), ('reversed_and_renamed', rename)]:
        for (_, turns, _, _), reference in reversed(list(zip(rows, direct, strict=True))):
            inputs = [dict(t, speaker=names.get(t['speaker'], t['speaker'])) for t in turns]
            before = deepcopy(inputs)
            output = decoder.decode_dialogue(inputs, route='s90-engine')
            require(inputs == before, 'mutated control')
            tables(before, output)
            changes[label] += any(reference[field] != output[field] for field in
                                  ('candidates', 'argument_candidates', 'events', 'triples', 'consumer_views'))

    regression = frozen.evaluate()
    require(regression['baseline_matches_current'] and scores == regression['baseline']['metrics'],
            'independent score mismatch')
    require(identity() == (rows, pin), 'inputs changed during replay')
    return dict(status='informal_exposed_regression_only', identity=pin,
                engine=direct[0]['engine_version'], route='s90-engine',
                metrics=scores, by_argument_vs_query_speaker=speakers, diagnostics=diagnostics,
                calls_per_pass=len(rows), total_calls=4 * len(rows), extra_generative_calls=0,
                changed_dialogues=changes, cpu_ms=frozen.latency(cpu), wall_ms=frozen.latency(wall),
                first_wall_ms=round(wall[0], 3), peak_rss_kib=regression['baseline']['peak_rss_kib'],
                direct_output_sha256=sha256(inventory.canonical(
                    [{k: out[k] for k in ('events', 'triples', 'candidates', 'argument_candidates',
                                          'consumer_views')} for out in direct])).hexdigest())


if __name__ == '__main__':
    print(json.dumps(audit(), sort_keys=True, indent=2, allow_nan=False))
