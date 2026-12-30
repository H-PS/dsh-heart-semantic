"""Count train/dev history opportunities after decoding. Never return projected predictions."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import process_time_ns

from threadpoolctl import threadpool_limits

from scripts import history61 as base
from scripts.history62 import check_pool
from scripts.research58 import infer
from scripts.upper_history53 import maximum, slot
from s90_lanes.joint.aspect import is_adverbial

ARCHIVE = Path(__file__).resolve().parents[1] / 'reports/s90-final/v3/HISTORY61-dev.json'
ARCHIVE_HASH = '4338cc311a462a916b66e785d4d94806e3460c98359318386364657bc80743bc'
SUPPORT = ARCHIVE.with_name('HISTORY62-dev.json')
SUPPORT_HASH = '1a8cc496e46ce79e9c2d858a060d14e0e002369b928c3a529adc3ea152ab08b3'


def forbidden(turns, live):
    cues = {i for i, t in enumerate(turns) if base.blocked(t['text'])}
    veto = {p[0] for p, event in live.items() if base.veto(event)}

    def reason(p, past):
        if p in live and live[p]['memory_eligible']:
            return 'eligible'
        origin = min(s[0] for _, _, s in past)
        for i in range(p[0], origin-1, -1):
            if i in cues or i in veto:
                # First stop going backwards. Retain whether both detectors fired.
                place = 'target' if i == p[0] else 'origin' if i == origin else 'between'
                kind = 'both' if i in cues and i in veto else 'veto' if i in veto else 'cue'
                return 'context_' + place + '_' + kind
        if p not in live:
            if any(base.overlap(p, q) for q in live):
                return 'overlap'
            if is_adverbial(turns, p):
                return 'adverbial'
        return 'open'
    return reason


def target_signals(text, events):
    """Describe the target turn. A cue and a veto need not concern the same claim."""
    state = base.state
    cues = {'indirect': state._indirect(text), 'correction': state._is_correction(text),
            'switch': state._turn_has(text, state.SWITCH_CUES),
            'cancel': state._turn_has(text, state.CANCEL_CUES)}
    signals = {name for name, present in cues.items() if present}
    for e in events:
        if base.veto(e):
            signals.add('source_' + e['source'])
            signals.update(name for name in ('quoted', 'hypothetical') if e[name])
            if base.revised(e):
                signals.add('revision')
            if e['status'] == 'rejected':
                signals.add('rejected')
    return '+'.join(sorted(signals))


def count(row, out, counts):
    """Disjoint loss attribution. Use labels only to tally after slot selection."""
    turns = row['turns']
    check_pool(turns, out)
    truth = base.history(base.gold(row))
    found = base.history(map(base.key, out['triples']))
    live = {tuple(e['predicate']): e for e in out['events']}
    guard = forbidden(turns, live)
    by_pred = defaultdict(list)
    confidence = {}
    for a in out['argument_candidates']:
        p, role, s = edge = base.key(a)
        by_pred[p].append(a)
        confidence[edge] = a['confidence']
    counts['historical'].update(gold=len(truth), hits=len(found & truth), fp=len(found - truth),
                                missing=len(truth - confidence.keys()))
    seen, best = set(), Counter()
    for c in out['candidates']:
        p = tuple(c['predicate'])
        if p in seen:
            raise ValueError('duplicate predicate')
        seen.add(p)
        active = p in live
        args = live[p]['arguments'] if active else base.link.select_links(c, by_pred[p])[0]
        emitted = {(p, a['role'], tuple(a['span'])) for a in args}
        past = base.history(emitted)
        wanted = {base.key(a) for a in by_pred[p]} & truth
        hits = len(wanted & past)
        state = 'active' if active else 'rejected'
        lost = counts[state + '_pool']
        for edge in wanted - past:
            if confidence[edge] <= .5:
                lost['below_or_at_null'] += 1
            elif any(slot(edge) == slot(x) for x in emitted):
                lost['occupied_slot'] += 1
            elif any(base.overlap(edge[2], x[2]) for x in emitted):
                lost['overlap'] += 1
            else:
                raise ValueError('unexplained assignment')
        lost['selected'] += hits
        if not past:
            continue
        why = guard(p, past)
        counts[state + '_' + why].update(frames=1, hit=hits, fp=len(past)-hits)
        if why == 'context_target_both':
            keys = target_signals(turns[p[0]]['text'], [e for q, e in live.items() if q[0] == p[0]])
            counts['signals_' + state + '_' + keys].update(hit=hits, fp=len(past)-hits)
        if why != 'open':
            continue
        if active:
            if hits:
                counts['pruning']['mixed_fp'] += len(past)-hits
            else:
                counts['pruning']['all_wrong_fp'] += len(past)
            # Restrict changes to already-filled history slots and keep current-turn choices.
            rivals = {e for e in wanted if slot(e) in {slot(x) for x in past}
                      and guard(p, past | {e}) == 'open'}
            counts['pruning']['swap_capacity'] += maximum(rivals, emitted - past) - hits
        else:
            best[p[0]] = max(best[p[0]], hits)
    if not by_pred.keys() <= seen or not live.keys() <= seen:
        raise ValueError('missing predicate')
    counts['rescue']['one_frame_per_turn'] += sum(best.values())


def verify(counts, bounds, support):
    h = counts['historical']
    chosen, rejected = counts['active_pool'], counts['rejected_pool']
    prune = counts['pruning']
    offered = counts['rejected_open']
    total = sum(c['fp'] + c['hit'] for k, c in counts.items() if k.startswith('rejected_'))
    if support != dict(rejected=total, recoverable=rejected['selected'], allowed=offered['hit'],
                       opportunities=offered['hit'] + offered['fp']):
        raise ValueError('support count drift')
    if (h['gold'] != bounds['truth'] or h['hits'] != bounds['hits']
            or h['gold'] - h['missing'] != bounds['pool']
            or chosen.total() != bounds['selected']
            or chosen.total() + rejected.total() != bounds['pool']
            or chosen['selected'] != h['hits']
            or prune['all_wrong_fp'] + prune['mixed_fp'] != counts['active_open']['fp']
            or sum(c['fp'] for k, c in counts.items() if k.startswith('active_')) != h['fp']
            or sum(c['hit'] for k, c in counts.items() if k.startswith('rejected_')) != rejected['selected']
            or counts['rescue']['one_frame_per_turn'] > counts['rejected_open']['hit']):
        raise ValueError('partition or count drift')


def study():
    data = base.datasets()
    archive, support = ARCHIVE.read_bytes(), SUPPORT.read_bytes()
    if (base.digest(data) != base.INPUTS or sha256(archive).hexdigest() != ARCHIVE_HASH
            or sha256(support).hexdigest() != SUPPORT_HASH):
        raise ValueError('input drift')
    result = {}
    for split, rows in zip(('train', 'dev'), data, strict=True):
        outputs, decode = infer([r['turns'] for r in rows], split)
        counts, times, families = defaultdict(Counter), [], defaultdict(set)
        for row, out in zip(rows, outputs, strict=True):
            start = process_time_ns()
            buckets = defaultdict(Counter)
            count(row, out, buckets)
            for name, bucket in buckets.items():
                counts[name].update(bucket)
                for key, value in bucket.items():
                    if value > 0:
                        families[name + '/' + key].add(row['family'])
            times.append(process_time_ns() - start)
        verify(counts, json.loads(archive)[split]['profile']['bounds'], json.loads(support)[split]['bounds'])
        result[split] = dict(counts=counts, calls=len(rows), decode_cpu=decode,
                             family_counts={k: len(v) for k, v in families.items()},
                             audit_cpu=base.cpu(times), signature=base.signature(outputs))
    if base.digest(data) != base.INPUTS:
        raise ValueError('input mutation')
    return dict(result, script=sha256(Path(__file__).read_bytes()).hexdigest(), inputs=base.INPUTS,
                archive=ARCHIVE_HASH, support=SUPPORT_HASH, generated=0, peak_kib=base.peak_rss_kib())


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        print(json.dumps(study(), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
