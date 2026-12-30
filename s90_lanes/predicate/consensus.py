"""Bounded two-model segment consensus; no fitting or corpus access at inference."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from types import MappingProxyType

from . import competition, segments


POLICY = 'rank:segment-ta-v1'
ALT = 'fusion:alternative'
DROP = POLICY + ':drop'
ADD = POLICY + ':add'
TARGET = Path(__file__).resolve().parents[1] / 'segments.json'
AUXILIARY = Path(__file__).with_name('segments_aux.json')
TARGET_SHA = 'ac97faa7c615376fdc1015989e499e1f94e3669880e316c4f648d8c490dcd60b'
AUXILIARY_SHA = '0782bb6e95c590a7f071945b20ec5223d70521937c01920eb427d32b6c00e9ee'


@lru_cache(maxsize=2)
def _parse(payload, expected):
    if sha256(payload).hexdigest() != expected:
        raise ValueError('unexpected segment artifact')
    model = json.loads(payload)
    if model['structure'] is not True or model['prior'] is not True:
        raise ValueError('incompatible segment features')
    model['weights'] = MappingProxyType(model['weights'])
    return MappingProxyType(model)


def load_models():
    # Cache by content, so a missing or replaced model is detected even on a warm worker.
    return _parse(TARGET.read_bytes(), TARGET_SHA), _parse(AUXILIARY.read_bytes(), AUXILIARY_SHA)


def vote(turns, pool, ranked, models):
    """Do not activate an interval across a fixed mixed-script seed."""
    target, auxiliary = models
    active = set()
    for index, (source, prior) in enumerate(zip(pool, ranked, strict=True)):
        if source['span'] != prior['span'] or source['kind'] != prior['kind']:
            raise ValueError('unaligned predicate paths')
        if ALT not in prior['evidence']:
            active.add(index)
    # The pool can also include fixed seeds that span a Han/Latin boundary.
    # Only check within the affected turn (at most eight proposals).
    by_turn = {}
    for index in active:
        by_turn.setdefault(pool[index]['span'][0], []).append(pool[index]['span'])
    result = list(ranked)
    for members, paths in segments.lattice(turns, pool):
        original = active.intersection(members)
        if not original:
            continue
        if tuple(index for index in members if index in original) not in paths:
            raise ValueError('infeasible original segment path')
        first = segments.decide(paths, target['weights'])
        second = segments.decide(paths, auxiliary['weights'])
        if not first or not second:
            continue
        union = first.keys() | second.keys()
        if union < original:
            for index in original - union:
                item = ranked[index]
                result[index] = dict(item, evidence=[*item['evidence'], ALT, DROP], score=min(item['score'], .45))
        else:
            for index in (first.keys() & second.keys()) - original:
                item = ranked[index]
                if any(competition._overlap(item['span'], old) for old in by_turn[item['span'][0]]):
                    continue
                evidence = [cue for cue in item['evidence'] if cue != ALT]
                result[index] = dict(item, evidence=[*evidence, ADD], score=round(min(first[index], second[index]), 6))
    return result


def diagnostics(rows):
    promoted = demoted = 0
    for row in rows:
        evidence = row['evidence']
        markers = [tag for tag in evidence if isinstance(tag, str) and tag.startswith(POLICY + ':')]
        if not markers:
            continue
        if markers == [DROP] and evidence.count(ALT) == 1 and row['score'] <= .45:
            demoted += 1
        elif markers == [ADD] and ALT not in evidence and row['score'] >= .5:
            promoted += 1
        else:
            raise ValueError('invalid segment vote evidence')
    return dict(policy=POLICY, target_sha256=TARGET_SHA, auxiliary_sha256=AUXILIARY_SHA,
                promoted=promoted, demoted=demoted)
