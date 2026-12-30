"""Opt-in, non-assertive role alternatives for a complete, ordered transcript.

The host supplies a verified two-member binding, never inferred from a sample
of visible speakers. A truncated window must use dyad=None. Only original
decoder edges can be witnesses. No state or consumer objects leave this module.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
import re

from s90_integrated.schema import (ContractError, provenance, utf16_length, validate_result,
                                   validate_span, validate_turns)
from s90_lanes.argument import link, spans, subject_type, transfer57
from s90_lanes.crossturn import api as state
from s90_lanes.joint import modality
from s90_lanes.research.spans import COMPLEMENTS

POLICY = 'peer73/1'
FEATURES = frozenset({'addressee', 'topic', 'answer', 'agreement', 'property'})
_CONFIG = dict(mode='candidate', segment_consensus=True, state_subjects=True, subject_types=True,
               history_transfer='postposition', contrastive_negation=True, modality='scoped')
_REPORT = re.compile(r'["“”「」『』‘’＂]|说|转述|更正|口误|改口|撤回|改为|作废|取消|不是.+?是')
_REQUEST = re.compile(r'^(?:麻烦|劳驾|请)')
_MEASURE = re.compile(spans.NUMBER + r'(?:眼|遍|下|次|趟|回|番|阵|会儿)')


def _edge(a):
    return tuple(a['predicate']), a['role'], tuple(a['span'])


def _overlap(a, b):
    return a[0] == b[0] and a[1] < b[2] and b[1] < a[2]


def _roles(event):
    return {a['role']: tuple(a['span']) for a in event['arguments']}


def _stem(word):
    return word[:-2] if len(word) >= 3 and word[-2] in '得不' and word[-1] in COMPLEMENTS else word


def _blocked(text, events):
    return (len(events) > 8 or _REPORT.search(text) or modality._CUE.search(text)
            or state._indirect(text) or state._is_correction(text)
            or state._turn_has(text, state.SWITCH_CUES + state.CANCEL_CUES)
            or any(e['source'] != 'speaker' or e['quoted'] or e['hypothetical']
                   or any(e.get(k) for k in ('revision_provenance', 'cancelled', 'retracted'))
                   for e in events))


def _directed(raw, p, args):
    """A bare question requires an aspect marker. A request may front its object."""
    t, a, b = p
    before = spans.PUNCT.split(raw[t][:2*a].decode('utf-16-le'))[-1].strip()
    after = raw[t][2*b:].decode('utf-16-le')
    stop = spans.PUNCT.search(after)
    tail = (after[:stop.start()] if stop else after).strip()
    request = _REQUEST.match(before)
    if not request and not (tail.startswith(('了', '过', '着')) and
                            (tail.endswith(('吗', '么', '没')) or stop and stop[0] in '？?')):
        return False
    prefix = before[request.end():] if request else before
    if not prefix or spans.MODAL.fullmatch(prefix) or spans.TIME.fullmatch(prefix):
        return True
    obj = args.get('theme')
    return bool(request and obj and obj[0] == t and obj[2] == a and
                prefix in ('把' + transfer57._text(raw, obj), '将' + transfer57._text(raw, obj)))


@dataclass(frozen=True)
class Proposal:
    role: str
    span: tuple | None
    kind: str
    witnesses: tuple
    support: float


class _Graph:
    def __init__(self, turns, out, dyad):
        self.turns = turns
        self.raw = [t['text'].encode('utf-16-le') for t in turns]
        self.stop = next((i for i, row in enumerate(turns)
                          if dyad is None or row['speaker'] not in dyad), len(turns))
        self.events = defaultdict(list)
        self.pool = defaultdict(dict)
        self.selected = {}
        predicates = {tuple(c['predicate']) for c in out['candidates']}
        for a in out['argument_candidates']:
            p, role, s = _edge(a)
            validate_span(p, turns)
            validate_span(s, turns)
            slot = self.pool[p, role]
            if (p not in predicates or role not in link._SLOTS or s in slot or len(slot) >= link._LIMIT
                    or not 0 <= p[0] - s[0] <= link._WINDOW or type(a['confidence']) not in (float, int)
                    or not 0 <= a['confidence'] <= 1):
                raise ContractError('invalid peer pool')
            slot[s] = a
        seen = set()
        for e in out['events']:
            p = tuple(e['predicate'])
            if p in seen or p not in predicates:
                raise ContractError('unexpected peer predicate')
            seen.add(p)
            slots, occupied = set(), [p]
            for a in e['arguments']:
                role, s = a['role'], tuple(a['span'])
                if (s not in self.pool[p, role] or link._SLOTS[role] in slots
                        or any(_overlap(s, x) for x in occupied)):
                    raise ContractError('invalid peer decision')
                slots.add(link._SLOTS[role])
                occupied.append(s)
                self.selected[p, role, s] = a
            self.events[p[0]].append(e)
        if Counter(map(_edge, out['triples'])) != Counter(self.selected.keys()):
            raise ContractError('stale peer triples')
        self.denied = {t for t, row in enumerate(turns) if _blocked(row['text'], self.events[t])}

    def word(self, span):
        return transfer57._text(self.raw, span)

    def nominal(self, s):
        word = self.word(s)
        return not (word in state.ALL_PRONOUNS or spans.animate(word)
                    or spans.PERSON.search(word) or spans.PUNCT.search(word))

    def topic(self, e):
        """Close a split pre-subject topic using only the question's own candidates."""
        p = tuple(e['predicate'])
        t = p[0]
        args = _roles(e)
        a, s = args.get('actor'), args.get('theme')
        if (len(self.events[t]) != 1 or e['negated'] or not a or not s or a[0] != t or s[0] != t
                or a[2] != p[1] or s[2]+1 >= a[1] or self.word(a) != '你'
                or not e.get('attribution', {}).get('cues', {}).get('question')):
            return None
        whole, head = (t, s[1], a[1]), (t, s[2]+1, a[1])
        group = self.pool[p, 'theme']
        if (whole in group and head in group and 'frame:topic' in group[whole]['evidence']
                and all(group[x]['confidence'] > .5 for x in (whole, head))
                and self.raw[t][2*s[2]:2*s[2]+2] == '的'.encode('utf-16-le')
                and self.nominal(whole) and self.nominal(head)
                and not any(_overlap(whole, x) for r, x in args.items() if r != 'theme')):
            return whole, head, group[whole]['confidence']

    def actors(self, p, args):
        t = p[0]
        if (link._SUBJECT & args.keys() or spans.PERSON.search(self.turns[t]['text'])
                or not _directed(self.raw, p, args)
                or any(_overlap(p, a['span']) for e in self.events[t] for a in e['arguments'])):
            return
        for d in self.events[t-1]:
            q, prev = tuple(d['predicate']), _roles(d)
            s = prev.get('actor')
            if not s or d['negated'] or s[0] in self.denied:
                continue
            if s[0] == t-1 and self.word(s) == '我':
                shared = [x for r, x in prev.items() if r in ('theme', 'location', 'instrument', 'recipient')
                          and args.get(r) == x and not self.denied.intersection(range(x[0], t))]
                if not shared:
                    continue
            elif not (s[0] == t-2 and self.word(s) == '你' and
                      self.turns[t-2]['speaker'] == self.turns[t]['speaker']
                      and any(not z['negated'] and _roles(z).get('actor') == s for z in self.events[t-2])):
                continue
            yield Proposal('actor', s, 'addressee', (q, s), self.selected[q, 'actor', s]['confidence'])

    def themes(self, e, p, args):
        t = p[0]
        theme, actor = args.get('theme'), args.get('actor')
        if not theme or any(i in self.denied for i in range(theme[0], t)):
            return
        if theme[0] == t:
            if (not actor or actor[0] != t-1 or e['negated'] or len(self.events[t]) != 1
                    or not _MEASURE.fullmatch(self.word(theme)) or theme[1] < p[2]
                    or len(self.events[t-1]) != 1):
                return
            d, = self.events[t-1]
            topic = self.topic(d)
            if (topic and not d['memory_eligible'] and _roles(d)['actor'] == actor
                    and topic[1] in self.pool[p, 'theme']):
                yield Proposal('theme', topic[0], 'answer', (tuple(d['predicate']), actor, topic[1]), topic[2])
            return

        if any(transfer57._LOCATION in self.pool[p, r][s]['evidence'] for r, s in args.items()):
            return
        stem = _stem(self.word(p))
        peers = [d for d in self.events[t-1] if _stem(self.word(d['predicate'])) == stem]
        if len(peers) != 1 or peers[0]['negated']:
            return
        d, = peers
        q = tuple(d['predicate'])
        s = _roles(d).get('theme')
        if not s or s[0] != theme[0] or not self.nominal(s):
            return
        if s != theme:
            # A split stem can independently witness a missing compound edge.
            short = (t, p[1], p[1]+utf16_length(stem))
            direct = self.pool[p, 'theme'].get(s)
            proof = direct or self.pool[short, 'theme'].get(s)
            if proof and proof['confidence'] > 0:
                yield Proposal('theme', s, 'agreement', (q, s) if direct else (q, short, s),
                               self.selected[q, 'theme', s]['confidence'])
        elif (actor and actor[0] == theme[0] and len(args) == 2 and e['unresolved'] and not e['negated']
              and d.get('attribution', {}).get('cues', {}).get('question')
              and any((u := _roles(origin).get('theme')) and not origin['negated']
                      and u[0] == s[0] and u[1] <= s[1] and u[2] == s[2] for origin in self.events[s[0]])):
            left = spans.PUNCT.split(self.raw[t][:2*p[1]].decode('utf-16-le'))[-1].strip()
            right = spans.PUNCT.split(self.raw[t][2*p[2]:].decode('utf-16-le'))[0].strip()
            if subject_type._DEGREE.fullmatch(left) and not right:
                yield Proposal('actor', None, 'property', (q, theme), 0.)

    def alternatives(self, e):
        p = tuple(e['predicate'])
        t = p[0]
        if e['memory_eligible'] or t >= self.stop or t in self.denied:
            return
        topic = self.topic(e)
        if topic:
            yield Proposal('theme', topic[0], 'topic', (p, topic[1]), topic[2])
        if not t or t-1 in self.denied or self.turns[t]['speaker'] == self.turns[t-1]['speaker']:
            return
        args = _roles(e)
        if not e['negated']:
            yield from self.actors(p, args)
        yield from self.themes(e, p, args)


def _replacement(graph, p, args, choice):
    """Preserve selected, local and reserved edges. A competing tie means no edit."""
    s, r = choice.span, choice.role
    if s is None:
        return True, None
    if any(_overlap(s, other) for role, other in args.items() if role != r) or _overlap(s, p):
        return False, None
    slot = graph.pool[p, r]
    if s in slot:
        return slot[s]['confidence'] > 0, None
    if len(slot) < link._LIMIT:
        return True, None
    weak = [(a['confidence'], x) for x, a in slot.items()
            if a['confidence'] < .5 and x[0] < p[0] and (p, r, x) not in graph.selected
            and not {transfer57._SLOT, transfer57._LOCATION}.intersection(a['evidence'])]
    if not weak:
        return False, None
    score, span = min(weak)
    return sum(value == score for value, _ in weak) == 1, (p, r, span)


def project(turns, base, *, dyad=None, features=FEATURES):
    """Project an already decoded 1.16 scoped result. For paired evaluation only.

    Caller owns text/engine result correspondence. Use analyze() when decoding
    new data. No alternative can be submitted back to project as a base.
    """
    if dyad is not None and (type(dyad) is not frozenset or len(dyad) != 2 or
                             any(type(x) is not str or not x.strip() for x in dyad)):
        raise ContractError('expected a verified pair')
    if type(features) is not frozenset or not features <= FEATURES:
        raise ContractError('unknown peer strategies')
    turns = validate_turns(turns)
    diag = base['diagnostics']
    if (base.get('engine_version') != 's90-engine/1.16.0' or diag.get('selected') != 'candidate'
            or diag.get('modality', {}).get('policy') != 'scoped' or diag.get('errors') != {}
            or diag.get('input_mutations') != [] or diag.get('missing_modules') != []):
        raise ContractError('requires a healthy scoped candidate')
    graph = _Graph(turns, validate_result(base, turns), dyad)
    origin = provenance('s90-engine', commit=POLICY, artifact='integration/peer73.py', mode='shadow')
    changes, events, triples = [], [], []
    pool = {_edge(a): a for a in base['argument_candidates']}
    for e in base['events']:
        p = tuple(e['predicate'])
        args = _roles(e)
        group = [x for x in graph.alternatives(e) if x.kind in features]
        if len(group) == 1:
            x, = group
            r, s = x.role, x.span
            accept, evict = _replacement(graph, p, args, x)
            if accept:
                changes.append(dict(predicate=p, role=r, before=args.get(r), after=s, reason=x.kind,
                                    witnesses=x.witnesses, displaced=evict))
                revised = [a for a in e['arguments'] if a['role'] != r]
                if s is not None:
                    if evict:
                        del pool[evict]
                    # Keep the original ranking evidence. For a newly offered
                    # edge this number is a witness score, never a posterior.
                    edge = pool.setdefault((p, r, s), dict(predicate=list(p), role=r, span=list(s),
                        status='candidate', confidence=x.support, evidence=[POLICY, x.kind, 'witness_score'],
                        provenance=origin))
                    revised.append(dict(role=r, span=list(s), status='unknown',
                                        confidence=min(edge['confidence'], x.support),
                                        evidence=[POLICY, x.kind], provenance=origin))
                e = dict(e, arguments=revised, status='unknown', unresolved=True,
                         memory_eligible=False, provenance=origin)
        events.append(e)
        triples.extend(dict(a, predicate=list(p)) for a in e['arguments'])
    # Isolate all returned objects from the original decoder's consumer snapshot.
    return deepcopy(dict(events=events, triples=triples, candidates=base['candidates'],
                         argument_candidates=list(pool.values()),
                         diagnostics=dict(policy=POLICY, features=sorted(features), changes=changes,
                                          binding_end=graph.stop, read_only=True)))


def analyze(turns, *, dyad=None):
    """One CPU-only decode of a complete journal in a single verified binding."""
    from .api import analyze_dialogue

    clean = validate_turns(turns)
    return project(clean, analyze_dialogue(clean, dict(_CONFIG)), dyad=dyad)
