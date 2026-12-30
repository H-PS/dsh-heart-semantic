"""Adapter only: unmodified S87/88 decoders, their candidate APIs and attribution87."""

from joint88 import run

from .engine import Engine
from .ranker import MODELS


class Legacy:
    def __init__(self, route):
        self.deps = run.load_dependencies()
        import rerank
        self.rerank = rerank
        self.joint = route.startswith('S88')
        self.frontend = None if route.endswith('-empty') else Engine(raw=True)
        model = run.JointModel if self.joint else rerank.Model
        self.model = model.load(MODELS / (route[:3] + '.json'))

    def base(self, turns):
        return self.frontend.run(turns)[0]['triples'] if self.frontend else []

    def run(self, turns, oracle=None):
        upstream = self.base(turns)
        if oracle is not None:
            return self.pool(turns, upstream, oracle)
        if self.joint:
            triples, _ = run.process_dialogue(turns, upstream, self.deps, self.model)
        else:
            triples, _ = self.rerank.predict_dialogue(turns, upstream, self.model)
        events = {}
        for item in triples:
            predicate = tuple(item['predicate'])
            if predicate not in events:
                attr = self.deps.attribution.analyze_text(turns[predicate[0]]['text'], [list(predicate)])[0]
                negative = attr['polarity'] == 'negated'
                events[predicate] = dict(predicate=predicate, roles={}, negated=negative,
                                         quoted=attr['source'] in ('reported_other', 'quoted_other'),
                                         hypothetical='hypothetical' in attr['modality'],
                                         factuality='not_asserted' if negative else attr['factual_commitment'],
                                         implicit=False)
            events[predicate]['roles'][item['role']] = item['span']
        final = len(turns) - 1
        candidates = {tuple(triple['predicate']) for triple in upstream if triple['predicate'][0] == final}
        recovery = self.model.recover_partial if candidates else self.model.recover_empty
        if recovery:
            candidates.update(tuple(item['predicate']) for item in self.deps.core.propose_recovery_predicates(turns, final))
        return dict(events=list(events.values()), candidates=[dict(predicate=span) for span in sorted(candidates)]), None

    def pool(self, turns, base, predicate):
        pools = {}
        for role in ('actor', 'theme'):
            original = self.deps.core.build_slot_candidates(turns, base, list(predicate), role)
            items = self.deps.augment(turns, base, list(predicate), role, original) if self.joint else original
            pools[role] = [tuple(item['cand']['span']) for item in items]
        return pools
