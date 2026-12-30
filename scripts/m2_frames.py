"""Collect proposal-conditioned frames on real B branches without consulting evaluation labels."""
from collections import Counter
from dataclasses import dataclass
from itertools import product
from math import exp
from unittest.mock import patch

from baselines.s89_b import engine, ranker
from s90_integrated.schema import utf16_offsets
from scripts.m2_frozen import replay
from scripts.study_link84 import indexed
from scripts.study_supply93 import digest, fingerprint
from scripts.supply93 import SparseHead


@dataclass(frozen=True)
class Frame:
    predicate: tuple
    roles: tuple
    features: dict


def option(cue, pred, slots, state, turn, subject, obj, margin):
    roles = {role: ref.span for role, ref in slots.fixed.items()}
    features = dict.fromkeys(ranker.pair_features(cue, slots, subject, obj, state, turn), 1)
    for name, role, pick in (("s", slots.principal, subject), ("o", "theme", obj)):
        if pick.ref:
            ref = pick.ref
            roles[role] = ref.span
            features[f"{name}-width={min(8, len(ref.text))}"] = 1
            features[f"{name}-first={ref.text[0]}"] = 1
            features[f"{name}-last={ref.text[-1]}"] = 1
            features[f"{name}-type={role}:{ref.kind}"] = 1
    features.update({"predicate_logit": margin, "kind=" + cue.kind: 1,
                     "fixed=" + "/".join(sorted(slots.fixed)): 1, "roles=" + "/".join(sorted(roles)): 1})
    return Frame(pred, tuple(sorted(roles.items())), features)


def collect(turns, pool, model):
    """No gold in this method. Include losing branches and all B-compatible null choices."""
    decode = engine.decode_path
    batches = []

    def observe(cue, pred, slots, candidates, state, turn):
        margin = model.predicate(turns[turn]["text"], cue)
        batches.append([option(cue, pred, slots, state, turn, sub, obj, margin)
                        for _, sub, obj in candidates])

    def traced(state, utterance, path, ranker=None, raw=False):
        return decode(state, utterance, path, ranker, raw, observe)

    with patch.object(engine, "decode_path", traced):
        result, chart = replay(turns, pool, model)
    if {f.predicate for b in batches for f in b} != chart:
        raise ValueError("collect lost a predicate")
    return batches, result, chart


def supervise(batches, events):
    """Label maximal reachable nonempty exact subsets. Never relabel a missed argument as empty."""
    gold = indexed(events)
    expected = {p: {(k, tuple(v)) for k, v in e["roles"].items()} for p, e in gold.items()}
    active = {p[0] for p in gold}
    samples = []
    counts = Counter()
    for batch in batches:
        p = batch[0].predicate
        valid = expected.get(p, set())
        best = max((len(f.roles) for f in batch if set(f.roles) <= valid), default=0)
        for frame in batch:
            roles = set(frame.roles)
            if p in gold and not valid and not roles:
                label = "empty"
            elif roles and len(roles) == best and roles <= valid:
                label = "linked"
            else:
                label = "reject"
                if p[0] not in active:
                    counts["no_event_turn"] += 1
                if any(other != p and roles & pairs for other, pairs in expected.items()):
                    counts["other_predicate_overlap"] += 1
                    if p not in gold:
                        counts["wrong_predicate_same_role_span"] += 1
                if any(k == k2 and v != v2 for k, v in roles for k2, v2 in valid):
                    counts["wrong_span"] += 1
                if p not in gold:
                    counts["wrong_predicate"] += 1
            counts[label] += 1
            samples.append((frame.features, label))
    return samples, counts


def empty_features(cue, margin):
    return {"predicate_logit": margin, "kind=" + cue.kind: 1, "empty_word=" + cue.word: 1,
            "empty_signals=" + "/".join(cue.signals): 1, "empty_width=" + str(len(cue.word)): 1}


def training_rows(row, pool, model):
    turns, events = row["turns"], row["gold"]["events"]
    batches, _, chart = collect(turns, pool, model)
    # Replace repeated branch-null examples with a single option per proposal.
    nonempty = [[f for f in b if f.roles] for b in batches]
    samples, counts = supervise([b for b in nonempty if b], events)
    gold = indexed(events)
    active = {p[0] for p in gold}
    counts["raw_combinations"] = sum(map(len, batches))
    for i, cues in enumerate(pool.cues):
        text = turns[i]["text"]
        offsets = utf16_offsets(text)
        for cue in cues:
            pred = cue.span(i, offsets)
            label = "empty" if pred in gold and not gold[pred]["roles"] else "reject"
            counts[label] += 1
            counts["null_options"] += 1
            counts["null_no_event_turn"] += i not in active
            counts["empty_on_path"] += label == "empty" and pred in chart
            samples.append((empty_features(cue, model.predicate(text, cue)), label))
    return samples, counts


@dataclass(frozen=True)
class Competition:
    """Log odds against rejection for each legal type of frame."""
    margins: dict

    @classmethod
    def compile(cls, head):
        names = head.vectorizer.get_feature_names_out().tolist()
        classes = list(head.model.classes_)
        if sorted(classes) != ["empty", "linked", "reject"]:
            raise ValueError("missing frame class")
        weights, bias = head.model.coef_, head.model.intercept_
        reject = classes.index("reject")
        margins = {}
        for label in ("empty", "linked"):
            i = classes.index(label)
            margins[label] = (float(bias[i] - bias[reject]),
                              dict(zip(names, (weights[i] - weights[reject]).tolist(), strict=True)))
        return cls(margins)

    def score(self, label, features):
        bias, weights = self.margins[label]
        return bias + sum(weights.get(k, 0.) * x for k, x in features.items())


def fit_frames(train, pools, models):
    samples, counts, by_family = [], Counter(), {}
    for row in train:
        name = row["family"]
        examples, stats = training_rows(row, pools[row["id"]], models[name])
        samples.extend(examples)
        counts.update(stats)
        by_family.setdefault(name, Counter()).update(stats)
    head = SparseHead.fit(samples)
    return Competition.compile(head), dict(counts=counts, by_family=by_family,
                                           training=digest(samples), fingerprint=fingerprint(head))


def select(cue, pred, slots, state, margin, head):
    best = None
    for sub, obj in product(slots.subjects, slots.objects):
        if not engine.compatible(sub, obj):
            continue
        if slots.fixed or sub.ref or obj.ref:
            f = option(cue, pred, slots, state, pred[0], sub, obj, margin)
            score = head.score("linked", f.features)
            roles = dict(f.roles)
        else:
            score = head.score("empty", empty_features(cue, margin))
            roles = {}
        if score > 0 and (best is None or score > best[0]):
            best = (score, roles, sub, obj)
    return best


def branch(initial, utterance, path, model, head):
    """Keep B's branch boundaries, source filters, fixed slots and bounded discourse state."""
    state = initial.fork()
    events, pools = [], {}
    unary = joint = 0.
    previous_end = None
    for i, cue in enumerate(path):
        left = path[i - 1].end if i else 0
        right = path[i + 1].start if i + 1 < len(path) else len(utterance.text)
        margin = model.predicate(utterance.text, cue)
        unary += margin - (2.2 if i and left == cue.start else 0.)
        pred = cue.span(utterance.turn, utterance.offsets)
        slots = engine.extract(utterance, state, cue, left, right)
        pools[pred] = {role: [opt.ref.span for opt in options if opt.ref]
                       for role, options in ((slots.principal, slots.subjects), ("theme", slots.objects))}
        implicit = "echo" in cue.signals
        if implicit and not state.last:
            continue
        selected = select(cue, pred, slots, state, margin, head)
        if selected is None:
            continue
        score, roles, sub, obj = selected
        joint += score - (2.2 if previous_end == cue.start else 0.)
        previous_end = cue.end
        event = dict(predicate=pred, roles=roles, kind=cue.kind,
                     lemma=state.last["lemma"] if implicit else cue.word,
                     implicit=implicit, speaker=utterance.speaker, memory_eligible=False,
                     source_span=slots.source_span, confidence=round(1 / (1 + exp(-score)), 6),
                     **slots.flags)
        for choice in (obj, sub):
            if choice.ref:
                state.remember(choice.ref)
        events.append(event)
        state.last = event
    state.finish(utterance, events)
    # Engine.run adds the original unary path score to this support value.
    return joint - unary, state, events, pools


def joint_replay(turns, pool, model, head):
    def decode(state, utterance, path, ranker=None, raw=False):
        if raw or ranker is None:
            raise ValueError("expected B branch")
        return branch(state, utterance, path, model, head)

    with patch.object(engine, "decode_path", decode):
        return replay(turns, pool, model)
