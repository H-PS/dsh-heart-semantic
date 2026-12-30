"""Single-process, scoped experiments on the unmodified modal pipeline."""
from collections import Counter
from contextlib import contextmanager, ExitStack
from unittest.mock import patch

from s90_integrated import decoder
from s90_lanes.argument import link, transfer57
from s90_lanes.joint import api as joint
from s90_lanes.predicate import api as predicate, consensus, fusion

B_VOTE = "research:external-b"
CONTROLS = ("no_predicate", "no_argument", "no_state", "no_feedback", "no_joint", "fusion_bc")


def _overlap(a, b):
    return a[0] == b[0] and a[1] < b[2] and b[1] < a[2]


def backfill(rows, events):
    """Accept a B vote only for a free interval of the current C lattice."""
    free = {tuple(c["span"]) for c in rows if consensus.ALT in c["evidence"]
            and consensus.DROP not in c["evidence"]}
    occupied = [c["span"] for c in rows if consensus.ALT not in c["evidence"]]
    votes = {}
    for event in sorted(events, key=lambda e: (-e["confidence"], e["predicate"])):
        p = tuple(event["predicate"])
        if (p in free and event["confidence"] >= joint.PREDICATE_THRESHOLD
                and any(a["span"][0] == p[0] for a in event["arguments"])
                and not any(_overlap(p, q) for q in occupied)):
            votes[p] = event["confidence"]
            occupied.append(p)
    return [dict(c, score=votes[tuple(c["span"])],
                 evidence=[tag for tag in c["evidence"] if tag != consensus.ALT] + [B_VOTE])
            if tuple(c["span"]) in votes else c for c in rows]


def greedy(predicate, arguments):
    """Local first fit, retaining disjoint spans, slot masks and conflict notices."""
    eligible = [dict(a, joint_score=a["confidence"]) for a in arguments
                if a["predicate"] == predicate["predicate"]]
    def clashes(a, b):
        return (link._SLOTS[a["role"]] == link._SLOTS[b["role"]]
                or _overlap(a["span"], b["span"]))

    selected, rejected = [], []
    for item in sorted(eligible, key=lambda a: (-a["confidence"], a["span"], a["role"])):
        if item["confidence"] <= .5 or any(clashes(item, a) for a in selected):
            rejected.append(item)
        else:
            selected.append(item)
    conflicts = {a["role"] for a in selected for b in rejected if b["confidence"] > .5 and clashes(a, b)}
    return sorted(selected, key=lambda a: a["role"]), rejected, sorted(conflicts)


@contextmanager
def intervene(arm):
    """Run in a dedicated worker. Never apply these patches to a live service."""
    if arm not in CONTROLS:
        raise ValueError("unknown structural control")
    counts = Counter()
    fuse, proposals = fusion.fuse, predicate.predict_consensus_candidates
    refine, transfer = link.refine, transfer57.refine
    schedule, confidence, support = link.select_links, joint._frame_confidence, transfer57.requires_support

    def seeds(turns, candidates, **kwargs):
        native = {tuple(c["span"]) for c in candidates}
        rows = fuse(turns, candidates, **kwargs)
        result = [c for c in rows if tuple(c["span"]) in native]
        counts.update(predicate_calls=1, removed_predicates=len(rows)-len(result))
        return result

    def unexpanded(*args, **kwargs):
        counts["argument_calls"] += 1
        return refine(*args, expand=False, expand_subjects=False, **kwargs)

    def local(*args, **kwargs):
        counts["state_calls"] += 1
        with patch.object(link, "_WINDOW", 0):
            return transfer(*args, **kwargs)

    def independent(p, selected, rejected):
        counts["frame_calls"] += 1
        return p["confidence"]

    def choose(p, items):
        counts["greedy_calls"] += 1
        return greedy(p, items)

    def original_pool(*args, **kwargs):
        # Derived place candidates have an upstream shared-object check.
        with patch.object(link, "select_links", schedule):
            return transfer(*args, **kwargs)

    def original_guard(*args, **kwargs):
        # Preserve the independent assertion veto even for a predicate-only gate.
        with patch.object(link, "select_links", schedule), patch.object(joint, "_frame_confidence", confidence):
            return support(*args, **kwargs)

    def fused(turns):
        rows = proposals(turns)
        baseline = decoder.decode_dialogue(turns, route="external_b")
        result = backfill(rows, baseline["events"])
        counts.update(b_calls=1, b_votes=sum(B_VOTE in c["evidence"] for c in result))
        return result

    with ExitStack() as stack:
        def replace(module, name, fn):
            stack.enter_context(patch.object(module, name, fn))

        if arm == "no_predicate":
            replace(fusion, "fuse", seeds)
            # An empty native pool must not recover implicit proposals.
            replace(joint, "_infer_predicate_candidates", lambda turns: [])
        elif arm == "no_argument":
            replace(link, "refine", unexpanded)
        elif arm == "no_state":
            replace(transfer57, "refine", local)
        elif arm == "fusion_bc":
            replace(predicate, "predict_consensus_candidates", fused)
        else:
            replace(joint, "_frame_confidence", independent)
            replace(transfer57, "requires_support", original_guard)
            if arm == "no_joint":
                replace(transfer57, "refine", original_pool)
                replace(link, "select_links", choose)
        yield counts
