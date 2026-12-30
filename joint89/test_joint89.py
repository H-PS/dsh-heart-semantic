#!/usr/bin/env python3
"""Synthetic/independent tests for joint89 (written before implementation)."""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joint89.run as J89  # noqa: E402


def u16(text: str, start: int, end: int) -> list[int]:
    off = [0]
    for ch in text:
        off.append(off[-1] + (2 if ord(ch) > 0xFFFF else 1))
    return [off[start], off[end]]


def model_data(*, accept_bias=8.0, accept_threshold=0.5,
               recovered_threshold=0.4, m88_weight=1.0, m88_fallback=0.0,
               pred_weight=0.6, base_pred_bonus=0.25, pred_min_prob=0.2,
               history_conflict_margin=0.5, double_role_bonus=0.15,
               max_recovered_per_turn=2, attr_add=0.0, attr_factor=0.65,
               reject_unresolved_anaphora=True):
    return {
        "version": "joint89.test",
        "link": {"features": ["bias"], "weights": [0.0], "bias": 0.0},
        "accept": {"features": ["bias"], "weights": [0.0], "bias": accept_bias},
        "accept_threshold": accept_threshold,
        "recovered_accept_threshold": recovered_threshold,
        "base_retain_margin": 0.5,
        "predicate_recovery": {"features": ["bias"], "weights": [0.0],
                                "bias": 8.0, "threshold": 0.3},
        "recover_empty": False, "recover_partial": False,
        "recover_partial_threshold": 0.9,
        "max_recovered_per_turn": max_recovered_per_turn,
        "joint": {
            "m88_fallback_weight": m88_fallback,
            "m88_bias": 0.0,
            "m88_weights": {"m88_score": m88_weight},
            "attribution_threshold_add": {
                "asserted": 0.0, "not_asserted": attr_add, "unknown": attr_add},
            "attribution_confidence_factor": {
                "asserted": 1.0, "not_asserted": attr_factor, "unknown": attr_factor},
            "pred_weight": pred_weight,
            "base_pred_bonus": base_pred_bonus,
            "pred_min_prob": pred_min_prob,
            "history_conflict_margin": history_conflict_margin,
            "double_role_bonus": double_role_bonus,
            "max_options_per_role": 8,
            "reject_unresolved_anaphora": reject_unresolved_anaphora,
        },
    }


class FakeCore:
    """Configurable fake for the subset of link87 core used by joint89."""

    def __init__(self, factory=None):
        self.factory = factory
        self.calls = []

    def build_slot_candidates(self, turns, base_rows, pred, role, base_conf=None,
                              recovered=False):
        self.calls.append((tuple(pred), role, bool(base_rows), bool(recovered)))
        if self.factory is None:
            return []
        return self.factory(turns, base_rows, pred, role, base_conf, recovered)

    def featurize_link(self, it):
        return {"bias": 1.0}

    def featurize_accept(self, ctx, scored, best_idx, pred_meta=None):
        return {"bias": 1.0}

    def valid_span(self, turns, span):
        if not isinstance(span, (list, tuple)) or len(span) != 3:
            return False
        try:
            t, a, b = int(span[0]), int(span[1]), int(span[2])
        except (TypeError, ValueError):
            return False
        if not (0 <= t < len(turns)):
            return False
        try:
            raw = turns[t]["text"].encode("utf-16-le")
            if not (0 <= a < b <= len(raw) // 2):
                return False
            raw[2 * a:2 * b].decode("utf-16-le", "strict")
            return True
        except (UnicodeError, KeyError, TypeError):
            return False


def make_ctx(turns, pred, role, base_rows, *, base_span=None, base_type="explicit",
             base_surf="", base_conf=0.8, recovered=False):
    return {
        "pred": list(pred), "role": role, "pred_turn": pred[0], "turns": turns,
        "current_speaker": turns[pred[0]]["speaker"], "base_span": base_span,
        "query_span": None, "base_surf": base_surf, "base_type": base_type,
        "base_conf": float(base_conf), "has_base_slot": base_span is not None,
        "recovered": bool(recovered),
    }


def make_item(span, ctx, *, kinds=None, m88_score=0.0, is_history=0, is_current=1,
              is_pronoun=0, from_base=0.0, role_actor=0.0, role_theme=0.0,
              base_conf=0.0, score=0.0):
    cand = {
        "span": list(span), "from_base": float(from_base), "role_actor": float(role_actor),
        "role_theme": float(role_theme), "base_conf": float(base_conf),
        "base_source": 0.0, "score": float(score), "kinds": set(kinds or []),
        "source_score": float(score), "clause_initial": 0.0,
        "is_history": float(is_history), "is_current": float(is_current),
        "is_pronoun_proposal": float(is_pronoun), "m88_score": float(m88_score),
    }
    return {"cand": cand, "ctx": ctx}


class FakeAttribution:
    def analyze_text(self, text, predicates):
        reported = "据报道" in text
        return [{
            "polarity": "affirmed",
            "modality": "reported" if reported else "factual",
            "source": "reported_other" if reported else "speaker",
            "factual_commitment": "not_asserted" if reported else "asserted",
            "evidence": [],
        } for _ in predicates]


class FakeJudgment:
    def analyze_dialogue(self, turns, triples):
        return {"turns": [{"polarity": "affirmed"} for _ in turns], "frames": []}


def fake_deps(core=None, propose=None):
    def identity_augment(turns, base_rows, pred, role, candidates):
        return copy.deepcopy(candidates)

    if propose is None:
        propose = lambda turns, ti, base_rows: []
    return SimpleNamespace(
        project_root=ROOT, core=core or FakeCore(), augment=identity_augment,
        attribution=FakeAttribution(), judgment=FakeJudgment(), propose=propose,
    )


def span_of(turns, turn, text, needle, occurrence=0):
    text = turns[turn]["text"]
    start = 0
    positions = []
    while True:
        pos = text.find(needle, start)
        if pos < 0:
            break
        positions.append(pos)
        start = pos + len(needle)
    pos = positions[occurrence]
    return [turn, *u16(text, pos, pos + len(needle))]


class Joint89Tests(unittest.TestCase):
    def test_stage_and_semantic_predicates_match_native_proposals(self):
        turns = [{"speaker": "A", "text": "🎈小林昨天买了书。"}]
        p = [0, 6, 7]
        model = J89.JointModel(model_data())

        def factory(ts, base, pred, role, base_conf, recovered):
            ctx = make_ctx(ts, pred, role, base, recovered=recovered)
            arg = [0, 2, 4] if role == "actor" else [0, 8, 9]
            return [make_item(arg, ctx, kinds={"current_global"}, m88_score=4)]

        def run(proposals):
            original = copy.deepcopy(proposals)
            deps = fake_deps(core=FakeCore(factory), propose=lambda *_: proposals)
            result = J89.process_dialogue(turns, [], deps, model)
            self.assertEqual(original, proposals)
            return result

        native = run([dict(predicate=p, prob=.94)])
        self.assertEqual({a["role"] for a in native[0]}, {"actor", "theme"})
        for candidate in (dict(span=tuple(p), score=.94), dict(predicate=tuple(p), confidence=.94),
                          dict(predicate=p, span=tuple(p), score=.94, confidence=.94, prob=.94)):
            with self.subTest(candidate=candidate):
                self.assertEqual(run([candidate]), native)
        self.assertEqual(run([dict(predicate=p, confidence=0)])[1]["predicates"], [p])
        bad = [dict(predicate=p, prob=.94, span=[0, 2, 4]),
               dict(predicate=p, prob=.94, score=True), dict(predicate=p, prob=.94, confidence=.3),
               dict(predicate=p, prob=.94, span=[False, 6, 7]), dict(span=[0, 1, 2], score=.8),
               dict(span=[1, 6, 7], score=.94), dict(predicate=p, span=p, role="time", confidence=1)]
        self.assertEqual(run(bad * 5 + [dict(span=p, score=.94)]), native)

    def test_public_audit_round_trips_through_the_integrated_json_payload(self):
        turns = [{"speaker": "A", "text": "🎈我没买书。"}, {"speaker": "B", "text": "🎈我也买书。"}]
        deps = J89.load_dependencies(ROOT, propose_override=lambda ts, i, rows: [
            dict(predicate=(i, 4, 5), prob=.95)])
        triples, audit = J89.process_dialogue(turns, [], deps, J89.JointModel(model_data()))
        self.assertTrue(triples)
        payload = dict(triples=triples, diagnostics=dict(audit=audit))
        wire = json.loads(json.dumps(payload, ensure_ascii=False, allow_nan=False))
        self.assertEqual(payload, wire)
        by_predicate = audit["attribution_by_predicate"]
        self.assertEqual(len(by_predicate), 2)
        for t in (0, 1):
            predicate = (t, 4, 5)
            self.assertIn(predicate, by_predicate)
            self.assertEqual(by_predicate[predicate], by_predicate.get(predicate))
            self.assertEqual(by_predicate[predicate]["predicate"], list(predicate))
        self.assertEqual(by_predicate[(0, 4, 5)]["polarity"], "negated")
        self.assertEqual(by_predicate[(0, 4, 5)]["evidence"][0]["span"], [0, 3, 4])
        self.assertEqual(wire["diagnostics"]["audit"]["attribution_by_predicate"]["0:4:5"],
                         by_predicate[(0, 4, 5)])
        sidecar = J89.sidecar_row(turns, triples, deps)
        self.assertEqual(sidecar["annotations"][0]["evidence"][0]["span"], [3, 4])

    def test_base_coordinates_are_lists_and_never_gain_a_later_argument(self):
        turns = [{"speaker": "A", "text": "我借了书。"}, {"speaker": "B", "text": "我还了。"}]
        base = [dict(predicate=(0, 1, 2), role="actor", span=(0, 0, 1), confidence=.9),
                dict(predicate=(0, 1, 2), role="theme", span=(1, 0, 1), confidence=.8),
                dict(predicate=(1, 1, 2), role="theme", span=(0, 3, 4), confidence=.8)]
        before = copy.deepcopy(base)
        observed = []

        def propose(ts, ti, rows):
            observed.append(rows)
            return []

        J89.process_dialogue(turns, base, fake_deps(propose=propose), J89.JointModel(model_data()))
        actor = dict(base[0], predicate=[0, 1, 2], span=[0, 0, 1])
        theme = dict(base[2], predicate=[1, 1, 2], span=[0, 3, 4])
        self.assertEqual(observed, [[actor], [actor, theme]])
        self.assertEqual(before, base)

    def test_missing_pred89_dependency_is_explicit(self):
        root = ROOT / "tmp" / "joint89" / "nonexistent_project_89"
        with self.assertRaises(J89.DependencyError) as ctx:
            J89.load_dependencies(root)
        self.assertIn("pred89", str(ctx.exception))

    def test_propose_gets_causal_base_rows_and_only_current_turn_spans(self):
        turns = [
            {"speaker": "A", "text": "小明喜欢北京。"},
            {"speaker": "B", "text": "他也喜欢上海。"},
            {"speaker": "A", "text": "后来去了广州。"},
        ]
        p0 = span_of(turns, 0, turns[0]["text"], "喜欢")
        p2 = span_of(turns, 2, turns[2]["text"], "去")
        base = [
            {"predicate": p0, "role": "actor", "span": span_of(turns, 0, turns[0]["text"], "小明"), "confidence": 0.8},
            {"predicate": p0, "role": "theme", "span": span_of(turns, 0, turns[0]["text"], "北京"), "confidence": 0.8},
            {"predicate": p2, "role": "actor", "span": span_of(turns, 0, turns[0]["text"], "小明"), "confidence": 0.7},
            {"predicate": p2, "role": "theme", "span": span_of(turns, 2, turns[2]["text"], "广州"), "confidence": 0.7},
        ]
        calls = []

        def propose(ts, ti, rows):
            calls.append({"ti": ti, "n_turns": len(ts), "base_rows": copy.deepcopy(rows)})
            # Future predicate, invalid span, and wrong turn must all be filtered.
            return [
                {"predicate": [ti, 0, 1], "prob": 0.9},
                {"predicate": [(ti + 1) % len(turns), 0, 1], "prob": 0.9},
                {"predicate": [ti, 999, 1000], "prob": 0.9},
            ]

        deps = fake_deps(propose=propose)
        triples, audit = J89.process_dialogue(turns, base, deps, J89.JointModel(model_data(accept_bias=10.0)))
        self.assertEqual([c["ti"] for c in calls], [0, 1, 2])
        for call in calls:
            self.assertEqual(call["n_turns"], call["ti"] + 1)
            for row in call["base_rows"]:
                self.assertLessEqual(row["predicate"][0], call["ti"])
                self.assertLessEqual(row["span"][0], call["ti"])
        # Only valid current-turn proposals enter the selectable predicate list.
        self.assertIn([0, 0, 1], audit["predicates"])
        self.assertNotIn([[1, 0, 1], [0, 0, 1]], audit["predicates"])
        self.assertIn(p0, audit["predicates"])
        self.assertIn(p2, audit["predicates"])

    def test_max_24_extra_predicates_and_duplicate_merge(self):
        text = "甲" * 60
        turns = [{"speaker": "A", "text": text}]
        base_pred = [0, *u16(text, 0, 1)]
        base = [{"predicate": base_pred, "role": "actor", "span": [0, *u16(text, 0, 1)],
                 "confidence": 0.7}]

        def propose(ts, ti, rows):
            items = [{"predicate": [0, *u16(text, 0, 1)], "prob": 0.95}]
            for i in range(1, 40):
                items.append({"predicate": [0, *u16(text, i, i + 1)],
                              "prob": round(1.0 - i * 0.005, 4)})
            items.append({"predicate": [0, *u16(text, 0, 1)], "prob": 0.93})
            return items

        deps = fake_deps(propose=propose)
        triples, audit = J89.process_dialogue(turns, base, deps, J89.JointModel(model_data(accept_bias=10.0)))
        preds = audit["predicates"]
        self.assertEqual(len(preds), len({tuple(p) for p in preds}))
        self.assertIn(base_pred, preds)
        extras = [p for p in preds if p != base_pred]
        self.assertLessEqual(len(extras), 24)

    def test_dual_role_joint_selection_avoids_same_span_conflict(self):
        turns = [{"speaker": "A", "text": "小明喜欢北京。"}]
        text = turns[0]["text"]
        pred = span_of(turns, 0, text, "喜欢")
        actor_x = span_of(turns, 0, text, "小明")
        theme_z = span_of(turns, 0, text, "北京")
        # Synthetic same-string alternative (valid span on same turn).
        alt_y = [0, *u16(text, 0, 1)]
        base = [
            {"predicate": pred, "role": "actor", "span": actor_x, "confidence": 0.8},
            {"predicate": pred, "role": "theme", "span": theme_z, "confidence": 0.8},
        ]

        def factory(ts, base_rows, pr, role, base_conf, recovered):
            if role == "actor":
                ctx = make_ctx(ts, pr, role, base_rows, base_span=actor_x,
                               base_type="explicit", base_surf="小明", base_conf=0.8)
                return [
                    make_item(actor_x, ctx, kinds={"base_slot", "actor_prefix"}, m88_score=5.0),
                    make_item(alt_y, ctx, kinds={"current_global"}, m88_score=4.0),
                ]
            ctx = make_ctx(ts, pr, role, base_rows, base_span=theme_z,
                           base_type="explicit", base_surf="北京", base_conf=0.8)
            return [
                make_item(actor_x, ctx, kinds={"base_slot", "theme_post"}, m88_score=5.0),
                make_item(theme_z, ctx, kinds={"base_slot", "theme_post"}, m88_score=4.9),
            ]

        deps = fake_deps(core=FakeCore(factory))
        triples, audit = J89.process_dialogue(turns, base, deps,
                                              J89.JointModel(model_data(accept_bias=10.0)))
        actor = next(t for t in triples if t["role"] == "actor")
        theme = next(t for t in triples if t["role"] == "theme")
        self.assertNotEqual(actor["span"], theme["span"])
        self.assertEqual(actor["span"], actor_x)
        self.assertEqual(theme["span"], theme_z)

    def test_anaphora_rejection_and_empty_decision(self):
        turns = [{"speaker": "A", "text": "他去了北京。"}]
        text = turns[0]["text"]
        pred = span_of(turns, 0, text, "去")
        pron = span_of(turns, 0, text, "他")
        base = [{"predicate": pred, "role": "actor", "span": pron, "confidence": 0.7},
                {"predicate": pred, "role": "theme", "span": span_of(turns, 0, text, "北京"), "confidence": 0.7}]

        def factory(ts, base_rows, pr, role, base_conf, recovered):
            if role == "actor":
                ctx = make_ctx(ts, pr, role, base_rows, base_span=pron,
                               base_type="third_person", base_surf="他", base_conf=0.7)
                return [make_item(pron, ctx, kinds={"base_slot", "pronoun_current"},
                                  m88_score=8.0, is_pronoun=1)]
            return []

        deps = fake_deps(core=FakeCore(factory))
        triples, audit = J89.process_dialogue(turns, base, deps,
                                              J89.JointModel(model_data(accept_bias=10.0)))
        self.assertEqual(triples, [])
        self.assertGreaterEqual(audit["anaphora_rejected"], 1)
        self.assertIn(pred, audit["predicates"])

        # First-person speaker pronouns remain valid role mentions.
        turns2 = [{"speaker": "A", "text": "我喜欢北京。"}]
        text2 = turns2[0]["text"]
        pred2 = span_of(turns2, 0, text2, "喜欢")
        me = span_of(turns2, 0, text2, "我")
        bj = span_of(turns2, 0, text2, "北京")
        base2 = [{"predicate": pred2, "role": "actor", "span": me, "confidence": 0.8},
                 {"predicate": pred2, "role": "theme", "span": bj, "confidence": 0.8}]

        def factory2(ts, base_rows, pr, role, base_conf, recovered):
            if role == "actor":
                ctx = make_ctx(ts, pr, role, base_rows, base_span=me,
                               base_type="first_person", base_surf="我", base_conf=0.8)
                return [make_item(me, ctx, kinds={"base_slot", "pronoun_current"}, m88_score=3.0)]
            ctx = make_ctx(ts, pr, role, base_rows, base_span=bj,
                           base_type="explicit", base_surf="北京", base_conf=0.8)
            return [make_item(bj, ctx, kinds={"base_slot", "theme_post"}, m88_score=3.0)]

        deps2 = fake_deps(core=FakeCore(factory2))
        triples2, _ = J89.process_dialogue(turns2, base2, deps2,
                                           J89.JointModel(model_data(accept_bias=10.0)))
        self.assertEqual({t["role"] for t in triples2}, {"actor", "theme"})

    def test_current_history_conflict_and_pronoun_history_override(self):
        turns = [{"speaker": "A", "text": "小明去了北京。"}]
        text = turns[0]["text"]
        pred = span_of(turns, 0, text, "去")
        cur = span_of(turns, 0, text, "小明")
        hist = span_of(turns, 0, text, "北京")
        bj = span_of(turns, 0, text, "北京")
        base = [{"predicate": pred, "role": "actor", "span": cur, "confidence": 0.8},
                {"predicate": pred, "role": "theme", "span": bj, "confidence": 0.8}]

        def factory(ts, base_rows, pr, role, base_conf, recovered):
            if role == "actor":
                ctx = make_ctx(ts, pr, role, base_rows, base_span=cur,
                               base_type="explicit", base_surf="小明", base_conf=0.8)
                return [
                    make_item(cur, ctx, kinds={"base_slot", "actor_prefix"}, m88_score=4.0),
                    make_item(hist, ctx, kinds={"hist_subject"}, m88_score=4.2,
                              is_history=1, is_current=0),
                ]
            ctx = make_ctx(ts, pr, role, base_rows, base_span=bj,
                           base_type="explicit", base_surf="北京", base_conf=0.8)
            return [make_item(bj, ctx, kinds={"base_slot", "theme_post"}, m88_score=3.0)]

        deps = fake_deps(core=FakeCore(factory))
        triples, audit = J89.process_dialogue(turns, base, deps,
                                              J89.JointModel(model_data(accept_bias=10.0)))
        actor = next(t for t in triples if t["role"] == "actor")
        self.assertEqual(actor["span"], cur)
        self.assertGreaterEqual(audit["history_conflicts"], 1)

        # A third-person placeholder is resolved to a strongly supported historical antecedent.
        turns2 = [{"speaker": "A", "text": "周明远去了北京。"},
                  {"speaker": "B", "text": "他喜欢北京。"}]
        t2 = turns2[1]["text"]
        pred2 = span_of(turns2, 1, t2, "喜欢")
        pron = span_of(turns2, 1, t2, "他")
        hist_ant = span_of(turns2, 0, turns2[0]["text"], "周明远")
        bj2 = span_of(turns2, 1, t2, "北京")
        base2 = [{"predicate": pred2, "role": "actor", "span": pron, "confidence": 0.65},
                 {"predicate": pred2, "role": "theme", "span": bj2, "confidence": 0.7}]

        def factory2(ts, base_rows, pr, role, base_conf, recovered):
            if role == "actor":
                ctx = make_ctx(ts, pr, role, base_rows, base_span=pron,
                               base_type="third_person", base_surf="他", base_conf=0.65)
                return [
                    make_item(pron, ctx, kinds={"base_slot", "pronoun_current"}, m88_score=0.5),
                    make_item(hist_ant, ctx, kinds={"hist_subject"}, m88_score=4.2,
                              is_history=1, is_current=0),
                ]
            ctx = make_ctx(ts, pr, role, base_rows, base_span=bj2,
                           base_type="explicit", base_surf="北京", base_conf=0.7)
            return [make_item(bj2, ctx, kinds={"base_slot", "theme_post"}, m88_score=3.0)]

        deps2 = fake_deps(core=FakeCore(factory2))
        triples2, _ = J89.process_dialogue(turns2, base2, deps2,
                                           J89.JointModel(model_data(accept_bias=10.0)))
        actor2 = next(t for t in triples2 if t["role"] == "actor")
        self.assertEqual(actor2["span"], hist_ant)

    def test_predicate_competition_overlap_and_low_prob_empty_decision(self):
        turns = [{"speaker": "A", "text": "甲乙喜欢丙丁。"}]
        text = turns[0]["text"]
        p1 = [0, *u16(text, 0, 2)]
        p2 = [0, *u16(text, 1, 3)]
        p3 = [0, *u16(text, 2, 4)]
        low = [0, *u16(text, 4, 6)]

        def propose(ts, ti, rows):
            return [
                {"predicate": p1, "prob": 0.9},
                {"predicate": p2, "prob": 0.8},
            ]

        def factory(ts, base_rows, pr, role, base_conf, recovered):
            if role == "actor":
                ctx = make_ctx(ts, pr, role, base_rows, base_span=None,
                               base_type="missing", base_conf=0.0, recovered=recovered)
                return [make_item([0, *u16(text, 0, 2)], ctx,
                                  kinds={"current_global"}, m88_score=5.0)]
            ctx = make_ctx(ts, pr, role, base_rows, base_span=None,
                           base_type="missing", base_conf=0.0, recovered=recovered)
            return [make_item([0, *u16(text, 4, 6)], ctx,
                              kinds={"theme_post"}, m88_score=5.0)]

        deps = fake_deps(core=FakeCore(factory), propose=propose)
        triples, audit = J89.process_dialogue(turns, [], deps,
                                              J89.JointModel(model_data(accept_bias=10.0)))
        out_preds = {tuple(t["predicate"]) for t in triples}
        self.assertEqual(out_preds, {tuple(p1)})
        self.assertIn(p1, audit["predicates"])
        self.assertIn(p2, audit["predicates"])
        self.assertGreaterEqual(audit["predicate_conflicts"], 1)

        # Low-probability proposed predicate -> empty decision, but still recorded as offered.
        def low_propose(ts, ti, rows):
            return [{"predicate": low, "prob": 0.05}]

        deps_low = fake_deps(core=FakeCore(factory), propose=low_propose)
        triples_low, audit_low = J89.process_dialogue(
            turns, [], deps_low, J89.JointModel(model_data(accept_bias=10.0, pred_min_prob=0.2)))
        self.assertEqual(triples_low, [])
        self.assertIn(low, audit_low["predicates"])
        self.assertGreaterEqual(audit_low["empty_decisions"], 1)

    def test_causality_short_and_long_prefix_identical(self):
        short = [{"speaker": "A", "text": "小明喜欢北京。"}]
        long = short + [
            {"speaker": "B", "text": "未来出现不同实体。"},
            {"speaker": "A", "text": "后来又有另一个地点。"},
        ]
        text = short[0]["text"]
        pred = span_of(short, 0, text, "喜欢")
        actor = span_of(short, 0, text, "小明")
        theme = span_of(short, 0, text, "北京")
        base = [{"predicate": pred, "role": "actor", "span": actor, "confidence": 0.8},
                {"predicate": pred, "role": "theme", "span": theme, "confidence": 0.8}]

        def propose(ts, ti, rows):
            # If full future turns were passed, this would change the proposal on turn 0.
            prob = 0.9 if len(ts) <= 1 else 0.1
            return [{"predicate": [ti, 0, 1], "prob": prob}]

        def factory(ts, base_rows, pr, role, base_conf, recovered):
            if len(ts) > 1 and pr[0] == 0:
                # Future turns must not let a fake inject a future-span candidate.
                pass
            if role == "actor":
                ctx = make_ctx(ts, pr, role, base_rows, base_span=actor,
                               base_type="explicit", base_surf="小明", base_conf=0.8)
                return [make_item(actor, ctx, kinds={"base_slot", "actor_prefix"}, m88_score=4.0)]
            ctx = make_ctx(ts, pr, role, base_rows, base_span=theme,
                           base_type="explicit", base_surf="北京", base_conf=0.8)
            return [make_item(theme, ctx, kinds={"base_slot", "theme_post"}, m88_score=4.0)]

        deps = fake_deps(core=FakeCore(factory), propose=propose)
        model = J89.JointModel(model_data(accept_bias=10.0))
        a, aud_a = J89.process_dialogue(short, base, deps, model)
        b, aud_b = J89.process_dialogue(long, base, deps, model)
        self.assertEqual([t for t in a if t["predicate"][0] == 0],
                         [t for t in b if t["predicate"][0] == 0])
        self.assertEqual([p for p in aud_a["predicates"] if p[0] == 0],
                         [p for p in aud_b["predicates"] if p[0] == 0])
        self.assertTrue(all(t["span"][0] <= t["predicate"][0] for t in b))

    def test_real_attribution_factuality_and_sidecar(self):
        if not (ROOT / "mention88" / "mentions.py").is_file():
            self.skipTest("mention88 not present")
        deps = J89.load_dependencies(
            ROOT, propose_override=lambda turns, ti, rows: [],
            augment_override=lambda turns, base_rows, pred, role, cands: copy.deepcopy(cands))
        factual = [{"speaker": "A", "text": "小王去了北京。"}]
        reported = [{"speaker": "A", "text": "据报道，小王去了北京。"}]

        def base_for(turns):
            t = turns[0]["text"]
            pred = span_of(turns, 0, t, "去")
            return [{"predicate": pred, "role": "actor", "span": span_of(turns, 0, t, "小王"), "confidence": 0.8},
                    {"predicate": pred, "role": "theme", "span": span_of(turns, 0, t, "北京"), "confidence": 0.8}]

        model = J89.JointModel(model_data(accept_bias=10.0, m88_weight=0.0))
        tf, af = J89.process_dialogue(factual, base_for(factual), deps, model)
        tr, ar = J89.process_dialogue(reported, base_for(reported), deps, model)
        self.assertTrue(tf and tr)
        self.assertLess(min(t["confidence"] for t in tr), min(t["confidence"] for t in tf))
        pred_r = base_for(reported)[0]["predicate"]
        self.assertEqual(ar["attribution_by_predicate"][tuple(pred_r)]["source"],
                         "reported_other")
        side = J89.sidecar_row(reported, tr, deps, line=1)
        self.assertIn("annotations", side)
        self.assertIn("frames", side)
        ann = next(a for a in side["annotations"] if a["predicate"] == pred_r)
        self.assertEqual(ann["factual_commitment"], "not_asserted")
        self.assertTrue(any("attribution87" in f for f in side["frames"]))

    def test_cli_run_file_schema_candidates_and_refuse_overwrite(self):
        (ROOT / "tmp" / "joint89").mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / "tmp" / "joint89") as td:
            td = Path(td)
            inp = td / "in.jsonl"
            base = td / "base.jsonl"
            out = td / "out.jsonl"
            side = td / "side.jsonl"
            cand = td / "cand.jsonl"
            turns = [{"speaker": "A", "text": "小明喜欢北京。"}]
            text = turns[0]["text"]
            pred = span_of(turns, 0, text, "喜欢")
            actor = span_of(turns, 0, text, "小明")
            theme = span_of(turns, 0, text, "北京")
            base_triples = [
                {"predicate": pred, "role": "actor", "span": actor, "confidence": 0.8},
                {"predicate": pred, "role": "theme", "span": theme, "confidence": 0.8},
            ]
            inp.write_text(json.dumps({"turns": turns}, ensure_ascii=False) + "\n", encoding="utf-8")
            base.write_text(json.dumps({"triples": base_triples}, ensure_ascii=False) + "\n", encoding="utf-8")

            def factory(ts, base_rows, pr, role, base_conf, recovered):
                if role == "actor":
                    ctx = make_ctx(ts, pr, role, base_rows, base_span=actor,
                                   base_type="explicit", base_surf="小明", base_conf=0.8)
                    return [make_item(actor, ctx, kinds={"base_slot", "actor_prefix"}, m88_score=4.0)]
                ctx = make_ctx(ts, pr, role, base_rows, base_span=theme,
                               base_type="explicit", base_surf="北京", base_conf=0.8)
                return [make_item(theme, ctx, kinds={"base_slot", "theme_post"}, m88_score=4.0)]

            def propose(ts, ti, rows):
                return [{"predicate": [ti, 0, 1], "prob": 0.7}]

            deps = fake_deps(core=FakeCore(factory), propose=propose)
            model = J89.JointModel(model_data(accept_bias=10.0))
            n = J89.run_file(inp, base, out, side, cand, deps=deps, model=model)
            self.assertEqual(n, 1)
            out_row = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(set(out_row), {"triples"})
            self.assertEqual({t["role"] for t in out_row["triples"]}, {"actor", "theme"})
            cand_row = json.loads(cand.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(set(cand_row), {"predicates"})
            self.assertIn(pred, cand_row["predicates"])
            self.assertIn([0, 0, 1], cand_row["predicates"])
            self.assertEqual(cand_row["predicates"], sorted(cand_row["predicates"]))
            side_row = json.loads(side.read_text(encoding="utf-8").splitlines()[0])
            self.assertIn("annotations", side_row)
            self.assertIn("turns", side_row)
            with self.assertRaises(FileExistsError):
                J89.run_file(inp, base, out, side, cand, deps=deps, model=model)


if __name__ == "__main__":
    unittest.main(verbosity=2)
