#!/usr/bin/env python3
"""Synthetic/independent tests for joint88 (written before implementation)."""
from __future__ import annotations

import copy
import io
import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joint88  # noqa: E402
import joint88.run as J88
import link87
from link87 import core
from mention88 import link_mentions, mentions
from s90_integrated.schema import ContractError, validate_result, validate_span


def u16(text: str, start: int, end: int) -> list[int]:
    off = [0]
    for ch in text:
        off.append(off[-1] + (2 if ord(ch) > 0xFFFF else 1))
    return [off[start], off[end]]


def item(span, *, kinds, ctx, is_history=0, is_current=0, from_base=0.0,
         role_actor=0.0, role_theme=0.0, score=0.0, **extra):
    cand = {
        "span": list(span), "from_base": from_base, "role_actor": role_actor,
        "role_theme": role_theme, "base_conf": 0.0, "base_source": 0.0,
        "score": score, "kinds": set(kinds), "source_score": score,
        "clause_initial": 0.0, "is_history": float(is_history),
        "is_current": float(is_current), "is_pronoun_proposal": 0.0,
    }
    out = {"cand": cand, "ctx": ctx}
    out.update(extra)
    return out


def model_data(*, link_weight=0.0, accept_bias=8.0, accept_threshold=0.5,
               pred_bias=8.0, pred_threshold=0.3, m88_fallback=1.0,
               attr_add_reported=0.0, attr_factor_reported=0.65,
               recover_empty=True, recover_partial=True):
    return {
        "version": "joint88.test",
        "link": {"features": ["bias"], "weights": [link_weight], "bias": 0.0},
        "accept": {"features": ["bias"], "weights": [0.0], "bias": accept_bias},
        "accept_threshold": accept_threshold,
        "recovered_accept_threshold": max(0.01, accept_threshold - 0.1),
        "base_retain_margin": 0.5,
        "predicate_recovery": {
            "features": ["bias"], "weights": [0.0],
            "bias": pred_bias, "threshold": pred_threshold,
        },
        "recover_empty": recover_empty,
        "recover_partial": recover_partial,
        "recover_partial_threshold": 0.9,
        "max_recovered_per_turn": 2,
        "joint": {
            "m88_fallback_weight": m88_fallback,
            "m88_weights": {},
            "attribution_threshold_add": {
                "asserted": 0.0, "not_asserted": attr_add_reported,
                "unknown": attr_add_reported,
            },
            "attribution_confidence_factor": {
                "asserted": 1.0, "not_asserted": attr_factor_reported,
                "unknown": attr_factor_reported,
            },
        },
    }


def base_for(turns, text, pred_text, actor_text, theme_text, turn=0, need=1):
    text = turns[turn]["text"]
    ps = text.index(pred_text)
    aa = text.index(actor_text)
    ta = text.index(theme_text, ps + len(pred_text)) if need == 1 else text.index(theme_text)
    p = [turn, *u16(text, ps, ps + len(pred_text))]
    a = [turn, *u16(text, aa, aa + len(actor_text))]
    t = [turn, *u16(text, ta, ta + len(theme_text))]
    return [
        {"predicate": p, "role": "actor", "span": a, "confidence": 0.82},
        {"predicate": p, "role": "theme", "span": t, "confidence": 0.78},
    ]


class FakeCore:
    """Minimal independent object with the link87 public surface joint88 uses."""
    def __init__(self):
        self.calls = []

    def build_slot_candidates(self, turns, base_rows, pred, role, base_conf=None, recovered=False):
        self.calls.append(("build", tuple(pred), role, recovered))
        text = turns[pred[0]]["text"]
        if role == "actor":
            span = [pred[0], *u16(text, 0, 2)]
            kind = "base_slot" if base_rows else "pronoun_current"
        else:
            span = [pred[0], *u16(text, 2, 4)]
            kind = "base_slot" if base_rows else "theme_post"
        ctx = {
            "pred": list(pred), "role": role, "pred_turn": pred[0], "turns": turns,
            "current_speaker": turns[pred[0]]["speaker"],
            "base_span": span if base_rows else None,
            "query_span": None, "base_surf": "甲乙", "base_type": "explicit",
            "base_conf": float(base_conf if base_conf is not None else 0.8),
            "has_base_slot": bool(base_rows), "recovered": bool(recovered),
        }
        return [item(span, kinds={kind}, ctx=ctx, is_current=1, from_base=bool(base_rows),
                     role_actor=0.7 if role == "actor" else 0.0,
                     role_theme=0.7 if role == "theme" else 0.0, score=0.7)]

    def featurize_link(self, it):
        return {"bias": 1.0, "is_history": float(bool(it["cand"].get("is_history")))}

    def featurize_accept(self, ctx, scored, best_idx, pred_meta=None):
        return {"bias": 1.0}

    def featurize_predicate(self, it, turns):
        return {"bias": 1.0}

    def propose_recovery_predicates(self, turns, turn):
        self.calls.append(("propose", turn))
        text = turns[turn]["text"]
        return [{"predicate": [turn, *u16(text, 2, 4)], "surface": text[2:4],
                 "score": 0.9, "flags": {"after_pronoun"}, "a": 2, "b": 4, "turn": turn}]

    def valid_span(self, turns, span):
        return (isinstance(span, list) and len(span) == 3 and 0 <= span[0] < len(turns)
                and 0 <= span[1] < span[2] <= len(turns[span[0]]["text"].encode("utf-16-le")) // 2)


class FakeAttribution:
    def analyze_text(self, text, predicates):
        return [{"polarity": "affirmed", "modality": "factual", "source": "speaker",
                 "factual_commitment": "asserted", "evidence": []} for _ in predicates]


class FakeJudgment:
    def analyze_dialogue(self, turns, triples):
        return {"turns": [{"polarity": "affirmed"} for _ in turns], "frames": []}


def fake_deps(core=None):
    calls = []

    def augment(turns, base_rows, pred, role, candidates):
        calls.append({
            "turns": turns, "base_rows": copy.deepcopy(base_rows),
            "pred": list(pred), "role": role, "n_candidates": len(candidates),
            "original_spans": [list(x["cand"]["span"]) for x in candidates],
        })
        out = copy.deepcopy(candidates)
        ctx = candidates[0]["ctx"] if candidates else {}
        if role == "actor":
            extra_span = [pred[0], *u16(turns[pred[0]]["text"], 0, 2)]
            if base_rows:
                extra_span = [0, *u16(turns[0]["text"], 0, 2)]
        else:
            extra_span = [0, *u16(turns[0]["text"], 2, 4)]
            if pred[0] == 0:
                extra_span = [0, *u16(turns[0]["text"], 2, 4)]
        extra = item(extra_span, kinds={"m88_history"}, ctx=ctx,
                     is_history=int(extra_span[0] < pred[0]), is_current=int(extra_span[0] == pred[0]),
                     score=0.6, m88_bind=5.0)
        extra["cand"]["m88_confidence"] = 5.0
        out.append(extra)
        return out

    return SimpleNamespace(
        project_root=ROOT, core=core or FakeCore(), augment=augment,
        attribution=FakeAttribution(), judgment=FakeJudgment(), rerank=None,
        calls=calls,
    )


class LinkInputTests(unittest.TestCase):
    def test_every_utf16_boundary_matches_the_integration_contract(self):
        text = "🎈𠮷小陈e\u0301👩‍🔧。"
        turns = [{"speaker": "A", "text": text}]
        offsets = link87.u16_offsets(text)
        self.assertEqual(offsets, [0, 2, 4, 5, 6, 7, 8, 10, 11, 13, 14])
        for start in range(-1, offsets[-1] + 2):
            for end in range(-1, offsets[-1] + 2):
                span = (0, start, end)
                try:
                    validate_span(span, turns)
                except ContractError:
                    self.assertFalse(link87.valid_span(turns, span), span)
                    self.assertEqual(link87.surface(turns, span), "", span)
                else:
                    self.assertTrue(link87.valid_span(turns, span), span)
                    expected = text[offsets.index(start):offsets.index(end)]
                    self.assertEqual(link87.surface(turns, span), expected, span)

    def test_no_coordinate_coercion_in_proposals_or_role_history(self):
        turns = [{"speaker": "A", "text": "小许买了帽子。"},
                 {"speaker": "B", "text": "她收好了它。"}]
        for bad in ([False, 0, 2], [0, True, 2], [0, 0, 2.0], [0, "0", 2],
                    [0, 0, float("inf")], [0, 0], [0, 1, 1], [-1, 0, 2]):
            with self.subTest(span=bad):
                self.assertFalse(link87.valid_span(turns, bad))
                self.assertEqual(link87.surface(turns, bad), "")
                self.assertEqual(link87.build_slot_candidates(turns, [], bad, "actor"), [])
                self.assertEqual(mentions.augment(turns, [], bad, "actor", []), [])
                row = dict(predicate=bad, role="actor", span=[0, 0, 2])
                self.assertFalse(list(core.history_role_rows(turns, [row], 1, pred=[1, 1, 3])))
                with self.assertRaises(ContractError):
                    link87.prepare_links(turns, [row])

    def test_prepare_copies_supported_links_and_preserves_compound_arguments(self):
        turns = [{"speaker": "A", "text": "天晴了。", "extra": True},
                 {"speaker": "B", "text": "她看天。"}]
        rows = [dict(predicate=(0, 0, 2), role="actor", span=[0, 0, 1], extra=1),
                dict(predicate=[1, 1, 2], role="theme", span=(0, 0, 1), confidence=0),
                dict(predicate=[1, 1, 2], role="time", span=[0, 0, 1])]
        before = copy.deepcopy((turns, rows))
        clean, links = link87.prepare_links(turns, {"triples": rows})
        self.assertEqual(clean[0], {"speaker": "A", "text": "天晴了。"})
        self.assertEqual(links, [
            dict(predicate=[0, 0, 2], role="actor", span=[0, 0, 1], confidence=0.5),
            dict(predicate=[1, 1, 2], role="theme", span=[0, 0, 1], confidence=0.0)])
        self.assertEqual(link87.prepare_links(turns, rows), (clean, links))
        self.assertEqual(link87.prepare_links(turns), (clean, []))
        clean[0].clear()
        links[0]["span"][1] = 9
        links[1]["predicate"].clear()
        self.assertEqual((turns, rows), before)

    def test_rejects_bad_geometry_confidence_and_input_shape(self):
        turns = [{"speaker": "A", "text": "🎈小陈收好相机。"},
                 {"speaker": "B", "text": "好的。"}]
        row = dict(predicate=[0, 4, 6], role="actor", span=[0, 2, 4])
        bad = [{}, {"triples": None}, [None], [dict(row, role="other")],
               [dict(row, span=[1, 0, 1])], [dict(row, span=[0, 4, 6])],
               [dict(row, span=[0, 3, 5])], [dict(row, span=[0, 1, 4])]]
        bad += [[dict(row, confidence=c)] for c in (False, "0.2", -0.1, 1.1, float("nan"),
                                                    float("inf"), 10**400)]
        for value in bad:
            with self.subTest(rows=value), self.assertRaises(ContractError):
                link87.prepare_links(turns, value)
        for text in ("  ", "\ud800"):
            with self.assertRaises(ContractError):
                link87.prepare_links([{"speaker": "A", "text": text}])

    def test_replay_metadata_must_match_the_original_turn_and_role(self):
        turns = [dict(speaker="A", text="小陈买了相机。"),
                 dict(speaker="B", text="🎈她收好了它。她出门了。")]
        link = dict(predicate=(1, 3, 5), role="actor", span=(0, 0, 2),
                    mention_span=(1, 2, 3), is_history=True)
        _, rows = link87.prepare_links(turns, [link])
        self.assertEqual(rows, [dict(predicate=[1, 3, 5], role="actor", span=[0, 0, 2],
                                     mention_span=[1, 2, 3], is_history=True, confidence=0.5)])
        # The low-level feature API also accepts tuples. Python equality
        # alone would let True and 3.0 impersonate valid indices here.
        for mention, expected in ((link["mention_span"], [1, 2, 3]),
                                  ([True, 2, 3], [0, 0, 2]), ([1, 2, 3.0], [0, 0, 2])):
            pool = core.build_slot_candidates(turns, [dict(link, mention_span=mention)],
                                              link["predicate"], "actor")
            self.assertEqual(pool[0]["ctx"]["base_span"], expected)
        bad = [dict(link, mention_span=m) for m in (
            None, [1, 1, 3], [1, 2, 3.0], [True, 2, 3], [0, 0, 2], [1, 6, 7], [1, 8, 9])]
        bad.extend([dict(link, role="theme"), dict(link, is_history=False), dict(link, is_history=1)])
        with patch.object(J88.JointModel, "load", side_effect=AssertionError):
            for row in bad:
                with self.subTest(row=row):
                    with self.assertRaises(ContractError):
                        joint88.decode(turns, {"triples": [row]})
                    for propose in (link87.link_candidates, link_mentions):
                        with self.assertRaises(ContractError):
                            propose(turns, link["predicate"], "actor", base_rows=[row])


class PublicMentionTests(unittest.TestCase):
    def test_link_and_mention_pools_keep_the_role_query_on_resolved_input(self):
        from s90_lanes.integration.api import _arguments

        first, second = "🎈小陈买了相机。", "她收好了它。"
        for lines in ((first, second), (first + second,)):
            turns = [dict(speaker="AB"[i], text=t) for i, t in enumerate(lines)]
            history = base_for(turns, "", "买", "小陈", "相机")
            query = base_for(turns, "", "收好", "她", "它", turn=len(lines) - 1)
            resolved = [dict(row, span=old["span"]) for row, old in zip(query, history)]
            for given in (query, resolved):
                base = {"triples": history + given}
                before = copy.deepcopy(base)
                for row, old in zip(query, history):
                    with self.subTest(lines=lines, role=row["role"], resolved=given == resolved):
                        pred, role = tuple(row["predicate"]), row["role"]
                        raw = core.build_slot_candidates(turns, base["triples"], pred, role)
                        initial = link87.link_candidates(turns, pred, role, base_rows=base)
                        pool = link_mentions(turns, pred, role, base_rows=base)
                        self.assertEqual([r["span"] for r in initial], [i["cand"]["span"] for i in raw])
                        self.assertEqual(pool[:len(initial)], initial)
                        decoded = json.loads(json.dumps(pool, allow_nan=False))
                        self.assertEqual(_arguments(decoded, turns, with_predicate=True,
                                                    predicates={pred}), pool)
                        match, = [r for r in pool if r["span"] == old["span"]]
                        self.assertEqual(match["is_history"], len(lines) == 2)
                        for link in pool:
                            self.assertEqual(link["role"], role)
                            self.assertEqual(link["mention_span"], row["span"])
                            self.assertNotIn("ctx", link)
                        match["mention_span"].clear()
                        self.assertTrue(all(r["mention_span"] for r in pool if r is not match))
                self.assertEqual(base, before)

    def test_no_query_from_a_possessor_or_another_role(self):
        turns = [dict(speaker="A", text="🎈她说我收好了他的相机。")]
        for propose in (link87.link_candidates, link_mentions):
            for role in ("actor", "theme"):
                pool = propose(turns, (0, 5, 7), role)
                self.assertTrue(pool)
                self.assertFalse(any("mention_span" in row for row in pool))
                with self.assertRaises(ContractError):
                    propose(turns, (0, 1, 7), role)
            with self.assertRaises(ContractError):
                propose(turns, (0, 5, 7), "experiencer")

    def test_projection_preserves_original_then_augmented_candidates(self):
        name = "星港国际大酒店(浦东机场二号航站楼店)"
        turns = [{"speaker": "B", "text": "🎈为您推荐" + name + "，这里服务不错。"},
                 {"speaker": "A", "text": "这家酒店提供早餐吗？"}]
        pred = (1, 4, 6)
        base = core.build_slot_candidates(turns, [], list(pred), "actor")
        augmented = mentions.augment(turns, [], list(pred), "actor", base)
        links = link_mentions(turns, pred, "actor")
        self.assertEqual([r["span"] for r in links], [it["cand"]["span"] for it in augmented])
        self.assertEqual(len(set(tuple(r["span"]) for r in links)), len(links))
        self.assertLessEqual(len(links), len(base) + 32)
        self.assertEqual(json.loads(json.dumps(links, allow_nan=False)), links)
        self.assertNotIn(name, json.dumps(links, ensure_ascii=False))
        for i, link in enumerate(links):
            self.assertEqual(link["predicate"], list(pred))
            self.assertEqual(link["role"], "actor")
            self.assertEqual(link["status"], "candidate")
            self.assertEqual(link["confidence"], 0.0)
            self.assertEqual(link["evidence"], sorted(augmented[i]["cand"]["kinds"]))
            self.assertEqual(link["provenance"]["route"], "link87" if i < len(base) else "mention88")
        found = next(r for r in links if core.surface(turns, r["span"]) == name)
        self.assertEqual(found["provenance"]["route"], "mention88")
        self.assertTrue(found["is_history"])
        self.assertEqual(found["span"][1], 6)

    def test_public_pool_is_causal_detached_and_deterministic(self):
        turns = [{"speaker": "A", "text": "🎈小陈买了相机。"},
                 {"speaker": "B", "text": "他拿出了它。小吴收好手表。"},
                 {"speaker": "A", "text": "小李捡到雨伞。"}]
        prev = base_for(turns, "", "买", "小陈", "相机")
        query = base_for(turns, "", "拿出", "他", "它", turn=1)
        later = (base_for(turns, "", "收好", "小吴", "手表", turn=1)
                 + base_for(turns, "", "捡到", "小李", "雨伞", turn=2))
        rows = prev + query + later
        pred = query[0]["predicate"]
        before = copy.deepcopy((turns, rows))
        for role in ("actor", "theme"):
            links = link_mentions(turns, pred, role, base_rows={"triples": rows})
            prefix = link_mentions(turns[:2], pred, role, base_rows=prev + query)
            self.assertEqual(links, prefix)
            self.assertTrue(any("hist_base" in r["evidence"] for r in links))
            self.assertTrue(all(r["span"][0] <= 1 for r in links))
            links[0]["predicate"].clear()
            links[0]["span"].clear()
            self.assertEqual(links[1:], prefix[1:])
        self.assertEqual((turns, rows), before)

    def test_public_pool_rejects_non_roles_and_split_utf16(self):
        turns = [{"speaker": "A", "text": "🎈小陈买了相机。"}]
        for pred, role in (([0, 4, 5], "location"), ([0, 1, 3], "actor"),
                           ([0, 0, 1], "theme"), ([0, 4.0, 5], "actor")):
            with self.assertRaises(ContractError):
                link_mentions(turns, pred, role)


class SlotQueryTests(unittest.TestCase):
    def test_passive_markers_reverse_the_disposal_roles(self):
        for text, verb, actor, theme in (("包裹被小杨签收了。", "签收", "小杨", "包裹"),
                                         ("被子被室友拿走了。", "拿走", "室友", "被子"),
                                         ("先等等，文件由小周保管。", "保管", "小周", "文件"),
                                         ("快递已经被小江拿走了。", "拿走", "小江", "快递"),
                                         ("旧资料被编辑仔细校对了。", "校对", "编辑", "旧资料"),
                                         ("会议资料由总经理保管。", "保管", "总经理", "会议资料"),
                                         ("这本书被小王在昨天买下了。", "买下", "小王", "这本书"),
                                         ("昨天那台电脑被小胡修好了。", "修好", "小胡", "那台电脑"),
                                         ("那张照片被我删掉了。", "删掉", "我", "那张照片")):
            turns = [{"speaker": "A", "text": text}]
            start = text.index(verb)
            pred = [0, *u16(text, start, start + len(verb))]
            for role, word in (("actor", actor), ("theme", theme)):
                with self.subTest(text=text, role=role):
                    pool = core.build_slot_candidates(turns, [], pred, role)
                    marked = [core.surface(turns, it["cand"]["span"]) for it in pool
                              if "passive" in it["cand"]["kinds"]]
                    self.assertEqual(marked, [word])
                    if role == "theme":
                        self.assertNotIn(actor, [core.surface(turns, it["cand"]["span"]) for it in pool
                                                 if "theme_ba" in it["cand"]["kinds"]])
                        patient = next(x for x in pool if "passive" in x["cand"]["kinds"])
                        self.assertNotIn("violates_role_order", core.featurize_link(patient))
                        scored = [dict(patient, logit=1.0, prob=J88.sigmoid(1.0))]
                        self.assertNotIn("best_order_violation",
                                         core.featurize_accept(patient["ctx"], scored, 0))

    def test_passive_pair_needs_two_overt_participants(self):
        for text, verb in (("新被子洗好了。", "洗好"), ("他自由选择。", "选择"),
                           ("他被迫离开。", "离开"), ("包裹被签收了。", "签收"),
                           ("他把行李拿走了。", "拿走"), ("这件事由于天气耽搁了。", "耽搁")):
            start = text.index(verb)
            turns = [{"speaker": "A", "text": text}]
            for role in ("actor", "theme"):
                pool = core.build_slot_candidates(turns, [], [0, start, start + len(verb)], role)
                self.assertFalse(any("passive" in it["cand"]["kinds"] for it in pool), text)

    def test_disposal_needs_two_local_arguments_and_a_structural_marker(self):
        for text, verb in (("小周将于明天出发。", "出发"), ("小林将在车站等候。", "等候"),
                           ("小何将会亲自办理。", "办理"), ("我将要去北京。", "去"),
                           ("小李拿了一把伞出门。", "出门"), ("门把手坏了。", "坏"),
                           ("小周把握机会出发。", "出发"), ("把材料交过来。", "交"),
                           ("组长把它收好了。", "收好"), ("小王把书拿走，后来归还了。", "归还")):
            turns = [{"speaker": "A", "text": text}]
            start = text.index(verb)
            for role in ("actor", "theme"):
                pool = core.build_slot_candidates(turns, [], [0, start, start + len(verb)], role)
                self.assertFalse(any("disposal" in it["cand"]["kinds"] for it in pool), text)

    def test_predicate_is_not_its_own_argument(self):
        turns = [{"speaker": "A", "text": "小陈昨夜没睡好。"},
                 {"speaker": "B", "text": "又喝绿茶了？"}]
        pred = [1, 1, 2]
        base = [{"predicate": pred, "role": "theme", "span": [1, 2, 4], "confidence": 0.8}]
        for role in ("actor", "theme"):
            items = core.build_slot_candidates(turns, base, pred, role)
            self.assertTrue(items)
            for it in items:
                t, a, b = it["cand"]["span"]
                self.assertFalse(t == 1 and a <= 1 and b >= 2)
        deps = J88.load_dependencies(ROOT)
        model = J88.JointModel.load(ROOT / "artifacts/baselines_s90/fit88.json")
        triples, _ = J88.process_dialogue(turns, base, deps, model, enable_recovery=False)
        self.assertEqual({t["role"]: t["span"] for t in triples},
                         {"actor": [0, 0, 2], "theme": [1, 2, 4]})

    def test_invalid_forward_link_cannot_anchor_an_earlier_slot(self):
        turns = [{"speaker": "A", "text": "她去了车站。"},
                 {"speaker": "B", "text": "小敏来了。"}]
        pred = [0, 1, 2]
        malformed = [{"predicate": pred, "role": "actor", "span": [1, 0, 2]}]
        for target in (pred, [1, 2, 3]):
            clean = core.build_slot_candidates(turns, [], target, "actor")
            self.assertEqual(clean, core.build_slot_candidates(turns, malformed, target, "actor"))

    def test_later_predicate_in_same_turn_cannot_leak_base_mentions(self):
        text = "小王去了北京，后来小李去了上海。"
        turns = [{"speaker": "A", "text": text}]

        def span(needle, start=0):
            a = text.index(needle, start)
            return [0, *u16(text, a, a + len(needle))]

        first_start = text.index("去")
        second_start = text.index("去", first_start + 1)
        first_pred = [0, *u16(text, first_start, first_start + 1)]
        second_pred = [0, *u16(text, second_start, second_start + 1)]
        first_rows = [
            {"predicate": first_pred, "role": "actor", "span": span("小王"), "confidence": 0.9},
            {"predicate": first_pred, "role": "theme", "span": span("北京"), "confidence": 0.9},
        ]
        future_rows = first_rows + [
            {"predicate": second_pred, "role": "actor", "span": span("小李"), "confidence": 0.9},
            {"predicate": second_pred, "role": "theme", "span": span("上海"), "confidence": 0.9},
        ]

        pool = core.build_slot_candidates(turns, future_rows, first_pred, "actor")
        later_actor = span("小李")
        self.assertFalse(any(item["cand"]["span"] == later_actor
                             and "base_mention" in item["cand"]["kinds"]
                             for item in pool))

        deps = J88.load_dependencies(ROOT)
        model = J88.JointModel.load(ROOT / "artifacts/baselines_s90/fit88.json")
        augment_calls = []
        real_augment = deps.augment

        def record_augment(turns, base_rows, pred, role, candidates):
            augment_calls.append({"pred": list(pred), "base_rows": copy.deepcopy(base_rows)})
            return real_augment(turns, base_rows, pred, role, candidates)

        deps.augment = record_augment
        clean, _ = J88.process_dialogue(turns, first_rows, deps, model, False)
        polluted, _ = J88.process_dialogue(turns, future_rows, deps, model, False)
        clean_first = [item for item in clean if item["predicate"] == first_pred]
        polluted_first = [item for item in polluted if item["predicate"] == first_pred]
        self.assertEqual(polluted_first, clean_first)
        first_calls = [call for call in augment_calls if call["pred"] == first_pred]
        self.assertTrue(first_calls)
        self.assertTrue(all(row["predicate"] != second_pred
                            for row in first_calls[0]["base_rows"]))

    def test_later_backlink_cannot_boost_an_earlier_predicate(self):
        turns = [{"speaker": "A", "text": "推荐云海大酒店（城北店）。"},
                 {"speaker": "B", "text": "🏨它提供早餐吗？可以停车吗？"}]
        first, last = [1, 3, 5], [1, 11, 13]
        entity = [0, 2, 12]
        self.assertEqual(core.surface(turns, last), "停车")
        for role in ("actor", "theme"):
            row = dict(predicate=last, role=role, span=entity, confidence=0.9)
            for entry in ("link", "mention"):
                def propose(rows, pred):
                    if entry == "link":
                        return core.build_slot_candidates(turns, rows, pred, role)
                    return mentions.augment(turns, rows, pred, role, [])

                with self.subTest(entry=entry, role=role):
                    clean = propose([], first)
                    self.assertTrue(clean)
                    self.assertEqual(propose([row], first), clean)
                    self.assertEqual(propose([dict(row, predicate=[1, 4, 6])], first), clean)
                    earlier = dict(row, predicate=first)
                    supported = propose([earlier], last)
                    hit = next(x["cand"] for x in supported if x["cand"]["span"] == entity)
                    if entry == "link":
                        self.assertIn("hist_base", hit["kinds"])
                    else:
                        self.assertEqual(hit["m88_prior_role_exact"], 1.0)
                    self.assertEqual(propose([dict(earlier, confidence=0)], last), propose([], last))

    def test_prior_head_match_expires_with_the_source_mention(self):
        turns = [{"speaker": "A", "text": "推荐云海大酒店。"}]
        turns += [{"speaker": "B", "text": "嗯。"} for _ in range(3)]
        turns += [{"speaker": "A", "text": "推荐山景大酒店。"},
                  {"speaker": "B", "text": "它提供早餐吗？"}]
        pred = [5, 1, 3]
        old = dict(predicate=[0, 0, 2], role="actor", span=[0, 2, 7], confidence=0.9)
        clean = mentions.augment(turns, [], pred, "actor", [])
        self.assertTrue(any(core.surface(turns, x["cand"]["span"]) == "山景大酒店" for x in clean))
        self.assertEqual(mentions.augment(turns, [old], pred, "actor", []), clean)

    def test_explicit_subword_of_compound_remains_available(self):
        turns = [{"speaker": "A", "text": "天晴了。"}]
        base = [{"predicate": [0, 0, 2], "role": "actor", "span": [0, 0, 1]}]
        items = core.build_slot_candidates(turns, base, [0, 0, 2], "actor")
        self.assertEqual(items[0]["cand"]["span"], [0, 0, 1])

    def test_mention_boundaries_keep_names_and_drop_leading_pictographs(self):
        for prefix, name in (("👩🏽‍💻", "云海酒店"), ("☀️ ", "云海酒店"),
                             ("🎉🌟", "云海酒店"), ("", "𠮷野酒店"), ("", "小🌟酒店")):
            text = prefix + name + "提供早餐。"
            turns = [{"speaker": "A", "text": text}, {"speaker": "B", "text": "它开门吗？"}]
            expected = [0, *u16(text, len(prefix), len(prefix) + len(name))]
            with self.subTest(text=text):
                items = mentions.augment(turns, [], [1, 1, 3], "actor", [])
                before_verb = [x["cand"]["span"] for x in items if x["cand"]["m88_before_verb"]]
                self.assertEqual(before_verb, [expected])
                self.assertEqual(core.surface(turns, expected), name)
        self.assertIn((0, 1), [(a, b) for a, b, _ in core.actor_prefix_variants("🐱睡了", 1)])

    def test_query_belongs_to_the_predicate_and_role(self):
        # Query coordinates must agree even when mention88 has to create
        # context for an empty link87 pool.
        cases = [
            ("🎈他刚走。她把它收好了。", "收好", "她", "它"),
            ("他找到了它，她刚去接他。", "接", "她", "他"),
            ("它被他拿走了。", "拿走", "他", "它"),
            ("我把他送回家了。", "送", "", "他"),
            ("它已经坏了。", "坏", "它", ""),
            ("听说她忘带了门禁卡。", "忘带", "她", ""),
            ("其实小雨看见其他人了。", "看见", "", ""),
            ("他的同事打开了它的盖子。", "打开", "", ""),
            ("我看到了小王。她来了吗？", "看到", "", ""),
            ("他问我她是否回来。", "回来", "她", ""),
        ]
        for text, verb, actor, theme in cases:
            turns = [{"speaker": "A", "text": text}]
            start = text.index(verb)
            pred = [0, *u16(text, start, start + len(verb))]
            for role, word in (("actor", actor), ("theme", theme)):
                with self.subTest(text=text, verb=verb, role=role):
                    ctx = core.build_slot_candidates(turns, [], pred, role)[0]["ctx"]
                    empty = mentions._empty_pool_context(turns, pred, role)
                    expected = None
                    if word:
                        pos = text.rindex(word)
                        expected = [0, *u16(text, pos, pos + len(word))]
                    for source in (ctx, empty):
                        self.assertEqual(source["query_span"], expected)
                        self.assertEqual(source["base_surf"], word)
                        self.assertFalse(source["has_base_slot"])

    def test_mention_features_ignore_pronouns_in_other_clauses(self):
        turns = [{"speaker": "A", "text": "推荐云海大酒店（城北店）。"},
                 {"speaker": "B", "text": "他已经走了。酒店提供早餐吗？她也想吃它。"}]
        start = turns[1]["text"].index("提供")
        added = mentions.augment(turns, [], [1, start, start + 2], "actor", [])
        self.assertTrue(added)
        for it in added:
            self.assertEqual(it["cand"]["m88_current_actor_pronoun"], 0.0)
            self.assertEqual(it["cand"]["m88_current_theme_pronoun"], 0.0)

    def test_mention_prior_evidence_keeps_roles_separate(self):
        turns = [{"speaker": "A", "text": "小王买了相机。"},
                 {"speaker": "B", "text": "他找到了它。"}]
        first = base_for(turns, turns[0]["text"], "买", "小王", "相机")
        actor_exact, _ = mentions._prior_role_evidence(turns, first, 1, "actor")
        theme_exact, _ = mentions._prior_role_evidence(turns, first, 1, "theme")
        self.assertEqual(actor_exact, {tuple(first[0]["span"])})
        self.assertEqual(theme_exact, {tuple(first[1]["span"])})


class PronounScopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = J88.JointModel.load(ROOT / "artifacts/baselines_s90/fit88.json")

    def test_local_participants_and_reflexives_beat_other_speakers(self):
        for text, verb, actor, theme in (
                ("🎈他以为我收好了文件。", "收好", "我", "文件"),
                ("她说你会保管钥匙。", "保管", "你", "钥匙"),
                ("她说他觉得我们拿走了包裹。", "拿走", "我们", "包裹"),
                ("他提醒您照顾自己。", "照顾", "您", "自己"),
                ("小李告诉我你要相信你自己。", "相信", "你", "你自己"),
                ("🎈她说：“我会照顾我自己。”", "照顾", "我", "我自己"),
                ("小王没有责怪他自己。", "责怪", "小王", "他自己"),
                ("我说：“你要照顾自己。”", "照顾", "你", "自己"),
                ("小王来了。你要相信自己。", "相信", "你", "自己"),
                ("您先看看我。", "看看", "您", "我")):
            turns = [dict(speaker="A", text="小林买了相机。"), dict(speaker="B", text=text)]
            history = base_for(turns, "", "买", "小林", "相机")
            query = base_for(turns, "", verb, actor, theme, turn=1)
            for i, word in enumerate((actor, theme)):
                if word not in core.FIRST | core.SECOND and not word.endswith("自己"):
                    continue
                for kind in ("supplied", "omitted", "other_turn"):
                    rows = history + [query[1 - i]]
                    if kind == "supplied":
                        rows.append(query[i])
                    elif kind == "other_turn":
                        rows.append(dict(query[i], span=history[i]["span"]))
                    with self.subTest(text=text, role=query[i]["role"], kind=kind):
                        result = joint88.decode(turns, rows, enable_recovery=False, model=self.model)
                        actual = {t["role"]: t["span"] for t in result["triples"] if t["predicate"][0] == 1}
                        self.assertEqual(actual.get(query[i]["role"]), query[i]["span"], actual)

    def test_local_subject_can_replace_outer_pronoun_in_same_turn(self):
        for text, outer, inner in (("🎈她说你已经拿到了文件。", "她", "你"),
                                   ("他说我拿到了文件。", "他", "我"),
                                   ("你问他是否知道我拿到了文件。", "你", "我"),
                                   ("我说：“他告诉我你拿到了文件。”", "我", "你")):
            with self.subTest(text=text):
                turns = [dict(speaker="B", text=text)]
                wrong = base_for(turns, "", "拿到", outer, "文件")
                expected = base_for(turns, "", "拿到", inner, "文件")
                out, _ = J88.process_dialogue(turns, wrong, model=self.model, enable_recovery=False)
                self.assertEqual([x["span"] for x in out], [x["span"] for x in expected])

    def test_nested_quote_subject_does_not_bind_to_outer_reporter(self):
        cases = (
            ("小王说：“小李买了相机。”", "小李"),
            ("小王说：“小李说：‘我买了相机。’”", "我"),
            ("小王说：「小李告诉小周：“我买了相机。”」", "我"),
        )
        for text, expected_actor in cases:
            with self.subTest(text=text):
                turns = [dict(speaker="A", text=text)]
                rows = base_for(turns, "", "买", "小王", "相机")
                pred = rows[0]["predicate"]
                pool = core.build_slot_candidates(turns, rows, pred, "actor")
                surfaces = {core.surface(turns, item["cand"]["span"]) for item in pool}
                self.assertIn(expected_actor, surfaces)
                self.assertNotIn("小王", surfaces)
                out = joint88.decode(turns, rows, enable_recovery=False, model=self.model)
                selected = {row["role"]: core.surface(turns, row["span"])
                            for row in out["triples"] if row["predicate"] == pred}
                self.assertEqual(selected, {"actor": expected_actor, "theme": "相机"})

    def test_local_bindings_preserve_source_and_acceptance(self):
        for text, verb, actor, theme in (
                ("🎈她说：“我会自己照顾我自己。”", "照顾", "我", "我自己"),
                ("他让我把自己藏好。", "藏好", "我", "自己"),
                ("你把你自己照顾好。", "照顾好", "你", "你自己"),
                ("你被我看见了。", "看见", "我", "你")):
            with self.subTest(text=text):
                turns = [dict(speaker="A", text="小林买了相机。"), dict(speaker="B", text=text)]
                history = base_for(turns, "", "买", "小林", "相机")
                last = base_for(turns, "", verb, actor, theme, turn=1,
                                need=int("把" not in text and "被" not in text))
                # The same pronoun can occur twice, once inside a reflexive.
                rows = history + [dict(r, span=h["span"]) for h, r in zip(history, last)]
                before = copy.deepcopy(rows)
                result = joint88.decode(turns, rows[::-1], enable_recovery=False, model=self.model)
                event = next(e for e in result["events"] if e["predicate"] == last[0]["predicate"])
                self.assertEqual([x["span"] for x in event["arguments"]], [r["span"] for r in last])
                self.assertFalse(any("mention_span" in x for x in event["arguments"]))
                self.assertNotIn("antecedent_predicate", event)
                self.assertEqual(result["diagnostics"]["linked_history"], 0)
                if "说" in text:
                    self.assertTrue(event["quoted"])
                self.assertEqual(rows, before)
                strict = copy.deepcopy(self.model)
                strict.accept_bias = -40
                out, _ = J88.process_dialogue(turns, rows, model=strict, enable_recovery=False)
                self.assertEqual(out, [])

    def test_possessors_intensifiers_and_fragments_are_not_local_participants(self):
        for text, verb, role in (
                ("小吴自己拿到了文件。", "拿到", "actor"),
                ("我同事照顾自己。", "照顾", "actor"),
                ("她照顾你妈妈。", "照顾", "theme"),
                ("小林找到了自己的书。", "找到", "theme"),
                ("她拿走了我推荐的那本书。", "拿走", "theme"),
                ("她跟我拿到了文件。", "拿到", "actor"),
                ("她看到了你和小林。", "看到", "theme"),
                ("小王认为我会照顾自己。", "认为", "theme"),
                ("小吴（你说的）照顾小林。", "照顾", "actor")):
            with self.subTest(text=text):
                a = text.index(verb)
                pred = [0, *u16(text, a, a + len(verb))]
                pool = link_mentions([dict(speaker="A", text=text)], pred, role)
                self.assertFalse(any({"local_participant", "local_reflexive"} & set(c["evidence"])
                                     for c in pool))

    def test_embedded_subject_resets_the_outer_pronoun_query(self):
        for text, verb, actor, theme in (
                ("🎈他以为我收好了它。", "收好", "", "它"),
                ("她说小吴把它带走了。", "带走", "", "它"),
                ("她让他把它交回去。", "交回", "他", "它"),
                ("她让他把它交回去。", "让", "她", "他"),
                ("她说你觉得我会照顾自己。", "照顾", "", ""),
                ("他发现自己的同事收好了它。", "收好", "", "它"),
                ("她说他拿走了它。", "说", "她", ""),
                ("小陈以为她看到了它。", "以为", "", ""),
                ("她对他说你会保管它。", "保管", "", "它"),
                ("她对他说你会保管它。", "说", "她", ""),
                ("他给她带来了它。", "带来", "他", "它"),
                ("她（他说是昨天）收好了它。", "收好", "她", "它"),
                ("他提醒她照顾她自己。", "照顾", "她", ""),
                ("我问他。", "问", "", "他")):
            with self.subTest(text=text, verb=verb):
                start = text.index(verb)
                queries = core.role_pronouns(text, start, start + len(verb))
                self.assertEqual({r: occ["surf"] for r, occ in queries.items()},
                                 {r: w for r, w in (("actor", actor), ("theme", theme)) if w})
                turns = [dict(speaker="B", text=text)]
                pred = [0, *u16(text, start, start + len(verb))]
                for role in ("actor", "theme"):
                    ctx = core.build_slot_candidates(turns, [], pred, role)[0]["ctx"]
                    self.assertEqual(ctx, mentions._empty_pool_context(turns, pred, role))
                    if role in queries:
                        self.assertEqual(core.surface(turns, ctx["query_span"]), queries[role]["surf"])

    def test_personal_query_uses_the_nearest_compatible_subject(self):
        for middle, who, speaker, target in (
                ("我刚拿了雨伞。", "我", "A", 0),
                ("你拿了雨伞。", "你", "A", 0),
                ("我自己拿了雨伞。", "我自己", "A", 0),
                ("你自己拿了雨伞。", "你自己", "C", 0),
                ("台词是：“小陈拿了雨伞。”", "小陈", "A", 0),
                ("照着念：「小陈拿了雨伞。」", "小陈", "C", 0),
                ("小陈拿了雨伞。", "小陈", "小陈", 0),
                ("小陈拿了雨伞。", "小陈", "A", 1),
                ("小陈拿了雨伞。", "小陈", "B", 1)):
            turns = [dict(speaker="A", text="🎈小林买了相机。"), dict(speaker="B", text=middle),
                     dict(speaker=speaker, text="她会照顾自己。")]
            prior = (base_for(turns, "", "买", "小林", "相机")
                     + base_for(turns, "", "拿", who, "雨伞", turn=1))
            query = base_for(turns, "", "照顾", "她", "自己", turn=2)
            for supplied in (query, query[1:]):
                with self.subTest(middle=middle, speaker=speaker, slots=len(supplied)):
                    result = joint88.decode(turns, list(reversed(prior + supplied)),
                                            model=self.model, enable_recovery=False)
                    event = next(e for e in result["events"] if e["predicate"] == query[0]["predicate"])
                    roles = {a["role"]: a for a in event["arguments"]}
                    self.assertEqual(roles["actor"]["span"], prior[target * 2]["span"])
                    self.assertEqual(roles["actor"]["mention_span"], query[0]["span"])
                    self.assertEqual(roles["theme"]["span"], query[1]["span"])

    def test_local_sentence_subject_beats_remote_person_for_reflexive_event(self):
        for quoted in (False, True):
            text = "🎈小夏买了相机。她学会了照顾自己。"
            turns = [dict(speaker="A", text="小林拿了雨伞。"),
                     dict(speaker="B", text="她说：“" + text + "”" if quoted else text)]
            prior = (base_for(turns, "", "拿", "小林", "雨伞")
                     + base_for(turns, "", "买", "小夏", "相机", turn=1))
            query = base_for(turns, "", "照顾", "她", "自己", turn=1)
            start = turns[1]["text"].rindex("她")
            query[0]["span"] = [1, *u16(turns[1]["text"], start, start + 1)]
            with self.subTest(quoted=quoted):
                result = joint88.decode(turns, prior + query, model=self.model, enable_recovery=False)
                actual = {t["role"]: t["span"] for t in result["triples"]
                          if t["predicate"] == query[0]["predicate"]}
                self.assertEqual(actual, {"actor": prior[2]["span"], "theme": query[1]["span"]})

    def test_incompatible_subject_cannot_reopen_a_joint_event(self):
        for actor, speaker in (("小陈", "小陈"), ("我自己", "A"), ("你自己", "B"),
                               ("我", "B"), ("你", "A"), ("我们", "A")):
            turns = [dict(speaker="B", text=actor + "买了手表。"),
                     dict(speaker=speaker, text="她收好了它。")]
            history = base_for(turns, "", "买", actor, "手表")
            query = base_for(turns, "", "收好", "她", "它", turn=1)
            with self.subTest(actor=actor, speaker=speaker):
                result = joint88.decode(turns, history + query, model=self.model, enable_recovery=False)
                actual = {t["role"]: t["span"] for t in result["triples"] if t["predicate"][0] == 1}
                self.assertEqual(actual, {"actor": query[0]["span"], "theme": history[1]["span"]})
                self.assertEqual(result["diagnostics"]["antecedent_events"], [])

    def test_quoted_query_cannot_reuse_a_different_quote_or_the_narrator(self):
        for middle in ("小林买了相机。", "小陈说：“小林买了相机。”"):
            turns = [dict(speaker="A", text=middle),
                     dict(speaker="B", text="小周说：“她会照顾自己。”")]
            history = base_for(turns, "", "买", "小林", "相机")
            query = base_for(turns, "", "照顾", "她", "自己", turn=1)
            with self.subTest(middle=middle):
                out, audit = J88.process_dialogue(turns, history + query, model=self.model,
                                                  enable_recovery=False)
                self.assertEqual([t["span"] for t in out if t["predicate"][0] == 1],
                                 [r["span"] for r in query])
                self.assertFalse(audit["antecedent_events"])

    def test_single_pronoun_with_reflexive_follows_outer_subject(self):
        for same_turn in (False, True):
            first = "小林收到了小吴寄来的那台相机。"
            followup = "她照顾自己。"
            lines = (first + followup,) if same_turn else (first, followup)
            turns = [dict(speaker="AB"[i], text=line) for i, line in enumerate(lines)]
            outer = base_for(turns, "", "收到", "小林", "小吴寄来的那台相机")
            inner = base_for(turns, "", "寄来", "小吴", "相机")
            query = base_for(turns, "", "照顾", "她", "自己", turn=len(lines) - 1)
            with self.subTest(same_turn=same_turn):
                out, _ = J88.process_dialogue(turns, outer + inner + query, model=self.model,
                                              enable_recovery=False)
                actual = [x["span"] for x in out if x["predicate"] == query[0]["predicate"]]
                self.assertEqual(actual, [outer[0]["span"], query[1]["span"]])

    def test_unannotated_subject_uses_the_same_speaker_and_quote_checks(self):
        for first, second, speaker, target in (
                ("🎈小吴已经到车站。", "她照顾自己。", "B", "小吴"),
                ("🎈小吴已经到车站。", "她照顾自己。", "小吴", "她"),
                ("🎈小吴已经到车站。", "小陈说：“她照顾自己。”", "B", "她"),
                ("照着念：“小吴已经到车站。”", "她照顾自己。", "B", "她"),
                ("", "🎈小吴已经到车站。她照顾自己。", "B", "小吴"),
                ("", "小陈说：“🎈小吴已经到车站。她照顾自己。”", "B", "小吴")):
            with self.subTest(first=first, second=second, speaker=speaker):
                turns = ([dict(speaker="A", text=first)] if first else []) + [dict(speaker=speaker, text=second)]
                query = base_for(turns, "", "照顾", "她", "自己", turn=len(turns) - 1)
                result = joint88.decode(turns, query, model=self.model, enable_recovery=False)
                roles = {t["role"]: core.surface(turns, t["span"]) for t in result["triples"]}
                self.assertEqual(roles, {"actor": target, "theme": "自己"})

    def test_long_history_partial_input_preserves_nearer_unannotated_subject(self):
        turns = [dict(speaker="AB"[i % 2], text="嗯。") for i in range(32)]
        turns[0]["text"] = "小夏买了手表。"
        turns[29]["text"] = "🎈小吴已经到车站。"
        turns[30]["text"] = "我买了相机。"
        turns[31]["text"] = "她照顾自己。"
        rows = (base_for(turns, "", "买", "小夏", "手表")
                + base_for(turns, "", "买", "我", "相机", turn=30)
                + base_for(turns, "", "照顾", "她", "自己", turn=31))
        expected = [[29, 2, 4], rows[-1]["span"]]
        for future in (False, True):
            with self.subTest(future=future):
                if future:
                    turns.append(dict(speaker="A", text="小江拿了雨伞。"))
                    rows.extend(base_for(turns, "", "拿", "小江", "雨伞", turn=32))
                result = joint88.decode(turns, rows[::-1], model=self.model, enable_recovery=False)
                self.assertEqual([x["span"] for x in result["triples"] if x["predicate"][0] == 31], expected)
                self.assertTrue(all(27 <= x["span"][0] <= 31 for x in result["argument_candidates"]
                                    if x["predicate"][0] == 31))

    def test_adjacent_subject_precedes_a_different_speakers_older_frame(self):
        turns = [dict(speaker="A", text="小林买了手表。"),
                 dict(speaker="B", text="🎈小吴已经到车站。她照顾自己。")]
        prior = base_for(turns, "", "买", "小林", "手表")
        query = base_for(turns, "", "照顾", "她", "自己", turn=1)
        for supplied in (query, query[1:]):
            with self.subTest(slots=len(supplied)):
                result = joint88.decode(turns, prior + supplied, model=self.model, enable_recovery=False)
                roles = [t["span"] for t in result["triples"] if t["predicate"][0] == 1]
                self.assertEqual(roles, [[1, 2, 4], query[1]["span"]])
                self.assertEqual(result["diagnostics"]["linked_history"], 0)

        turns[1]["text"] = "🎈小吴已经到车站。她收好了它。"
        query = base_for(turns, "", "收好", "她", "它", turn=1)
        result = joint88.decode(turns, prior + query, model=self.model, enable_recovery=False)
        roles = [t["span"] for t in result["triples"] if t["predicate"][0] == 1]
        self.assertEqual(roles, [[1, 2, 4], prior[1]["span"]])
        self.assertFalse(result["diagnostics"]["antecedent_events"])


class AntecedentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.deps = J88.load_dependencies(ROOT)
        cls.model = J88.JointModel.load(ROOT / "artifacts/baselines_s90/fit88.json")

    def test_previous_clause_roles_survive_pronoun_filter(self):
        for sep in ("。", "，"):
            text = "🎈小陈买了相机" + sep + "她收好了它。"
            turns = [{"speaker": "A", "text": text}]
            first = base_for(turns, text, "买", "小陈", "相机")
            last = base_for(turns, text, "收好", "她", "它")
            before = copy.deepcopy(first + last)
            out, audit = J88.process_dialogue(turns, first + last, self.deps, self.model,
                                             enable_recovery=False)
            self.assertEqual({t["role"]: t["span"] for t in out
                              if t["predicate"] == last[0]["predicate"]},
                             {"actor": [0, 2, 4], "theme": [0, 6, 8]})
            self.assertEqual(audit["linked_history"], 0)  # still the same turn
            self.assertEqual(first + last, before)

    def test_later_clause_and_quoted_pronoun_are_not_local_antecedents(self):
        text = "“我借了漫画。”她读着它。小夏买了小说。"
        turns = [{"speaker": "A", "text": text}]
        rows = (base_for(turns, text, "借", "我", "漫画")
                + base_for(turns, text, "读", "她", "它")
                + base_for(turns, text, "买", "小夏", "小说"))
        for role in ("actor", "theme"):
            out, _, audit = J88.score_slot(turns, rows, rows[2]["predicate"], role,
                                           self.deps, self.model)
            self.assertEqual(audit["best_candidate"], rows[2 if role == "actor" else 3]["span"])
            if out:
                self.assertIn(core.surface(turns, out["span"]), {"她", "它"})

    def test_two_anaphors_follow_one_recent_event_even_with_missing_slot(self):
        turns = [{"speaker": "A", "text": "小江拿了手套。"},
                 {"speaker": "B", "text": "小米买了皮球。"},
                 {"speaker": "A", "text": "她收好了它。"}]
        prev = (base_for(turns, "", "拿", "小江", "手套")
                + base_for(turns, "", "买", "小米", "皮球", turn=1))
        query = base_for(turns, "", "收好", "她", "它", turn=2)
        for rows in (prev + query, list(reversed(prev + query)), prev + query[1:]):
            output, audit = J88.process_dialogue(turns, rows, self.deps, self.model, False)
            actual = {t["role"]: t["span"] for t in output if t["predicate"][0] == 2}
            self.assertEqual(actual, {"actor": [1, 0, 2], "theme": [1, 4, 6]})
            self.assertEqual(audit["antecedent_events"][tuple(query[0]["predicate"])],
                             prev[2]["predicate"])

    def test_nearer_clause_supplies_both_roles_over_an_older_turn(self):
        turns = [{"speaker": "A", "text": "小刚放下了杯子。"},
                 {"speaker": "B", "text": "小楠拿起毛巾。她挂起了它。"}]
        rows = (base_for(turns, "", "放下", "小刚", "杯子")
                + base_for(turns, "", "拿起", "小楠", "毛巾", turn=1)
                + base_for(turns, "", "挂起", "她", "它", turn=1))
        out, _ = J88.process_dialogue(turns, rows, self.deps, self.model, False)
        self.assertEqual({t["role"]: t["span"] for t in out if t["predicate"] == rows[-1]["predicate"]},
                         {"actor": [1, 0, 2], "theme": [1, 4, 6]})

    def test_followup_uses_the_accepted_marked_pair_even_with_reversed_input(self):
        for first in ("小王把相机收好了。", "相机被小王收好了。"):
            for lines in ((first, "他拿出了它。"), (first + "他拿出了它。",)):
                turns = [{"speaker": "AB"[i], "text": line} for i, line in enumerate(lines)]
                pair = base_for(turns, "", "收好", "小王", "相机", need=0)
                swapped = [dict(row, role=pair[1 - i]["role"]) for i, row in enumerate(pair)]
                query = base_for(turns, "", "拿出", "他", "它", turn=len(turns) - 1)
                for source in (pair, swapped, pair[:1], pair[1:]):
                    with self.subTest(lines=lines, source=source):
                        rows = list(reversed(source + query))
                        before = copy.deepcopy(rows)
                        out, audit = J88.process_dialogue(turns, rows, self.deps, self.model, False)
                        self.assertEqual([x["span"] for x in out], [x["span"] for x in pair] * 2)
                        self.assertEqual(audit["antecedent_events"][tuple(query[0]["predicate"])],
                                         pair[0]["predicate"])
                        self.assertEqual(rows, before)

    def test_two_pronouns_do_not_confirm_a_negative_or_reported_pair(self):
        for first in ("小王没买相机。", "听说小王买了相机。", "她说：“小王买了相机。”"):
            turns = [{"speaker": "A", "text": first}, {"speaker": "B", "text": "他拿出了它。"}]
            prev = base_for(turns, "", "买", "小王", "相机")
            query = base_for(turns, "", "拿出", "他", "它", turn=1)
            out, audit = J88.process_dialogue(turns, prev + query, self.deps, self.model, False)
            self.assertNotIn(tuple(query[0]["predicate"]), audit["antecedent_events"], first)
            self.assertTrue(any(row["predicate"] == query[0]["predicate"] for row in out))

    def test_repeated_role_selects_its_event_partner_and_keeps_local_offsets(self):
        first, second = "小夏买了相机。", "小钟捡到手表。"
        for actor, theme, source in (("小夏", "它", 0), ("小钟", "它", 1),
                                     ("她", "相机", 0), ("他", "手表", 1)):
            query = actor + "收好了" + theme + "。"
            for lines in ((first, second, query), (first, second + query), (first + second, query)):
                with self.subTest(lines=lines):
                    turns = [{"speaker": "AB"[i % 2], "text": s} for i, s in enumerate(lines)]
                    history = (base_for(turns, "", "买", "小夏", "相机")
                               + base_for(turns, "", "捡到", "小钟", "手表",
                                          turn=int(lines[0] == first)))
                    last = len(turns) - 1
                    pos = lines[last].rindex(query)
                    verb = pos + len(actor)
                    pred = [last, verb, verb + 2]
                    local = [[last, pos, verb], [last, verb + 3, verb + 3 + len(theme)]]
                    link = int(theme == "它")
                    rows = history + [{"predicate": pred, "role": r, "span": s, "confidence": 0.85}
                                      for r, s in zip(("actor", "theme"), local)]
                    out, audit = J88.process_dialogue(turns, rows[::-1], self.deps, self.model, False)
                    expected = local.copy()
                    expected[link] = history[2 * source + link]["span"]
                    self.assertEqual([t["span"] for t in out if t["predicate"] == pred], expected)
                    self.assertEqual(audit["antecedent_events"][tuple(pred)],
                                     history[2 * source]["predicate"])

    def test_repeated_role_needs_a_unique_affirmed_local_pair(self):
        for first in ("小钟买了相机。", "小钟没买相机。", "听说小钟买了相机。"):
            turns = [{"speaker": "A", "text": first}, {"speaker": "B", "text": "小钟收好了它。"}]
            prev = base_for(turns, "", "买", "小钟", "相机")
            if first == "小钟买了相机。":
                turns.insert(1, {"speaker": "A", "text": "小钟拿了手表。"})
                prev += base_for(turns, "", "拿", "小钟", "手表", turn=1)
            query = base_for(turns, "", "收好", "小钟", "它", turn=len(turns) - 1)
            out, audit = J88.process_dialogue(turns, prev + query, self.deps, self.model, False)
            self.assertNotIn(tuple(query[0]["predicate"]), audit["antecedent_events"])
            self.assertTrue(any(t["predicate"] == query[0]["predicate"] for t in out))

    def test_thing_subject_can_continue_a_recent_object(self):
        cases = (("🎈小吴打开了水龙头。", "打开", "小吴", "水龙头", "它弄湿了地板。", "弄湿", "它", "地板"),
                 ("爷爷换了新手机。", "换", "爷爷", "新手机", "它显示了时间。", "显示", "它", "时间"),
                 ("我捡到一只小猫。", "捡到", "我", "一只小猫", "它抓坏了沙发。", "抓坏", "它", "沙发"),
                 ("我买了两台电脑。", "买", "我", "两台电脑", "它们都支持蓝牙。", "支持", "它们", "蓝牙"))
        for history, first, person, obj, current, verb, pronoun, target in cases:
            for lines in ((history, current), (history + current,)):
                turns = [{"speaker": "AB"[i], "text": s} for i, s in enumerate(lines)]
                prev = base_for(turns, "", first, person, obj)
                query = base_for(turns, "", verb, pronoun, target, turn=len(lines) - 1)
                for partial in (query, query[1:]):
                    with self.subTest(lines=lines, upstream=len(partial)):
                        rows = prev + partial
                        pred = query[0]["predicate"]
                        out, info, _ = J88.score_slot(turns, rows, pred, "actor", self.deps, self.model)
                        self.assertIsNotNone(out)
                        self.assertEqual(out["span"], prev[1]["span"])
                        self.assertEqual(info["linked_history"], len(lines) == 2)
                        self.assertEqual(core.surface(turns, out["span"]), obj)

    def test_object_continuation_does_not_cross_ambiguous_or_quoted_events(self):
        for source, name, item in (("我买了手表和相机。", "我", "手表"),
                                   ("“我买了手表。”", "我", "手表"),
                                   ("我没买手表。", "我", "手表")):
            text = source + "它坏了。"
            turns = [{"speaker": "A", "text": text}]
            prev = base_for(turns, "", "买", name, item)
            if "相机" in source:
                start = text.index("相机")
                prev.append(dict(prev[1], span=[0, start, start + 2]))
            start = text.index("坏")
            pool = core.build_slot_candidates(turns, prev, [0, start, start + 1], "actor")
            self.assertFalse(any("prior_clause" in x["cand"]["kinds"] for x in pool))

    def test_thing_query_does_not_promote_a_person_or_quoted_object(self):
        for text, verb, obj in (("我遇到老师了。", "遇到", "老师"),
                                ("我买了相机，又换了话题。", "买", "相机"),
                                ("我买了相机和手表。", "买", "手表"),
                                ("他说：“我买了相机。”", "买", "相机"),
                                ("我没有买相机。", "买", "相机")):
            turns = [{"speaker": "A", "text": text}, {"speaker": "B", "text": "它坏了。"}]
            prev = base_for(turns, "", verb, "我", obj)
            pool = core.build_slot_candidates(turns, prev, [1, 1, 2], "actor")
            self.assertFalse(any("continued_object" in x["cand"]["kinds"] for x in pool), text)

    def test_continued_subject_keeps_a_separate_complete_object(self):
        first = "小米买了音箱。"
        for lines in ((first, "它能播放音乐。"), (first + "它能播放音乐。",)):
            turns = [{"speaker": "AB"[i], "text": s} for i, s in enumerate(lines)]
            history = base_for(turns, "", "买", "小米", "音箱")
            query = base_for(turns, "", "播放", "它", "音乐", turn=len(lines) - 1)
            for slots in (query, query[:1], query[1:]):
                with self.subTest(lines=lines, slots=[r["role"] for r in slots]):
                    out, _ = J88.process_dialogue(turns, history + slots, self.deps, self.model, False)
                    self.assertEqual({t["role"]: t["span"] for t in out
                                      if t["predicate"] == query[0]["predicate"]},
                                     {"actor": history[1]["span"], "theme": query[1]["span"]})
            strict = copy.deepcopy(self.model)
            strict.accept_bias = -40
            out, _ = J88.process_dialogue(turns, history + query, self.deps, strict, False)
            self.assertEqual(out, [])

    def test_continued_subject_cannot_supply_its_own_missing_object(self):
        turns = [{"speaker": "A", "text": "小王买了手表。"},
                 {"speaker": "B", "text": "它每天都报时。"}]
        history = base_for(turns, "", "买", "小王", "手表")
        query = {"predicate": [1, 4, 6], "role": "actor", "span": [1, 0, 1], "confidence": 0.8}
        out, _ = J88.process_dialogue(turns, history + [query], self.deps, self.model, False)
        self.assertEqual({t["role"]: t["span"] for t in out if t["predicate"][0] == 1},
                         {"actor": history[1]["span"]})

    def test_continuation_is_stable_without_an_aspect_particle(self):
        for aspect in ("", "了"):
            turns = [{"speaker": "A", "text": "小何拿起" + aspect + "相机。它拍下了晚霞。"}]
            prev = base_for(turns, "", "拿起", "小何", "相机")
            query = base_for(turns, "", "拍下", "它", "晚霞")
            out, _ = J88.process_dialogue(turns, prev + query, self.deps, self.model, False)
            self.assertEqual([t["span"] for t in out if t["predicate"] == query[0]["predicate"]],
                             [prev[1]["span"], query[1]["span"]])

    def test_disposal_frame_preserves_or_recovers_the_complete_object(self):
        for text, verb, actor, theme in (("小王把相机收好了。", "收好", "小王", "相机"),
                                         ("我把快递拿走了。", "拿走", "我", "快递"),
                                         ("班长把会议资料发给老师。", "发给", "班长", "会议资料"),
                                         ("小周将申请表提交了。", "提交", "小周", "申请表"),
                                         ("编辑将旧资料仔细校对了。", "校对", "编辑", "旧资料"),
                                         ("🎉昨天小陈已经把行李箱搬走了。", "搬走", "小陈", "行李箱")):
            turns = [{"speaker": "A", "text": text}]
            expected = base_for(turns, "", verb, actor, theme, need=0)
            swapped = [dict(row, role=expected[1 - i]["role"]) for i, row in enumerate(expected)]
            for rows, changed in ((expected, 0), (expected[:1], 1), (expected[1:], 1), (swapped[::-1], 2)):
                with self.subTest(text=text, roles=[r["role"] for r in rows]):
                    out, audit = J88.process_dialogue(turns, rows, self.deps, self.model, False)
                    self.assertEqual([t["span"] for t in out], [t["span"] for t in expected])
                    self.assertEqual(audit["linked_history"], 0)
                    self.assertEqual(audit["changed_span"], changed)
        strict = copy.deepcopy(self.model)
        strict.accept_bias = -40
        out, _ = J88.process_dialogue(turns, expected, self.deps, strict, False)
        self.assertEqual(out, [])

    def test_overt_partner_of_a_marked_pronoun_reopens_the_matching_event(self):
        for text, verb, actor, theme in (("她把相机收好了。", "收好", "她", "相机"),
                                         ("相机被她收好了。", "收好", "她", "相机"),
                                         ("小王把它收好了。", "收好", "小王", "它"),
                                         ("它由小王保管。", "保管", "小王", "它"),
                                         ("小夏将它拿走了。", "拿走", "小夏", "它"),
                                         ("雨伞被她拿走了。", "拿走", "她", "雨伞")):
            turns = [{"speaker": "A", "text": "小王买了相机。"},
                     {"speaker": "B", "text": "小夏拿了雨伞。"},
                     {"speaker": "A", "text": text}]
            history = (base_for(turns, "", "买", "小王", "相机")
                       + base_for(turns, "", "拿", "小夏", "雨伞", turn=1))
            query = base_for(turns, "", verb, actor, theme, turn=2, need=0)
            link = int(theme == "它")
            source = int("小夏" in text or "雨伞" in text)
            expected = [x["span"] for x in query]
            expected[link] = history[2 * source + link]["span"]
            for roles in ([query[link]], query):
                with self.subTest(text=text, count=len(roles)):
                    rows = (history + roles)[::-1]
                    out, audit = J88.process_dialogue(turns, rows, self.deps, self.model, False)
                    self.assertEqual([x["span"] for x in out if x["predicate"][0] == 2], expected)
                    self.assertEqual(audit["antecedent_events"][tuple(query[0]["predicate"])],
                                     history[2 * source]["predicate"])

    def test_missing_object_next_to_pronoun_does_not_reuse_an_unrelated_theme(self):
        turns = [{"speaker": "A", "text": "小王买了相机。"},
                 {"speaker": "B", "text": "她把发票交给了会计。"}]
        prev = base_for(turns, "", "买", "小王", "相机")
        query = base_for(turns, "", "交给", "她", "发票", turn=1, need=0)
        rows = prev + query[:1]
        pred = query[0]["predicate"]
        theme, _, _ = J88.score_slot(turns, rows, pred, "theme", self.deps, self.model)
        self.assertEqual(theme["span"], query[1]["span"])
        out, audit = J88.process_dialogue(turns, rows, self.deps, self.model, False)
        self.assertEqual([x["span"] for x in out if x["predicate"] == pred],
                         [prev[0]["span"], query[1]["span"]])
        self.assertNotIn(tuple(pred), audit["antecedent_events"])

    def test_inferred_partner_cannot_promote_a_denied_or_competing_event(self):
        for first in ("小王没买相机。", "听说小王买了相机。", "小王买了相机。"):
            turns = [{"speaker": "A", "text": first}, {"speaker": "B", "text": "小王把它收好了。"}]
            prev = base_for(turns, "", "买", "小王", "相机")
            if first == "小王买了相机。":
                turns.insert(1, {"speaker": "A", "text": "小王拿了雨伞。"})
                prev += base_for(turns, "", "拿", "小王", "雨伞", turn=1)
            query = base_for(turns, "", "收好", "小王", "它", turn=len(turns) - 1, need=0)
            pred = query[0]["predicate"]
            out, audit = J88.process_dialogue(turns, prev + query[1:], self.deps, self.model, False)
            self.assertNotIn(tuple(pred), audit["antecedent_events"])
            self.assertEqual([x["span"] for x in out if x["predicate"] == pred and x["role"] == "actor"],
                             [query[0]["span"]])
            for rows in ([], [dict(query[1], confidence=0)], [dict(query[1], role="actor")]):
                pool = core.build_slot_candidates(turns, prev + rows, pred, "actor")
                self.assertFalse(any("marked_partner" in x["cand"]["kinds"] for x in pool))

    def test_disposal_order_needs_independent_matching_boundaries(self):
        turns = [{"speaker": "A", "text": "小周把申请表交给同事。"}]
        pair = base_for(turns, "", "交给", "小周", "申请表", need=0)
        pred = pair[0]["predicate"]
        for rows in ([dict(pair[0], role="theme")], pair + [dict(pair[1], span=[0, 3, 5])]):
            for role in ("actor", "theme"):
                pool = core.build_slot_candidates(turns, rows, pred, role)
                self.assertFalse(any({"disposal_agreement", "disposal_reversal"} & x["cand"]["kinds"]
                                     for x in pool))
        pool = core.build_slot_candidates(turns, pair, pred, "theme")
        obj = next(x for x in pool if x["cand"]["span"] == pair[1]["span"])
        self.assertIn("disposal_agreement", obj["cand"]["kinds"])
        self.assertNotIn("violates_role_order", core.featurize_link(obj))
        scored = [dict(obj, logit=1.0, prob=J88.sigmoid(1.0))]
        self.assertNotIn("best_order_violation", core.featurize_accept(obj["ctx"], scored, 0))

    def test_passive_pair_repairs_reversed_or_missing_roles(self):
        for text, verb, agent, patient in (("包裹被小杨签收了。", "签收", "小杨", "包裹"),
                                           ("文件由小周保管。", "保管", "小周", "文件"),
                                           ("快递已经被小江拿走了。", "拿走", "小江", "快递"),
                                           ("旧资料被编辑仔细校对了。", "校对", "编辑", "旧资料")):
            turns = [{"speaker": "A", "text": text}]
            expected = base_for(turns, "", verb, agent, patient, need=0)
            swapped = [dict(row, role=expected[1 - i]["role"]) for i, row in enumerate(expected)]
            for rows in (expected[1:], swapped, swapped[::-1]):
                with self.subTest(text=text, roles=[r["role"] for r in rows]):
                    before = copy.deepcopy(rows)
                    out, audit = J88.process_dialogue(turns, rows, self.deps, self.model, False)
                    self.assertEqual({t["role"]: t["span"] for t in out},
                                     {t["role"]: t["span"] for t in expected})
                    self.assertEqual(audit["changed_span"], len(rows))
                    self.assertEqual(rows, before)
            strict = copy.deepcopy(self.model)
            strict.accept_bias = -40
            out, _ = J88.process_dialogue(turns, swapped, self.deps, strict, False)
            self.assertEqual(out, [])

    def test_passive_marker_does_not_become_part_of_a_fronted_topic(self):
        turns = [{"speaker": "A", "text": "那张照片被我删掉了。"}]
        expected = base_for(turns, "", "删掉", "我", "那张照片", need=0)
        out, _ = J88.process_dialogue(turns, expected[:1], self.deps, self.model, False)
        self.assertEqual([t["span"] for t in out], [t["span"] for t in expected])

    def test_leading_pictographs_do_not_join_a_preverbal_object(self):
        for text, verb, actor, theme in (("🎁包裹被小杨签收。", "签收", "小杨", "包裹"),
                                         ("👩🏽‍💻昨天文件由小周保管。", "保管", "小周", "文件"),
                                         ("☀️这本书你看完了吗？", "看完", "你", "这本书"),
                                         ("📦你的快递我收到了。", "收到", "我", "你的快递")):
            with self.subTest(text=text):
                turns = [{"speaker": "A", "text": text}]
                rows = base_for(turns, "", verb, actor, theme, need=0)
                out, _ = J88.process_dialogue(turns, rows[:1], self.deps, self.model, False)
                self.assertEqual([x["span"] for x in out], [x["span"] for x in rows])

    def test_confirmed_passive_is_not_penalized_for_correct_upstream_orientation(self):
        for text, verb, agent, patient in (("包裹被小杨签收了。", "签收", "小杨", "包裹"),
                                           ("会议资料由总经理保管。", "保管", "总经理", "会议资料"),
                                           ("我的钥匙被邻居捡到了。", "捡到", "邻居", "我的钥匙")):
            turns = [{"speaker": "A", "text": text}]
            expected = base_for(turns, "", verb, agent, patient, need=0)
            for rows in (expected, expected[:1], expected[1:]):
                with self.subTest(text=text, roles=[r["role"] for r in rows]):
                    out, audit = J88.process_dialogue(turns, rows, self.deps, self.model, False)
                    self.assertEqual([t["span"] for t in out], [t["span"] for t in expected])
                    self.assertEqual(audit["changed_span"], 2 - len(rows))
                    self.assertEqual(audit["linked_history"], 0)
            strict = copy.deepcopy(self.model)
            strict.accept_bias = -40
            out, _ = J88.process_dialogue(turns, expected, self.deps, strict, False)
            self.assertEqual(out, [])

    def test_passive_reversal_requires_both_local_boundaries(self):
        turns = [{"speaker": "A", "text": "小区的门被保安锁上了。"}]
        swapped = base_for(turns, "", "锁上", "小区的门", "保安", need=0)
        for rows in (swapped[:1], swapped + [dict(swapped[0], span=[0, 3, 4])]):
            for role in ("actor", "theme"):
                pool = core.build_slot_candidates(turns, rows, swapped[0]["predicate"], role)
                self.assertFalse(any("passive_reversal" in x["cand"]["kinds"] for x in pool))

    def test_event_binding_requires_two_accepted_unambiguous_roles(self):
        turns = [{"speaker": "A", "text": "小许买了帽子和围巾。"},
                 {"speaker": "B", "text": "她收好了它。"}]
        prev = base_for(turns, "", "买", "小许", "帽子")
        query = base_for(turns, "", "收好", "她", "它", turn=1)
        ambiguous = prev + [dict(prev[1], span=[0, 7, 9])]
        for prior in (prev[:1], ambiguous):
            _, audit = J88.process_dialogue(turns, prior + query, self.deps, self.model, False)
            self.assertFalse(audit["antecedent_events"])
        strict = copy.deepcopy(self.model)
        strict.accept_bias = -40
        out, audit = J88.process_dialogue(turns, prev + query, self.deps, strict, False)
        self.assertEqual(out, [])
        self.assertFalse(audit["antecedent_events"])

    def test_reranked_margin_compares_against_the_best_other_link(self):
        turns = [{"speaker": "A", "text": "小王买了牛奶。"}]
        items = core.build_slot_candidates(turns, [], [0, 2, 3], "theme")
        scores = [dict(it, logit=value, prob=J88.sigmoid(value))
                  for it, value in zip(items, (2.0, 1.0, 0.0))]
        features = core.featurize_accept(items[0]["ctx"], scores, 1)
        self.assertEqual(features.get("margin_logit", 0), -0.25)

    def test_repeated_explicit_argument_uses_current_source(self):
        turns = [{"speaker": "A", "text": "小陆把钥匙放在桌上。"},
                 {"speaker": "B", "text": "后来他找到了钥匙。"}]
        rows = (base_for(turns, "", "放在", "小陆", "钥匙", need=0)
                + base_for(turns, "", "找到", "他", "钥匙", turn=1))
        out, _ = J88.process_dialogue(turns, rows, self.deps, self.model, False)
        self.assertEqual({t["role"]: t["span"] for t in out if t["predicate"][0] == 1},
                         {"actor": [0, 0, 2], "theme": [1, 6, 8]})

    def test_decorated_subject_keeps_local_and_historical_utf16_offsets(self):
        for prefix in ("😀", "🎉🌟", "☀️", "👩🏽‍💻", "🚲 ", "🌸昨天"):
            with self.subTest(prefix=prefix):
                turns = [{"speaker": "A", "text": prefix + "小王买了相机。"}]
                rows = base_for(turns, "", "买", "小王", "相机")
                out, _ = J88.process_dialogue(turns, rows, self.deps, self.model, False)
                self.assertEqual([x["span"] for x in out], [x["span"] for x in rows])

                turns[0]["text"] = prefix + "小王已经到机场。"
                turns.append({"speaker": "B", "text": "她发了消息。"})
                query = base_for(turns, "", "发", "她", "消息", turn=1)
                out, info, _ = J88.score_slot(turns, query, query[0]["predicate"], "actor",
                                               self.deps, self.model)
                self.assertTrue(info["linked_history"])
                self.assertEqual(out["span"], rows[0]["span"])

    def test_subject_evidence_beats_unanchored_history_fragments(self):
        for previous, name in (("小乔因为发烧请了假。", "小乔"),
                               ("小顾说“我喜欢这件外套”。", "小顾"),
                               ("我猜小何已经到机场了。", "小何"),
                               ("我听说小冯昨天去了书店。", "小冯")):
            with self.subTest(previous=previous):
                turns = [{"speaker": "A", "text": previous},
                         {"speaker": "B", "text": "她刚发了消息。"}]
                rows = base_for(turns, "", "发", "她", "消息", turn=1)
                out, _, _ = J88.score_slot(turns, rows, rows[0]["predicate"], "actor",
                                           self.deps, self.model)
                self.assertIsNotNone(out)
                self.assertEqual(core.surface(turns, out["span"]), name)
                self.assertEqual(out["span"][0], 0)

    def test_embedded_subject_boundaries_exclude_time_and_word_fragments(self):
        for text, invalid in (("我猜明天会下雨。", "明天"), ("我觉得今天有点冷。", "今天"),
                              ("说明书已经送来。", "明书")):
            turns = [{"speaker": "A", "text": text}]
            subjects = [core.surface(turns, c["span"])
                        for c in core.history_mentions(turns, [], 1) if "hist_subject" in c["kinds"]]
            self.assertNotIn(invalid, subjects)

    def test_fronted_theme_binds_to_subject_instead_of_reusing_its_pronoun(self):
        for topic, actor, verb in (("这本书", "你", "看完"), ("二组的月报", "你", "看"),
                                   ("你的快递", "我", "收到"), ("明天开会的材料", "我", "整理好")):
            with self.subTest(topic=topic):
                text = topic + actor + verb + "了吗？"
                turns = [{"speaker": "A", "text": text}]
                end = len(topic) + len(actor)
                rows = [{"predicate": [0, end, end + len(verb)], "role": "actor",
                         "span": [0, len(topic), end], "confidence": 0.9}]
                out, _ = J88.process_dialogue(turns, rows, self.deps, self.model, False)
                self.assertEqual({t["role"]: core.surface(turns, t["span"]) for t in out},
                                 {"actor": actor, "theme": topic})

    def test_shared_subject_requires_separate_evidence_for_object(self):
        for text, verb, expected in (("你跑步了吗？", "跑步", None),
                                     ("你照顾自己。", "照顾", "自己"),
                                     ("你问你自己。", "问", "你自己")):
            turns = [{"speaker": "A", "text": text}]
            rows = [{"predicate": [0, 1, 1 + len(verb)], "role": "actor",
                     "span": [0, 0, 1], "confidence": 0.9}]
            if expected:
                rows.append({"predicate": rows[0]["predicate"], "role": "theme",
                             "span": [0, 1 + len(verb), len(text) - 1], "confidence": 0.9})
            out, _ = J88.process_dialogue(turns, rows, self.deps, self.model, False)
            actual = {t["role"]: t["span"] for t in out}
            self.assertEqual(actual.get("actor"), [0, 0, 1])
            self.assertEqual(actual.get("theme"), rows[1]["span"] if expected else None)


class ModifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = J88.JointModel.load(ROOT / "artifacts/baselines_s90/fit88.json")

    def test_complete_phrases_survive_nested_and_decorated_boundaries(self):
        cases = [
            ("🎈小夏收到了姐姐从苏州寄来的那盒茶叶。", "收到", "小夏", "姐姐从苏州寄来的那盒茶叶"),
            ("👩🏽‍💻小周整理了他同事去年在𠮷野拍的那组老照片。", "整理", "小周", "他同事去年在𠮷野拍的那组老照片"),
            ("🌟小李找到了她的老师亲手做的蓝色木盒。", "找到", "小李", "她的老师亲手做的蓝色木盒"),
            ("小王保存了他在展览（北区，二楼）拍的那张照片。", "保存", "小王", "他在展览（北区，二楼）拍的那张照片"),
            ("小许借了邻居推荐的《𠮷野的春天》。", "借", "小许", "邻居推荐的《𠮷野的春天》"),
            ("☀️她从上海请来的那位老师讲解了课文。", "讲解", "她从上海请来的那位老师", "课文"),
            ("🎈小吴的同事推荐的维修师傅修好了水管。", "修好", "小吴的同事推荐的维修师傅", "水管"),
            ("她从𠮷野请来的老师昨天已经整理了教材。", "整理", "她从𠮷野请来的老师", "教材"),
            ("小李保留了叔叔年轻时在老家的院子里亲手画的那幅肖像。", "保留",
             "小李", "叔叔年轻时在老家的院子里亲手画的那幅肖像"),
        ]
        for text, verb, actor, theme in cases:
            turns = [dict(speaker="A", text=text)]
            full = base_for(turns, "", verb, actor, theme)
            index = int("的" in theme)
            role, span = full[index]["role"], full[index]["span"]
            predicate = full[index]["predicate"]
            for rows in (full, [full[1 - index]]):
                with self.subTest(text=text, num_rows=len(rows)):
                    pool = link_mentions(turns, predicate, role, base_rows=rows)
                    self.assertIn(span, [row["span"] for row in pool])
                    result = joint88.decode(turns, rows, model=self.model, enable_recovery=False)
                    actual = {r["role"]: core.surface(turns, r["span"]) for r in result["triples"]}
                    self.assertEqual(actual, {"actor": actor, "theme": theme})
                    self.assertEqual([r["span"] for r in result["triples"]], [r["span"] for r in full])

    def test_embedded_pronouns_do_not_query_the_outer_event(self):
        for text, verb, role in (
                ("她从上海请来的那位老师讲解了课文。", "讲解", "actor"),
                ("小许买了他昨天推荐的那本书。", "买", "theme"),
                ("他们一起设计的模型获奖了。", "获奖", "actor"),
                ("小许把她上周拍的照片收好了。", "收好", "theme")):
            with self.subTest(text=text):
                start = text.index(verb)
                end = start + len(verb)
                self.assertNotIn(role, core.role_pronouns(text, start, end))
                turns = [dict(speaker="A", text=text)]
                pred = [0, *u16(text, start, end)]
                ctx = mentions._empty_pool_context(turns, pred, role)
                self.assertIsNone(ctx["query_span"])
                self.assertEqual(core.build_slot_candidates(turns, [], pred, role)[0]["ctx"], ctx)

    def test_modifiers_stop_at_clause_coordination_and_unbalanced_delimiters(self):
        for text in ("小林收到了相机和小吴的雨伞。", "小林收到了包裹，里面有她的书。",
                     "小林收到了同事（北区，二楼寄来的书。", "小林收到了他寄的《老街。",
                     "小林收到了同事寄来的材料以及附件。", "小林收到了《𠮷野的春天》。"):
            turns = [dict(speaker="A", text=text)]
            pool = link_mentions(turns, [0, 2, 4], "theme")
            self.assertFalse(any("modified_phrase" in c["evidence"] for c in pool), text)
        for text, verb, role, query in (
                ("他拿走了她推荐的那本书。", "拿走", "actor", "他"),
                ("她寄来的那本书他读完了吗？", "读完", "actor", "他"),
                ("小吴找到它，放在她的桌上。", "找到", "theme", "它"),
                ("他买了她上周推荐的相机。", "推荐", "actor", "她")):
            start = text.index(verb)
            queries = core.role_pronouns(text, start, start + len(verb))
            self.assertEqual(queries[role]["surf"], query, text)

    def test_nested_argument_repairs_partial_upstream_mentions(self):
        cases = [
            ("🎈小林收到了她的同事寄来的那台相机。", "收到", "小林", "她的同事寄来的那台相机", "相机"),
            ("小吴借了他上周推荐的那本小说。", "借", "小吴", "他上周推荐的那本小说", "他"),
            ("小周买了姐姐的朋友设计的木盒。", "买", "小周", "姐姐的朋友设计的木盒", "姐姐"),
            ("小周拿到了同事从仓库带来的那台旧相机。", "拿到", "小周", "同事从仓库带来的那台旧相机", "相机"),
            ("☀️他从𠮷野请来的师傅修好了水管。", "修好", "他从𠮷野请来的师傅", "水管", "师傅"),
            ("小林把昨天从老家带来的那台相机收好了。", "收好", "小林", "昨天从老家带来的那台相机", "相机"),
            ("她从𠮷野买的相机被小林收好了。", "收好", "小林", "她从𠮷野买的相机", "相机"),
        ]
        for text, verb, actor, theme, fragment in cases:
            with self.subTest(text=text, fragment=fragment):
                turns = [dict(speaker="A", text="小高拿走了雨伞。"), dict(speaker="B", text=text)]
                prior = base_for(turns, "", "拿走", "小高", "雨伞")
                full = base_for(turns, "", verb, actor, theme, turn=1, need=0)
                rows = copy.deepcopy(full)
                i = int("的" in theme)
                left = text.index(fragment)
                clipped = [1, *u16(text, left, left + len(fragment))]
                rows[i]["span"] = clipped
                result = joint88.decode(turns, (prior + rows)[::-1], model=self.model, enable_recovery=False)
                current = [r for r in result["triples"] if r["predicate"][0] == 1]
                self.assertEqual([core.surface(turns, r["span"]) for r in current], [actor, theme])
                self.assertEqual([r["span"] for r in current], [r["span"] for r in full])
                self.assertFalse(result["diagnostics"]["antecedent_events"])
                self.assertNotIn("mention_span", result["events"][-1]["arguments"][i])
                self.assertEqual(rows[i]["span"], clipped)

    def test_followup_tracks_outer_event_and_full_object_over_inner_sender(self):
        first, second = "🎈小林收到了小周从𠮷野寄来的那台相机。", "她收好了它。"
        for lines in ((first, second), (first + second,)):
            turns = [dict(speaker="AB"[i], text=t) for i, t in enumerate(lines)]
            outer = base_for(turns, "", "收到", "小林", "小周从𠮷野寄来的那台相机")
            inner = base_for(turns, "", "寄来", "小周", "那台相机")
            last = base_for(turns, "", "收好", "她", "它", turn=len(lines) - 1)
            for source in (outer, outer[:1], [outer[0], dict(outer[1], span=inner[1]["span"])]):
                with self.subTest(lines=lines, source=source):
                    rows = list(reversed(source + inner + last))
                    result = joint88.decode(turns, rows, model=self.model, enable_recovery=False)
                    final = result["events"][-1]
                    self.assertEqual(final["predicate"], last[0]["predicate"])
                    self.assertEqual(final.get("antecedent_predicate"), outer[0]["predicate"])
                    self.assertEqual([a["span"] for a in final["arguments"]], [r["span"] for r in outer])
                    self.assertEqual([a["mention_span"] for a in final["arguments"]], [r["span"] for r in last])
                    self.assertIn(inner[0]["predicate"], [c["predicate"] for c in result["candidates"]])

    def test_serial_actions_and_competing_roles_cannot_license_extension(self):
        for text in ("小周拿了相机放在姐姐的桌上。", "小周拿了相机送给邻居的孩子。",
                     "小周拿了相机去同事的办公室。"):
            turns = [dict(speaker="A", text=text)]
            rows = base_for(turns, "", "拿", "小周", "相机")
            with self.subTest(text=text):
                links = link_mentions(turns, rows[0]["predicate"], "theme", base_rows=rows)
                self.assertFalse(any("modifier_extension" in r["evidence"] for r in links))
                result = joint88.decode(turns, rows, model=self.model, enable_recovery=False)
                self.assertEqual([r["span"] for r in result["triples"]], [r["span"] for r in rows])
        turns = [dict(speaker="A", text="小吴拿了邻居推荐的那台相机。")]
        rows = base_for(turns, "", "拿", "小吴", "相机")
        for ambiguous in (rows + [dict(rows[1], span=[0, 4, 6])],
                          [rows[0], dict(rows[1], confidence=0)]):
            links = link_mentions(turns, rows[0]["predicate"], "theme", base_rows=ambiguous)
            self.assertFalse(any("modifier_extension" in r["evidence"] for r in links))

    def test_only_accepted_affirmed_modifiers_supply_corrected_history(self):
        for start in ("小林没收到", "听说小林收到", "小林收到"):
            turns = [dict(speaker="A", text=start + "小周寄来的那台相机。"),
                     dict(speaker="B", text="她收好了它。")]
            source = base_for(turns, "", "收到", "小林", "相机")
            query = base_for(turns, "", "收好", "她", "它", turn=1)
            model = copy.deepcopy(self.model)
            if start == "小林收到":
                model.accept_bias = -40
            result = joint88.decode(turns, source + query, model=model, enable_recovery=False)
            self.assertFalse(result["diagnostics"]["antecedent_events"], start)
            for link in result["argument_candidates"]:
                if link["predicate"] == query[0]["predicate"] and "hist_base" in link["evidence"]:
                    self.assertIn(link["span"], [r["span"] for r in source])
            if start == "小林收到":
                self.assertEqual(result["triples"], [])

    def test_independent_following_event_is_not_inside_a_modifier(self):
        turns = [dict(speaker="A", text="小林收到了小周寄来的相机。"),
                 dict(speaker="B", text="小夏买了雨伞。"),
                 dict(speaker="A", text="她收好了它。")]
        source = base_for(turns, "", "收到", "小林", "相机")
        inner = base_for(turns, "", "寄来", "小周", "相机")
        later = base_for(turns, "", "买", "小夏", "雨伞", turn=1)
        query = base_for(turns, "", "收好", "她", "它", turn=2)
        result = joint88.decode(turns, source + inner + later + query, model=self.model, enable_recovery=False)
        final = result["events"][-1]
        self.assertEqual(final["antecedent_predicate"], later[0]["predicate"])
        self.assertEqual([a["span"] for a in final["arguments"]], [r["span"] for r in later])

    def test_relative_verb_cannot_stand_in_for_a_denied_outer_event(self):
        turns = [dict(speaker="A", text="小林并没有收到小周寄来的那台相机。"),
                 dict(speaker="B", text="她收好了它。")]
        outer = base_for(turns, "", "收到", "小林", "小周寄来的那台相机")
        inner = base_for(turns, "", "寄来", "小周", "那台相机")
        query = base_for(turns, "", "收好", "她", "它", turn=1)
        result = joint88.decode(turns, outer + inner + query, model=self.model, enable_recovery=False)
        self.assertFalse(result["diagnostics"]["antecedent_events"])
        self.assertTrue(any(r["predicate"] == query[0]["predicate"] for r in result["triples"]))

    def test_historical_augmentation_keeps_nested_title_and_branch_boundaries(self):
        for phrase in ("老师推荐的《𠮷野的春天》", "姐姐写的《小城（上，秋天）的故事》",
                       "老师上周刚给我推荐的那本《𠮷野的春天》",
                       "姐姐的【笔记（上，春天）】",
                       "小周推荐的云海酒店（𠮷野店，东区）"):
            with self.subTest(phrase=phrase):
                prefix = "🎈小林找到了"
                turns = [dict(speaker="A", text=prefix + phrase + "。"),
                         dict(speaker="B", text="她推荐它吗？")]
                target = [0, *u16(turns[0]["text"], len(prefix), len(prefix + phrase))]
                pool = mentions.augment(turns, [], [1, 1, 3], "theme", [])
                spans = [r["cand"]["span"] for r in pool]
                self.assertIn(target, spans)
                self.assertLessEqual(len(spans), 32)
                for span in spans:
                    word = core.surface(turns, span)
                    for left, right in (("《", "》"), ("（", "）"), ("【", "】")):
                        self.assertEqual(word.count(left), word.count(right), word)

    def test_historical_boundaries_check_pair_types_and_utf16_budget(self):
        for phrase, keep in (("她的《" + "𠮷" * 14 + "》", True),
                             ("她的《" + "𠮷" * 14 + "野》", False),
                             ("她的《小城（上，秋天》）", False),
                             ("她的相机（东区)", False),
                             ("她的《新书", False)):
            with self.subTest(phrase=phrase):
                turns = [dict(speaker="A", text="小林买了" + phrase + "。小吴买了雨伞。"),
                         dict(speaker="B", text="她收好了它。")]
                pool = mentions.augment(turns, [], [1, 1, 3], "theme", [])
                words = [core.surface(turns, item["cand"]["span"]) for item in pool]
                self.assertIn("雨伞", words)
                self.assertEqual(phrase in words, keep)
                self.assertTrue(all(word and "。" not in word for word in words))
                self.assertTrue(all(item["cand"]["span"][2] - item["cand"]["span"][1] <= 32
                                    for item in pool))

    def test_marked_arguments_preserve_protected_content_and_embedded_coverbs(self):
        cases = [
            ("🎈小王把姐姐推荐的《被遗忘的春天》收好了。", "小王", "姐姐推荐的《被遗忘的春天》"),
            ("小王把小周在展馆（东区，二楼）拍的照片收好了。", "小王", "小周在展馆（东区，二楼）拍的照片"),
            ("她写的《小城（上，秋天）的故事》被小王收好了。", "小王", "她写的《小城（上，秋天）的故事》"),
            ("相机被他从𠮷野请来的维修师傅收好了。", "他从𠮷野请来的维修师傅", "相机"),
        ]
        for text, actor, theme in cases:
            with self.subTest(text=text):
                turns = [dict(speaker="A", text=text)]
                expected = base_for(turns, "", "收好", actor, theme, need=0)
                for rows in (expected, [expected[int("的" in actor)]]):
                    result = joint88.decode(turns, rows, model=self.model, enable_recovery=False)
                    self.assertEqual([core.surface(turns, r["span"]) for r in result["triples"]],
                                     [actor, theme])
                    self.assertEqual([r["span"] for r in result["triples"]], [r["span"] for r in expected])

    def test_enclosed_head_stays_with_outer_event_in_both_history_paths(self):
        for phrase, verb, subject, head in (
                ("老师推荐的那本《𠮷野的春天》", "推荐", "老师", "𠮷野的春天"),
                ("姐姐写的《小城（上，秋天）的故事》", "写", "姐姐", "《小城（上，秋天）的故事》"),
                ("小周推荐的云海酒店（𠮷野店，东区）", "推荐", "小周", "云海酒店")):
            first, follow = "🎈小林找到了" + phrase + "。", "她收好了它。"
            for lines in ((first, follow), (first + follow,)):
                turns = [dict(speaker="AB"[i], text=line) for i, line in enumerate(lines)]
                outer = base_for(turns, "", "找到", "小林", phrase)
                inner = base_for(turns, "", verb, subject, head)
                query = base_for(turns, "", "收好", "她", "它", turn=len(lines) - 1)
                clipped = [outer[0], dict(outer[1], span=inner[1]["span"])]
                for source in (outer, outer[:1], clipped):
                    with self.subTest(lines=lines, source=source):
                        rows = list(reversed(source + inner + query))
                        result = joint88.decode(turns, rows, model=self.model, enable_recovery=False)
                        by_pred = {tuple(e["predicate"]): e for e in result["events"]}
                        before = by_pred[tuple(outer[0]["predicate"])]
                        after = by_pred[tuple(query[0]["predicate"])]
                        self.assertEqual(after.get("antecedent_predicate"), outer[0]["predicate"])
                        for event in (before, after):
                            self.assertEqual([a["span"] for a in event["arguments"]],
                                             [r["span"] for r in outer])
                        self.assertEqual([a["mention_span"] for a in after["arguments"]],
                                         [r["span"] for r in query])

    def test_marked_pronoun_before_a_title_survives_without_inner_queries(self):
        for text, role, pronoun in (("她把他推荐的《被遗忘的春天》收好了。", "actor", "她"),
                                    ("她把老师写的《他》收好了。", "actor", "她"),
                                    ("它被他从展馆（东区，二楼）请来的师傅收好了。", "theme", "它")):
            start = text.index("收好")
            queries = core.role_pronouns(text, start, start + 2)
            self.assertEqual(queries, {role: dict(a=0, b=1, surf=pronoun)}, text)

    def test_interior_fragments_do_not_license_a_whole_title_or_branch(self):
        for phrase, fragment in (("老师推荐的《春天》《秋天》", "春天》《秋天"),
                                 ("老师推荐的《𠮷野的春天》", "春天》"),
                                 ("小周推荐的云海酒店（𠮷野店，东区）", "𠮷野店，东区）"),
                                 ("小周推荐的云海酒店（𠮷野店，东区）", "云海酒店（𠮷野店")):
            turns = [dict(speaker="A", text="🎈小林找到了" + phrase + "。")]
            rows = base_for(turns, "", "找到", "小林", fragment)
            links = link_mentions(turns, rows[0]["predicate"], "theme", base_rows=rows)
            self.assertFalse(any("modifier_extension" in c["evidence"] for c in links), fragment)

    def test_repeated_head_keeps_local_offsets_and_selects_the_outer_actor(self):
        for phrase, verb, head, repeat in (
                ("小周从𠮷野寄来的那台相机", "寄来", "那台相机", "那台相机"),
                ("小周从𠮷野寄来的那台相机", "寄来", "那台相机", "相机"),
                ("小周推荐的云海酒店（𠮷野店，东区）", "推荐", "云海酒店", "云海酒店"),
                ("小周写的《𠮷野的春天》", "写", "𠮷野的春天", "《𠮷野的春天》"),
                ("小周写的那本《𠮷野的春天》", "写", "那本《𠮷野的春天》", "那本《𠮷野的春天》"),
                ("小周写的《𠮷野的春天》", "写", "𠮷野的春天", "𠮷野的春天")):
            first, last = "🎈小林找到了" + phrase + "。", "她看到了" + repeat + "。"
            for lines in ((first, last), (first + last,)):
                with self.subTest(lines=lines):
                    turns = [dict(speaker="AB"[i], text=line) for i, line in enumerate(lines)]
                    outer = base_for(turns, "", "找到", "小林", phrase)
                    inner = base_for(turns, "", verb, "小周", head)
                    query = base_for(turns, "", "看到", "她", repeat, turn=len(lines) - 1)
                    result = joint88.decode(turns, (outer + inner + query)[::-1],
                                            model=self.model, enable_recovery=False)
                    final = result["events"][-1]
                    self.assertEqual(final["predicate"], query[0]["predicate"])
                    self.assertEqual(final.get("antecedent_predicate"), outer[0]["predicate"])
                    self.assertEqual([a["span"] for a in final["arguments"]],
                                     [outer[0]["span"], query[1]["span"]])
                    self.assertEqual(final["arguments"][0]["mention_span"], query[0]["span"])
                    self.assertNotIn("mention_span", final["arguments"][1])

    def test_a_distinct_local_title_does_not_reopen_a_similar_event(self):
        turns = [dict(speaker="A", text="🎈小林找到了小周写的《𠮷野的春天》。"),
                 dict(speaker="B", text="她看到了《春天》。")]
        rows = (base_for(turns, "", "找到", "小林", "小周写的《𠮷野的春天》")
                + base_for(turns, "", "写", "小周", "𠮷野的春天")
                + base_for(turns, "", "看到", "她", "《春天》", turn=1))
        result = joint88.decode(turns, rows, model=self.model, enable_recovery=False)
        self.assertFalse(result["diagnostics"]["antecedent_events"])
        self.assertEqual(result["events"][-1]["arguments"][-1]["span"], rows[-1]["span"])

    def test_direct_title_requires_a_single_complete_utf16_bounded_name(self):
        for title, keep in (("《" + "𠮷" * 15 + "》", True),
                            ("《" + "𠮷" * 15 + "野》", False),
                            ("《风（上，秋天）》", True),
                            ("《风》《雨》", False), ("《风（上》）", False), ("《风", False)):
            with self.subTest(title=title):
                prefix = "🎈她看到了"
                text = prefix + title + "。"
                turns = [dict(speaker="A", text=text)]
                pred = [0, *u16(text, text.index("看到"), text.index("看到") + 2)]
                target = [0, *u16(text, len(prefix), len(prefix + title))]
                pool = link_mentions(turns, pred, "theme")
                direct = [r["span"] for r in pool if "theme_post" in r["evidence"]]
                self.assertEqual(target in direct, keep)

    def test_two_independent_matching_heads_remain_ambiguous(self):
        turns = [dict(speaker="A", text="小林收到了小周寄来的那台相机。"),
                 dict(speaker="B", text="小许买了小陈推荐的那台相机。"),
                 dict(speaker="A", text="她收好了相机。")]
        rows = (base_for(turns, "", "收到", "小林", "小周寄来的那台相机")
                + base_for(turns, "", "买", "小许", "小陈推荐的那台相机", turn=1)
                + base_for(turns, "", "收好", "她", "相机", turn=2))
        result = joint88.decode(turns, rows, model=self.model, enable_recovery=False)
        self.assertEqual(result["diagnostics"]["antecedent_events"], [])
        self.assertIn(rows[-1]["span"], [a["span"] for a in result["events"][-1]["arguments"]])

    def test_repeated_head_uses_only_the_four_previous_turns(self):
        for distance in (4, 5):
            with self.subTest(distance=distance):
                phrase = "小周从𠮷野寄来的那台相机"
                turns = [dict(speaker="A", text="🎈小林找到了" + phrase + "。")]
                turns.extend(dict(speaker="B", text="嗯。") for _ in range(distance - 1))
                turns.append(dict(speaker="B", text="她看到了相机。"))
                outer = base_for(turns, "", "找到", "小林", phrase)
                inner = base_for(turns, "", "寄来", "小周", "那台相机")
                query = base_for(turns, "", "看到", "她", "相机", turn=distance)
                result = joint88.decode(turns, outer + inner + query, model=self.model, enable_recovery=False)
                final = result["events"][-1]
                self.assertEqual(final["predicate"], query[0]["predicate"])
                self.assertEqual(final.get("antecedent_predicate"), outer[0]["predicate"] if distance == 4 else None)
                self.assertEqual(final["arguments"][-1]["span"], query[1]["span"])
                if distance == 5:
                    self.assertTrue(all(a["span"][0] == distance for a in final["arguments"]))

    def test_three_nested_predicates_resolve_to_the_unique_enclosing_event(self):
        phrase = "小周请小吴从𠮷野寄来的那台相机"
        first, last = "🎈小林收到了" + phrase + "。", "她收好了它。"
        for lines in ((first, last), (first + last,)):
            with self.subTest(lines=lines):
                turns = [dict(speaker="AB"[i], text=line) for i, line in enumerate(lines)]
                outer = base_for(turns, "", "收到", "小林", phrase)
                middle = base_for(turns, "", "请", "小周", "小吴从𠮷野寄来的那台相机")
                inner = base_for(turns, "", "寄来", "小吴", "那台相机")
                query = base_for(turns, "", "收好", "她", "它", turn=len(lines) - 1)
                result = joint88.decode(turns, (outer + middle + inner + query)[::-1],
                                        model=self.model, enable_recovery=False)
                final = result["events"][-1]
                self.assertEqual(final.get("antecedent_predicate"), outer[0]["predicate"])
                self.assertEqual([a["span"] for a in final["arguments"]], [r["span"] for r in outer])


class PublicDecodeTests(unittest.TestCase):
    def test_default_decoder_to_public_links_and_back_through_baseline(self):
        from s90_integrated import decode_dialogue
        from s90_lanes.integration import analyze_dialogue

        turns = [dict(speaker="A", text="🎈小陈买了相机。"),
                 dict(speaker="B", text="她收好了它。")]
        before = copy.deepcopy(turns)
        upstream = decode_dialogue(turns)
        inputs = json.loads(json.dumps(upstream, allow_nan=False))
        _, rows = link87.prepare_links(turns, inputs)
        self.assertEqual({row["predicate"][0] for row in rows}, {0, 1}, rows)
        result = joint88.decode(turns, inputs, enable_recovery=False)
        self.assertEqual(inputs, upstream)
        self.assert_consistent(result, turns)
        self.assertEqual({t["predicate"][0] for t in result["triples"]}, {0, 1})
        for propose in (None, link87.link_candidates, link_mentions):
            # Exercise the actual baseline consumer with the decoded JSON.
            # Only the provider is injected, never the integration validators.
            pool = result["argument_candidates"]
            if propose is not None:
                pool = [link for c in result["candidates"] for role in ("actor", "theme")
                        for link in propose(turns, c["predicate"], role, base_rows=inputs)]
            self.assertTrue(any(link["is_history"] for link in pool))
            payload = json.loads(json.dumps(dict(result, argument_candidates=pool), allow_nan=False))
            with patch("s90_integrated.decoder.decode_dialogue", return_value=payload) as provider:
                output = analyze_dialogue(turns)
            provider.assert_called_once_with(turns)
            self.assertEqual(output["diagnostics"]["errors"], {})
            self.assertEqual(output["diagnostics"]["selected"], "s90_integrated")
            self.assertEqual(output["consumer_views"]["core"]["events"], result["events"])
            self.assertEqual(output["consumer_views"]["life"]["events"], [])
            self.assertEqual(output["argument_candidates"], pool)
            self.assertEqual(output["triples"], result["triples"])
        self.assertEqual(turns, before)

    def test_selected_links_preserve_both_coordinates_after_json_round_trip(self):
        first, second = "🎈小陈买了相机。", "她收好了它。"
        for lines in ((first, second), (first + second,)):
            turns = [dict(speaker="AB"[i], text=t) for i, t in enumerate(lines)]
            history = base_for(turns, "", "买", "小陈", "相机")
            query = base_for(turns, "", "收好", "她", "它", turn=len(lines) - 1)
            pred = query[0]["predicate"]
            result = joint88.decode(turns, history + query, enable_recovery=False)
            for replay in (False, True):
                with self.subTest(lines=lines, replay=replay):
                    if replay:
                        result = joint88.decode(turns, json.loads(json.dumps(result, allow_nan=False)),
                                                enable_recovery=False)
                    self.assert_consistent(result, turns)
                    event, = [e for e in result["events"] if e["predicate"] == pred]
                    for row, old in zip(query, history):
                        role = row["role"]
                        arg, = [a for a in event["arguments"] if a["role"] == role]
                        triple, = [t for t in result["triples"] if t["predicate"] == pred and t["role"] == role]
                        chosen, = [c for c in result["argument_candidates"] if c["predicate"] == pred
                                   and c["role"] == role and c["span"] == triple["span"]]
                        for link in (arg, triple, chosen):
                            self.assertEqual(link["span"], old["span"])
                            self.assertEqual(link.get("mention_span"), row["span"])
                            self.assertIs(link["is_history"], len(lines) == 2)
                        self.assertEqual(arg["confidence"], triple["confidence"])
                        self.assertIsNot(arg["mention_span"], triple["mention_span"])
                        self.assertIsNot(chosen["mention_span"], triple["mention_span"])

    def test_defaults_ignore_local_training_outputs_in_relocated_checkout(self):
        turns = [{"speaker": "A", "text": "🎈小陈买了相机。"},
                 {"speaker": "B", "text": "她收好了它。"}]
        rows = base_for(turns, "", "买", "小陈", "相机")
        rows += base_for(turns, "", "收好", "她", "它", turn=1)
        artifact = "artifacts/baselines_s90/fit88.json"
        deps = J88.load_dependencies()
        pinned = J88.JointModel.load(ROOT / artifact)
        expected = J88.process_dialogue(turns, rows, deps, pinned)
        self.assertTrue(expected[0])
        reference = joint88.decode(turns, rows)
        self.assertEqual(reference["provenance"]["artifact"], artifact)
        self.assertEqual(reference, joint88.decode(turns, rows, enable_recovery=True))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "另一份 checkout"
            fit = root / artifact
            fit.parent.mkdir(parents=True)
            fit.write_bytes((ROOT / artifact).read_bytes())
            joint = root / "joint88"
            link = root / "link87"
            joint.mkdir()
            link.mkdir()
            with patch.object(J88, "HERE", joint), patch.object(J88, "PROJECT_ROOT", root), \
                    patch.object(J88, "load_dependencies", return_value=deps):
                for folder in (link, joint):
                    local = folder / "model.json"
                    local.write_text(json.dumps(model_data(accept_bias=-40)), encoding="utf-8")
                    with self.subTest(folder=folder.name):
                        override = J88.JointModel.load(local)
                        self.assertNotEqual(J88.process_dialogue(turns, rows, deps, override)[0], expected[0])
                        self.assertEqual(J88.process_dialogue(turns, rows), expected)
                        with patch.object(J88.JointModel, "load", wraps=J88.JointModel.load) as load:
                            self.assertEqual(joint88.decode(turns, rows), reference)
                            load.assert_called_once_with(fit)

    def assert_consistent(self, result, turns):
        from s90_lanes.eval.worker import check_projection
        from s90_lanes.integration.api import _result

        self.assertEqual(validate_result(result, turns), result)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertEqual(_result(copy.deepcopy(result), turns), result)
        _, replay = link87.prepare_links(turns, result)
        self.assertEqual(replay, [{k: v for k, v in row.items() if k != "provenance"}
                                  for row in result["triples"]])
        check_projection(result)
        self.assertEqual(result["diagnostics"]["route"], "joint88")
        self.assertEqual(result["diagnostics"]["kept"], len(result["triples"]))
        predicates = {tuple(validate_span(c["predicate"], turns)) for c in result["candidates"]}
        self.assertEqual(len(predicates), len(result["candidates"]))
        links = set()
        for row in result["argument_candidates"]:
            self.assertIn(tuple(row["predicate"]), predicates)
            self.assertEqual(row["status"], "candidate")
            self.assertEqual(row["provenance"], result["provenance"])
            self.assertTrue(0 <= row["confidence"] <= 1)
            span = validate_span(row["span"], turns)
            self.assertTrue(core.argument_geometry(row["predicate"], span))
            links.add((tuple(row["predicate"]), row["role"], tuple(span)))
        self.assertEqual(len(links), len(result["argument_candidates"]))
        for row in result["triples"]:
            self.assertIn((tuple(row["predicate"]), row["role"], tuple(row["span"])), links)
        for event in result["events"]:
            self.assertFalse(event["memory_eligible"])
            self.assertEqual(event["lemma"], core.surface(turns, event["predicate"]))
            for spans in event["attribution"]["evidence"].values():
                for span in spans:
                    self.assertEqual(validate_span(span, turns)[0], event["predicate"][0])

    def test_public_decode_keeps_selected_links_and_original_mentions_in_one_pass(self):
        turns = [{"speaker": "A", "text": "🎈小陈买了相机。"},
                 {"speaker": "B", "text": "她收好了它。"}]
        first = base_for(turns, "", "买", "小陈", "相机")
        query = base_for(turns, "", "收好", "她", "它", turn=1)
        rows = list(reversed(first + query))
        original = copy.deepcopy((turns, rows))
        legacy, audit = J88.process_dialogue(turns, rows, enable_recovery=False)
        with patch.object(J88, "process_dialogue", wraps=J88.process_dialogue) as observe:
            result = joint88.decode(turns, {"triples": rows}, enable_recovery=False)
        self.assertEqual(observe.call_count, 1)
        self.assert_consistent(result, turns)
        self.assertEqual([{k: row[k] for k in ("predicate", "role", "span", "confidence")}
                          for row in result["triples"]], legacy)
        self.assertEqual(result["diagnostics"]["linked_history"], audit["linked_history"])
        self.assertEqual(result["diagnostics"]["antecedent_events"], [
            {"predicate": query[0]["predicate"], "antecedent": first[0]["predicate"]}])
        event = result["events"][-1]
        self.assertEqual(event["antecedent_predicate"], first[0]["predicate"])
        self.assertEqual([core.surface(turns, a["span"]) for a in event["arguments"]], ["小陈", "相机"])
        self.assertEqual([core.surface(turns, a["mention_span"]) for a in event["arguments"]], ["她", "它"])
        self.assertEqual(result, joint88.decode(turns, rows, enable_recovery=False))
        event["arguments"][0]["span"].clear()
        event["antecedent_predicate"].clear()
        self.assertEqual(result["triples"][-2]["span"], [0, 2, 4])
        self.assertEqual((turns, rows), original)

    def test_negation_reporting_and_hypothesis_keep_original_cue_boundaries(self):
        cases = [("小王没买相机。", "negated", "没", "negated"),
                 ("听说小王买了相机。", "quoted", "听说", "reporting"),
                 ("她说：“小王买了相机。”", "quoted", "“", "quoted"),
                 ("如果小王买了相机。", "hypothetical", "如果", "hypothetical")]
        for sentence, flag, cue, field in cases:
            with self.subTest(sentence=sentence):
                turns = [{"speaker": "A", "text": "之前呢？"},
                         {"speaker": "B", "text": "🎈" + sentence}]
                base = base_for(turns, "", "买", "小王", "相机", turn=1)
                result = joint88.decode(turns, base, enable_recovery=False)
                self.assert_consistent(result, turns)
                event, = result["events"]
                self.assertTrue(event[flag])
                self.assertEqual(event["status"], "not_asserted")
                evidence = event["attribution"]["evidence"][field]
                self.assertIn(cue, [core.surface(turns, span) for span in evidence])

    def test_recovery_without_seeds_and_explicit_no_recovery(self):
        turns = [{"speaker": "A", "text": "🎈她收好了它。"}]
        model = J88.JointModel(model_data(recover_partial=False))
        result = joint88.decode(turns, model=model)
        self.assert_consistent(result, turns)
        self.assertEqual(result["provenance"]["artifact"], "injected")
        self.assertTrue(result["candidates"])
        self.assertTrue(result["events"])
        self.assertGreater(result["diagnostics"]["recovered_predicates"], 0)
        empty = joint88.decode(turns, enable_recovery=False, model=model)
        self.assert_consistent(empty, turns)
        for field in ("events", "candidates", "argument_candidates", "triples"):
            self.assertEqual(empty[field], [])

    def test_long_dialogue_retains_absolute_turns_and_only_recent_role_evidence(self):
        turns = [{"speaker": "AB"[i % 2], "text": "嗯。"} for i in range(32)]
        turns[0]["text"] = "小何买了花瓶。"
        turns[26]["text"] = "小刘买了雨伞。"
        turns[27]["text"] = "🎈小陈买了相机。"
        turns[31]["text"] = "她收好了它。"
        rows = (base_for(turns, "", "买", "小何", "花瓶")
                + base_for(turns, "", "买", "小刘", "雨伞", turn=26)
                + base_for(turns, "", "买", "小陈", "相机", turn=27)
                + base_for(turns, "", "收好", "她", "它", turn=31))
        model = J88.JointModel.load(J88._default_model_path())
        result = joint88.decode(turns, rows, model=model, enable_recovery=False)
        self.assert_consistent(result, turns)
        recent = [r for r in result["argument_candidates"] if r["predicate"][0] == 31]
        self.assertTrue(all(r["span"][0] >= 27 for r in recent))
        self.assertIn([27, 2, 4], [r["span"] for r in recent])
        self.assertEqual(result["events"][-1]["antecedent_predicate"], [27, 4, 5])
        extended = turns + [{"speaker": "A", "text": "小军买了手表。"}]
        later = base_for(extended, "", "买", "小军", "手表", turn=32)
        longer = joint88.decode(extended, later + rows, model=model, enable_recovery=False)
        for field in ("events", "triples", "candidates", "argument_candidates"):
            self.assertEqual([r for r in longer[field] if r["predicate"][0] < 32], result[field])

    def test_bad_public_request_fails_before_loading_weights(self):
        turns = [{"speaker": "A", "text": "🎈小王买了相机。"}]
        row = dict(predicate=[0, 4, 5], role="actor", span=[0, 1, 4])
        with patch.object(J88.JointModel, "load", side_effect=AssertionError):
            for options in (dict(base_rows=[row]), dict(base_rows={"events": []}),
                            dict(enable_recovery="false"), dict(model={})):
                with self.subTest(options=options), self.assertRaises(ContractError):
                    joint88.decode(turns, **options)


class Joint88Tests(unittest.TestCase):
    def test_package_runtime_preserves_host_imports(self):
        path = sys.path.copy()
        host_core, host_mentions = object(), object()
        with patch.dict(sys.modules, {"core": host_core, "mentions": host_mentions}):
            deps = J88.load_dependencies()
            self.assertIs(deps.core, core)
            self.assertIs(deps.augment, mentions.augment)
            self.assertIs(J88.load_dependencies().attribution, deps.attribution)
            self.assertIs(sys.modules["core"], host_core)
            self.assertIs(sys.modules["mentions"], host_mentions)
            self.assertEqual(sys.path, path)

    def test_standalone_cli_matches_package_and_preserves_host_imports(self):
        turns = [{"speaker": "A", "text": "😀小王去了北京。"}]
        rows = base_for(turns, "", "去", "小王", "北京")
        expected, _ = J88.process_dialogue(turns, rows)
        self.assertTrue(expected)
        host = {"core": object(), "mentions": object()}
        search = sys.path.copy()
        with tempfile.TemporaryDirectory() as td, patch.dict(sys.modules, host), \
                patch.object(sys, "path", search.copy()):
            root = Path(td) / "独立 checkout"
            for name in ("joint88/run.py", "link87/core.py", "mention88/mentions.py",
                         "attribution87/annotate.py", "event87/judgment.py",
                         "artifacts/baselines_s90/fit88.json"):
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((ROOT / name).read_bytes())
            script = runpy.run_path(str(root / "joint88/run.py"))
            inp, base = root / "input.jsonl", root / "base.jsonl"
            inp.write_text(json.dumps({"turns": turns}) + "\n", encoding="utf-8")
            base.write_text(json.dumps({"triples": rows}) + "\n", encoding="utf-8")
            local = root / "joint88/model.json"
            local.write_text(json.dumps(model_data(accept_bias=-40)), encoding="utf-8")
            for label, extra, triples in (("default", [], expected), ("local", ["--model", str(local)], [])):
                output = root / (label + ".jsonl")
                args = ["--input", str(inp), "--base", str(base), "--output", str(output), *extra]
                with self.subTest(label=label), patch.object(sys, "stdout", io.StringIO()) as stdout:
                    self.assertEqual(script["main"](args), 0)
                    self.assertEqual(json.loads(stdout.getvalue())["rows"], 1)
                    self.assertEqual(json.loads(output.read_text(encoding="utf-8")), {"triples": triples})
                    self.assertEqual(sys.path, search)
                    for name, module in host.items():
                        self.assertIs(sys.modules[name], module)
            self.assertFalse((root / "tmp").exists())

    def test_custom_root_is_isolated_even_after_dependency_failure(self):
        host = {"core": object(), "mentions": object(), "joint88_attribution87_annotate": object(),
                "joint88_event87_judgment": None}
        search = sys.path.copy()
        with tempfile.TemporaryDirectory() as td, patch.dict(sys.modules, host), \
                patch.object(sys, "path", search.copy()):
            root = Path(td)
            for name in ("link87/core.py", "attribution87/annotate.py", "event87/judgment.py"):
                path = root / name
                path.parent.mkdir()
                path.write_text("origin = 'custom'\n", encoding="utf-8")
            override = fake_deps().augment
            deps = J88.load_dependencies(root, augment_override=override)
            self.assertIs(deps.augment, override)
            self.assertEqual(deps.core.origin, "custom")
            mention = root / "mention88/mentions.py"
            mention.parent.mkdir()
            mention.write_text("import core\nraise ImportError(core.origin)\n", encoding="utf-8")
            with self.assertRaisesRegex(J88.DependencyError, "mention88.*custom"):
                J88.load_dependencies(root)
            self.assertEqual(sys.path, search)
            for name, module in host.items():
                self.assertIs(sys.modules[name], module)
            del sys.modules["core"]
            mention.write_text("import core\ndef augment(): return core\n", encoding="utf-8")
            retry = J88.load_dependencies(root)
            self.assertIs(retry.augment(), retry.core)
            self.assertNotIn("core", sys.modules)

    def test_optional_trace_matches_each_scored_link_without_a_second_pass(self):
        turns = [{"speaker": "A", "text": "🎈小许买了帽子。"},
                 {"speaker": "B", "text": "她收好了它。"}]
        rows = (base_for(turns, "", "买", "小许", "帽子")
                + base_for(turns, "", "收好", "她", "它", turn=1))
        deps, model = J88.load_dependencies(), J88.JointModel.load(J88._default_model_path())
        original, raw = J88.process_dialogue(turns, rows, deps, model, False)
        self.assertNotIn("candidates", raw)
        self.assertNotIn("argument_candidates", raw)
        with patch.object(core, "featurize_link", wraps=core.featurize_link) as observe:
            out, trace = J88.process_dialogue(turns, rows, deps, model, False,
                                              collect_candidates=True)
        pool = trace.pop("argument_candidates")
        predicates = trace.pop("candidates")
        self.assertEqual(out, original)
        self.assertEqual(trace, raw)
        self.assertEqual([c["predicate"] for c in predicates], [r["predicate"] for r in rows[::2]])
        observed = [call.args[0] for call in observe.call_args_list]
        self.assertEqual([(r["predicate"], r["role"], r["span"]) for r in pool],
                         [(it["ctx"]["pred"], it["ctx"]["role"], it["cand"]["span"])
                          for it in observed])
        self.assertGreater(len(pool), len(out))
        for link in pool:
            if link["predicate"][0] == 1:
                self.assertEqual(link["mention_span"], rows[2 if link["role"] == "actor" else 3]["span"])
        pool[0]["span"].clear()
        self.assertEqual(out, original)

    def test_trace_keeps_below_threshold_proposals_without_fabricating_slots(self):
        turns = [{"speaker": "A", "text": "🎈她收好了它。"}]
        model = J88.JointModel(model_data(pred_bias=-40.0))
        out, trace = J88.process_dialogue(turns, [], model=model, collect_candidates=True)
        self.assertFalse(out)
        self.assertFalse(trace["argument_candidates"])
        proposals = core.propose_recovery_predicates(turns, 0)
        self.assertTrue(proposals)
        self.assertEqual([r["predicate"] for r in trace["candidates"]],
                         sorted(r["predicate"] for r in proposals))
        for row in trace["candidates"]:
            self.assertIn("recovery", row["evidence"])
            self.assertLess(row["confidence"], model.pred_threshold)

    def test_fake_objects_augment_contract_and_m88_candidate_selection(self):
        turns = [{"speaker": "A", "text": "小明喜欢北京。"}, {"speaker": "B", "text": "知道。"}]
        base = base_for(turns[:1], "小明喜欢北京。", "喜欢", "小明", "北京")
        deps = fake_deps()
        model = J88.JointModel(model_data(link_weight=0.0, m88_fallback=1.0))
        pred = base[0]["predicate"]
        out, info, audit = J88.score_slot(turns, base, pred, "actor", deps, model)
        self.assertIsNotNone(out)
        self.assertEqual(out["span"], [0, *u16("小明喜欢北京。", 0, 2)])
        self.assertEqual(len(deps.calls), 1)
        call = deps.calls[0]
        self.assertEqual(call["role"], "actor")
        self.assertEqual(call["pred"], pred)
        self.assertGreaterEqual(call["n_candidates"], 1)
        self.assertIn([0, *u16("小明喜欢北京。", 0, 2)], call["original_spans"])
        self.assertEqual(info["accepted"], True)
        self.assertGreater(audit["m88_bonus"], 0.0)

    def test_zero_evidence_or_low_acceptance_is_rejected(self):
        turns = [{"speaker": "A", "text": "小明去了北京。"}]
        base = base_for(turns, "小明去了北京。", "去", "小明", "北京")
        deps = fake_deps()
        model = J88.JointModel(model_data(accept_bias=-12.0, accept_threshold=0.8))
        out, info, _ = J88.score_slot(turns, base, base[0]["predicate"], "actor", deps, model)
        self.assertIsNone(out)
        self.assertFalse(info["accepted"])

    def test_augment_cannot_add_overlapping_or_unseen_same_turn_spans(self):
        turns = [{"speaker": "A", "text": "小明喜欢北京。"}]
        base = base_for(turns, turns[0]["text"], "喜欢", "小明", "北京")
        deps = fake_deps()
        original_augment = deps.augment

        def malformed_augment(turns, base_rows, pred, role, candidates):
            result = original_augment(turns, base_rows, pred, role, candidates)
            ctx = candidates[0]["ctx"]
            result.extend([
                item([pred[0], pred[1], pred[2]], kinds={"m88_bad"}, ctx=ctx,
                     is_current=1, score=99.0),
                item([pred[0], 4, 6], kinds={"m88_bad"}, ctx=ctx,
                     is_current=1, score=99.0),
            ])
            return result

        deps.augment = malformed_augment
        out, info, audit = J88.score_slot(turns, base, base[0]["predicate"],
                                          "actor", deps,
                                          J88.JointModel(model_data()))
        self.assertIsNotNone(out)
        self.assertEqual(out["span"], [0, 0, 2])
        self.assertGreaterEqual(audit["invalid_candidates_dropped"], 2)

    def test_original_and_restored_candidates_obey_link_geometry(self):
        turns = [{"speaker": "A", "text": "小明喜欢北京。"}]
        pred = [0, 2, 4]
        deps = fake_deps()
        deps.core.argument_geometry = core.argument_geometry
        model = J88.JointModel(model_data())
        for span in (pred, [0, 1, 3], [0, 3, 5], [0, 2, 3], [0, 4, 6]):
            for omitted in (False, True):
                with self.subTest(span=span, omitted=omitted):
                    deps.core.build_slot_candidates = lambda *a, **kw: [
                        item(span, kinds={"theme_post"}, ctx={}, is_current=1)]
                    deps.augment = lambda *a: [] if omitted else a[-1]
                    out, info, audit = J88.score_slot(turns, [], pred, "theme", deps, model)
                    if span in ([0, 2, 3], [0, 4, 6]):
                        self.assertEqual(out["span"], span)
                        self.assertEqual(audit["missing_originals_restored"], int(omitted))
                    else:
                        self.assertIsNone(out)
                        self.assertEqual(info["reason"], "no_candidates")
                        self.assertEqual(audit["missing_originals_restored"], 0)

    def test_joint_predicate_recovery_uses_augment_for_both_roles(self):
        turns = [{"speaker": "A", "text": "他喜欢这里。"}]
        deps = fake_deps()
        model = J88.JointModel(model_data(accept_bias=8.0, pred_bias=8.0))
        triples, audit = J88.process_dialogue(turns, [], deps, model)
        self.assertEqual(audit["recovered_predicates"], 1)
        self.assertEqual({t["role"] for t in triples}, {"actor", "theme"})
        self.assertEqual(len({tuple(t["predicate"]) for t in triples}), 1)
        aug_roles = [c["role"] for c in deps.calls if c["role"] in ("actor", "theme")]
        self.assertEqual(aug_roles, ["actor", "theme"])

    def test_utf16_spans_with_emoji_are_preserved(self):
        turns = [{"speaker": "A", "text": "😀小明喜欢北京"}]
        base = base_for(turns, turns[0]["text"], "喜欢", "小明", "北京")
        self.assertEqual(base[0]["predicate"], [0, 4, 6])
        real = J88.load_dependencies(ROOT, augment_override=lambda turns, base_rows, pred, role, cands: copy.deepcopy(cands))
        model = J88.JointModel(model_data(accept_bias=10.0))
        triples, _ = J88.process_dialogue(turns, base, real, model)
        actor = next(t for t in triples if t["role"] == "actor")
        theme = next(t for t in triples if t["role"] == "theme")
        self.assertEqual(actor["span"], [0, 2, 4])
        self.assertEqual(theme["span"], [0, 6, 8])
        for t in triples:
            self.assertLessEqual(t["span"][0], t["predicate"][0])

    def test_future_turn_cannot_supply_candidate_or_change_earlier_result(self):
        short = [{"speaker": "A", "text": "小明去了北京。"}]
        long = short + [
            {"speaker": "B", "text": "😀未来不同实体出现。"},
            {"speaker": "A", "text": "后来还有另一个地点。"},
        ]
        base = base_for(short, short[0]["text"], "去", "小明", "北京")
        calls = []

        def aug(turns, base_rows, pred, role, candidates):
            calls.append(role)
            out = copy.deepcopy(candidates)
            if len(turns) > 2 and pred[0] == 0:
                ctx = candidates[0]["ctx"]
                future = item([2, 0, 2], kinds={"base_slot"}, ctx=ctx, is_history=0,
                              score=1.0, m88_bind=99.0)
                future["cand"]["m88_confidence"] = 99.0
                out.append(future)
            return out

        deps = J88.load_dependencies(ROOT, augment_override=aug)
        model = J88.JointModel(model_data(accept_bias=10.0, m88_fallback=10.0))
        a, _ = J88.process_dialogue(short, base, deps, model)
        b, audit = J88.process_dialogue(long, base, deps, model)
        self.assertEqual([t for t in a if t["predicate"][0] == 0],
                         [t for t in b if t["predicate"][0] == 0])
        self.assertTrue(all(t["span"][0] <= t["predicate"][0] for t in b))
        self.assertGreaterEqual(audit["future_candidates_dropped"], 2)

    def test_attribution_source_factuality_lowers_non_asserted_confidence(self):
        factual = [{"speaker": "A", "text": "小王去了北京。"}]
        reported = [{"speaker": "A", "text": "据报道，小王去了北京。"}]
        bf = base_for(factual, factual[0]["text"], "去", "小王", "北京")
        br = base_for(reported, reported[0]["text"], "去", "小王", "北京")
        deps = J88.load_dependencies(ROOT, augment_override=lambda turns, base_rows, pred, role, cands: copy.deepcopy(cands))
        model = J88.JointModel(model_data(accept_bias=10.0, attr_add_reported=0.0,
                                         attr_factor_reported=0.65))
        tf, af = J88.process_dialogue(factual, bf, deps, model)
        tr, ar = J88.process_dialogue(reported, br, deps, model)
        self.assertTrue(tf and tr)
        cf = min(t["confidence"] for t in tf)
        cr = min(t["confidence"] for t in tr)
        self.assertLess(cr, cf)
        self.assertEqual(ar["attribution_by_predicate"][tuple(br[0]["predicate"])]["source"],
                         "reported_other")
        side = J88.sidecar_row(reported, tr, deps)
        self.assertIn("turns", side)
        self.assertIn("frames", side)
        self.assertTrue(any("attribution87" in frame for frame in side["frames"]))

    def test_missing_mention88_dependency_is_explicit(self):
        with tempfile.TemporaryDirectory() as td, self.assertRaises(J88.DependencyError) as ctx:
            J88.load_dependencies(td)
        self.assertIn("mention88", str(ctx.exception))

    def test_cli_refuses_overwrite_and_writes_schema(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            inp = td / "in.jsonl"
            base = td / "base.jsonl"
            out = td / "out.jsonl"
            side = td / "side.jsonl"
            turns = [{"speaker": "A", "text": "小明喜欢北京。"}]
            inp.write_text(json.dumps({"turns": turns}, ensure_ascii=False) + "\n", encoding="utf-8")
            b = base_for(turns, turns[0]["text"], "喜欢", "小明", "北京")
            base.write_text(json.dumps({"triples": b}, ensure_ascii=False) + "\n", encoding="utf-8")
            deps = fake_deps()
            model = J88.JointModel(model_data(accept_bias=8.0))
            n = J88.run_file(inp, base, out, side, deps=deps, model=model)
            self.assertEqual(n, 1)
            row = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(set(row), {"triples"})
            self.assertEqual({t["role"] for t in row["triples"]}, {"actor", "theme"})
            with self.assertRaises(FileExistsError):
                J88.run_file(inp, base, out, None, deps=deps, model=model)

    def test_missing_or_invalid_packaged_fit_never_substitutes_local_weights(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            joint = root / "joint88" / "model.json"
            link = root / "link87" / "model.json"
            fit = root / "artifacts/baselines_s90/fit88.json"
            with patch.object(J88, "HERE", joint.parent), patch.object(J88, "PROJECT_ROOT", root):
                self.assertEqual(J88._default_model_path(), fit)
                for path in (link, joint):
                    path.parent.mkdir()
                    path.write_text("{}", encoding="utf-8")
                    self.assertEqual(J88._default_model_path(), fit)
                    with self.assertRaisesRegex(ValueError, "bad joint88/link87 model data"):
                        J88.JointModel.load(path)
                    path.write_text(json.dumps(model_data()), encoding="utf-8")
                    with self.assertRaisesRegex(FileNotFoundError, r"fit88\.json"):
                        J88.process_dialogue([], [], deps=fake_deps())
                fit.parent.mkdir(parents=True)
                fit.write_text("{}", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "bad joint88/link87 model data"):
                    J88.process_dialogue([], [], deps=fake_deps())
                injected = J88.JointModel.load(joint)
                with patch.object(J88.JointModel, "load", side_effect=AssertionError):
                    triples, _ = J88.process_dialogue([], [], deps=fake_deps(), model=injected)
                self.assertEqual(triples, [])

    def test_real_mention88_synthetic_smoke(self):
        deps = J88.load_dependencies(ROOT)
        calls = []
        real_augment = deps.augment

        def counting_augment(turns, base_rows, pred, role, candidates):
            calls.append((tuple(pred), role, len(candidates)))
            return real_augment(turns, base_rows, pred, role, candidates)

        deps.augment = counting_augment
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            inp = td / "in.jsonl"
            base = td / "base.jsonl"
            out = td / "out.jsonl"
            side = td / "side.jsonl"
            turns = [{"speaker": "A", "text": "😀小王去了北京。"}]
            b = base_for(turns, turns[0]["text"], "去", "小王", "北京")
            inp.write_text(json.dumps({"turns": turns}, ensure_ascii=False) + "\n", encoding="utf-8")
            base.write_text(json.dumps({"triples": b}, ensure_ascii=False) + "\n", encoding="utf-8")
            n = J88.run_file(inp, base, out, side, deps=deps)
            self.assertEqual(n, 1)
            row = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(set(row), {"triples"})
            self.assertTrue(row["triples"])
            self.assertTrue(calls)
            direct, _ = J88.process_dialogue(turns, b)
            self.assertEqual(row["triples"], direct)
            side_row = json.loads(side.read_text(encoding="utf-8").splitlines()[0])
            self.assertIn("turns", side_row)
            self.assertTrue(any("attribution87" in f for f in side_row["frames"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
