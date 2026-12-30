"""Host-independent consumer contract and real facade smoke checks."""
import json
import subprocess
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.integration import shadow


def message(key, text=None, **kw):
    value = dict(scope="one", id=key, speaker="user", version=1)
    if text is not None:
        value["text"] = text
    value.update(kw)
    return value


def preview(rows, **kw):
    return shadow.build_shadow(rows, scope="one", self_speaker="user", **kw)


class ShadowTests(unittest.TestCase):
    def setUp(self):
        self.first = message("a", "我买了咖啡。", allow_context=True)
        self.last = message("b", " 🎈我喜欢咖啡。\n")

    def test_real_facade_once_and_views_frozen(self):
        rows = [self.first, self.last]
        saved = deepcopy(rows)
        for mode in ("baseline", "candidate"):
            with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as run:
                result = preview(rows, mode=mode, budget_utf16=0)
            run.assert_called_once()
            self.assertTrue(result["healthy"])
            self.assertEqual(result["pas"]["current"]["text"], self.last["text"])
            self.assertEqual(result["pas"]["context"], [])
            self.assertEqual(result["association"], [])
            self.assertEqual(set(result["consumer_views"]), {"core", "emotion", "attention", "life"})
            self.assertEqual(rows, saved)
            with self.assertRaises(TypeError):
                result["pas"]["current"]["text"] = "changed"
            with self.assertRaises(TypeError):
                result["consumer_views"]["core"]["events"].clear()
            self.assertEqual(json.loads(json.dumps(result)), result)

    def test_real_candidate_authorized_budget_and_utf16(self):
        rows = [self.first, self.last]
        fit = preview(rows, mode="candidate", budget_utf16=6)
        self.assertEqual(fit["pas"]["context"], [dict(turn=0, text=self.first["text"])])
        self.assertEqual(fit["pas"]["used_utf16"], 6)
        self.assertEqual(fit["association"][0]["now"], [1, 6, 8])
        self.assertEqual(fit["association"][0]["earlier"], [0, 3, 5])
        self.assertFalse(preview(rows, mode="candidate", budget_utf16=5)["association"])
        self.assertFalse(preview(rows)["association"])

    def test_authority_and_subject_cannot_be_inferred_from_text(self):
        for update in (dict(allow_context=False), dict(speaker="peer"), dict(text="他买了咖啡。"),
                       dict(text="我没买咖啡。"), dict(text="她说“我买了咖啡。”")):
            with self.subTest(update=update):
                out = preview([dict(self.first, **update), self.last], mode="candidate")
                self.assertFalse(out["pas"]["context"])
                self.assertFalse(out["association"])

    def test_invalid_dependent_chain_never_reaches_decoder(self):
        one = message("x", "第一条。", reply_to=["a", 1])
        two = message("y", "第二条。", reply_to=["x", 1])
        for update in (message("a", "修订。", version=2, allow_context=True), message("a", "修订。", version=2),
                       message("a", version=2, withdrawn=True)):
            with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as run:
                out = preview([self.first, one, two, update, self.first, self.last])
            selected = run.call_args.args[0]
            self.assertEqual([r["text"] for r in selected],
                             (["修订。"] if update.get("allow_context") else []) + [self.last["text"]])
            self.assertEqual(out["sources"][-1]["id"], "b")
            self.assertNotIn("咖啡。", "".join(r["text"] for r in selected[:-1]))

    def test_reject_conflicts_gaps_and_terminal_withdrawal(self):
        withdrawal = message("a", version=2, withdrawn=True)
        for bad in ([dict(self.first, text="冲突")], [dict(self.first, version=3)],
                    [dict(self.first, version=2, speaker="peer")], [dict(self.last, scope="two")],
                    [dict(self.last, reply_to=["a", True])], [dict(self.last, version=True)],
                    [dict(self.last, allow_context=1)], [withdrawal],
                    [withdrawal, dict(self.first, version=3)]):
            with self.subTest(case=bad), patch.object(shadow, "analyze_dialogue") as run:
                with self.assertRaises(ContractError):
                    preview([self.first, *bad])
                run.assert_not_called()

    def test_redelivery_does_not_bypass_boolean_and_version_checks(self):
        reply = dict(self.last, reply_to=["a", 1])
        for bad in (dict(self.first, allow_context=1), dict(reply, reply_to=["a", True])):
            with self.assertRaises(ContractError):
                preview([self.first, reply, bad])
        self.assertEqual(preview([self.first, reply, reply]), preview([self.first, reply]))

    def test_focus_and_history_are_bounded(self):
        rows = [message(str(i), "嗯。") for i in range(60)] + [self.last]
        out = preview(rows)
        self.assertEqual(len(out["sources"]), 50)
        self.assertEqual(out["sources"][0]["id"], "11")
        self.assertTrue(all(p[0] == 49 for p in out["pco"]["pending"]))
        for budget in (-1, True, 4097):
            with self.assertRaises(ContractError):
                preview(rows, budget_utf16=budget)
        with self.assertRaises(ContractError):
            preview(rows * 5)

    def test_same_text_deduplicated_and_three_whole_materials_maximum(self):
        history = [dict(self.first, text=value) for value in ("新", "🎈", "乙", "丙", "丁", "丁")]
        turns = [*history, self.last]
        themes = {i: {"咖啡": [i, 0, 2]} for i in range(len(turns))}
        links, materials, units = shadow._materials(turns, themes, 10)
        self.assertEqual([m["text"] for m in materials], ["丁", "丙", "乙"])
        self.assertEqual(len(links), 3)
        self.assertEqual(units, 3)
        reduced = [history[1], self.last]
        self.assertFalse(shadow._materials(reduced, themes, 1)[1])

    def test_fallback_cannot_seed_history_or_focus(self):
        with patch("s90_lanes.joint.api.decode", side_effect=ValueError):
            out = preview([self.first, self.last], mode="candidate")
        self.assertFalse(out["healthy"])
        self.assertEqual(out["selected"], "s90_integrated")
        self.assertFalse(out["pco"]["pending"])
        self.assertFalse(out["pas"]["context"])
        self.assertEqual(out["pas"]["current"]["text"], self.last["text"])

    def test_demo_direct_entrypoint(self):
        entry = Path(__file__).resolve().parents[3] / "examples" / "consumer_views_demo.py"
        out = json.loads(subprocess.check_output([sys.executable, "-B", str(entry)], cwd=entry.parent))
        self.assertTrue(out["healthy"])
        self.assertEqual(out["selected"], "s90_integrated")
        self.assertEqual(out["sources"][0]["version"], 2)
        self.assertFalse(out["life"])
        self.assertEqual(out["pas"]["current"]["text"], self.last["text"])
