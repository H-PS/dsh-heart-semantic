"""Exercise reply ancestry and separate assistant receipts through the living PAS."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError, utf16_length
from s90_lanes.integration import shadow
from .test_api import observed, phase, turn
from .test_session import project, session


def chain(root, text="我喝了酸奶。"):
    rows = [turn(str(i), value, allow_context=True)
            for i, value in enumerate((root, "嗯。", text, "我买了酸奶。"))]
    for index in (1, 2):
        rows[index]["reply_to"] = [str(index - 1), 1]
    return rows


def replay(rows, mode, budget=256):
    live = session(modal_policy="clausal", ancestor_policy=mode, budget_utf16=budget)
    for end in range(1, len(rows)):
        project(live, rows[:end], [])
    return live, project(live, rows, [observed()])


def turns(out, view, field):
    return {event["predicate"][0] for event in out["consumer_views"][view][field]}


class LivingAncestry(TestCase):
    def test_three_policies_share_diagnostics_but_not_unverified_personal_replies(self):
        for root in ("我没去。", "我计划去爬山。", "“我醒了。”", "她昨天去了车站。", "我醒了。"):
            with self.subTest(root=root):
                rows = chain(root, "我很失望。")
                copy = deepcopy(rows)
                with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decode:
                    baseline, verified, guarded = [replay(rows, mode)[1] for mode in ("off", "verified", "guarded")]
                self.assertEqual(rows, copy)
                self.assertEqual(decode.call_count, 3 * len(rows))
                for version, out in enumerate((baseline, verified, guarded), 10):
                    self.assertEqual(out["consumer_version"], f"report-continuity/{version}")
                    self.assertEqual(out["pas"]["current"]["text"], rows[-1]["text"])
                    self.assertEqual(out["pas"]["living"]["source"]["agent"], "voice")
                    self.assertEqual(out["pas"]["living"], baseline["pas"]["living"])
                    self.assertEqual(out["consumer_views"]["core"]["events"],
                                     baseline["consumer_views"]["core"]["events"])
                    self.assertIn(3, turns(out, "core", "personal_evidence"))
                    for section, field in (("core", "personal_evidence"), ("life", "events"),
                                           ("emotion", "self_reports")):
                        self.assertEqual(2 in turns(out, section, field), version < 12 or root == "我醒了。")

    def test_material_and_living_pair_share_budget_without_partial_use(self):
        rows = chain("我喝了水。")
        item = observed()
        history = utf16_length(rows[2]["text"])
        cost = sum(utf16_length(item[k]) for k in ("life", "mood"))
        for budget in (history + cost - 1, history + cost):
            live, out = replay(rows, "guarded", budget)
            pas = out["pas"]
            self.assertEqual(pas["context"], [dict(turn=2, text=rows[2]["text"])])
            self.assertEqual(bool(pas["living"]), budget == history + cost)
            self.assertEqual(pas["used_utf16"], history + (cost if pas["living"] else 0))
            self.assertIsNone(project(live, rows, [item]))
            later = project(live, [*rows, turn("next", "晚安。", allow_context=True)], [item])
            self.assertEqual(bool(later["pas"]["living"]), not pas["living"])

    def test_independent_revocations_and_rejected_policy(self):
        for kwargs in (dict(ancestor_policy="guarded"), dict(modal_policy="clausal", ancestor_policy=True)):
            with self.assertRaises(ContractError):
                session(**kwargs)
        rows = chain("我醒了。")
        live, out = replay(rows, "guarded")
        self.assertEqual(out["pas"]["context"][0]["turn"], 2)
        current = [observed(), phase("withdrawn", 2)]
        rows.append(dict(scope="thread", speaker="user", id="0", version=2, withdrawn=True))
        self.assertIsNone(project(live, rows, current))
        rows.append(turn("next", "我喜欢酸奶。", allow_context=True))
        with self.assertRaises(ContractError):
            project(live, rows, current[:1])
        resumed = project(live, rows, current)
        self.assertFalse(any(s and s["id"] in ("0", "1", "2") for s in resumed["sources"]))
        self.assertIsNone(resumed["pas"]["living"])
        self.assertNotIn(rows[2]["text"], [m["text"] for m in resumed["pas"]["context"]])
