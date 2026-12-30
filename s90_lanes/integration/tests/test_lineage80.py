"""Guarded ancestry is opt-in. All examples are local synthetic conversations."""
from copy import deepcopy
from hashlib import sha256
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.integration import association, personal_evidence, shadow
from s90_lanes.integration.report_journal import ReportSession
from .test_ancestor79 import OPTS, VERIFIED, journal, paths
from .test_report_session58 import run, withdrawal
from .test_views56 import messages, personal

GUARDED = dict(OPTS, ancestor_policy="guarded")


def evidence(out):
    return {r["source"]["id"]: r for r in out["consumer_views"]["core"]["personal_evidence"]}


def preview(rows, **opts):
    return run(rows, ReportSession(**(GUARDED | opts)))


class GuardedReplies(TestCase):
    def test_rejected_antecedent_removes_only_personal_claims(self):
        for root in ("我没去。", "如果我去了呢？", "她昨天去了车站。", "我计划去爬山。", "听说我去了。",
                     "我以为。", "“我醒了。”", "好。", "嗯。", "我读了它。"):
            with self.subTest(root=root):
                rows = journal(root, "好。", "嗯。")
                original = deepcopy(rows)
                old = run(rows, ReportSession(**VERIFIED))
                with patch.object(association, "_admit", wraps=association._admit) as admit, \
                        patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decode:
                    out = preview(rows)
                self.assertEqual((admit.call_count, decode.call_count), (len(rows), len(rows)))
                self.assertEqual(out["consumer_version"], "report-continuity/12")
                self.assertEqual(rows, original)
                for name in ("sources", "report_links", "engine_version"):
                    self.assertEqual(old[name], out[name])
                self.assertEqual(old["pas"]["current"], out["pas"]["current"])
                views = out["consumer_views"]
                for kind in ("core", "attention", "emotion"):
                    self.assertEqual(old["consumer_views"][kind]["events"], views[kind]["events"])
                self.assertNotIn("3", evidence(out))
                self.assertNotIn([3, 1, 2], personal(out))
                self.assertIn("4", evidence(out))
                self.assertFalse(any(arm["context"] for arm in paths(out)))
                for r in views["core"]["review"]:
                    self.assertEqual("outside_life" in r["reasons"], r["predicate"] not in personal(out))
                    if r["predicate"] == [3, 1, 2] and "3" in evidence(old):
                        self.assertIn("unverified_ancestor", r["reasons"])

    def test_transparent_replies_never_become_material_or_evidence(self):
        for root in ("我喝了水。", "我醒了。", "🍁我去了重庆。"):
            rows = journal(root, "好。", "嗯。", "好的！")
            out = preview(rows)
            self.assertEqual(set(evidence(out)), {"0", "4", "5"})
            self.assertEqual(evidence(out)["4"]["dependencies"], out["sources"][:4])
            for arm in paths(out):
                self.assertEqual(arm["context"], [dict(turn=4, text=rows[4]["text"])])
            with self.assertRaises(TypeError):
                evidence(out)["4"]["dependencies"].clear()
        for via in ("好？", "嗯？", "好像。", "不好。", "好。她也去了。", "“好。”", "我想。"):
            with self.subTest(via=via):
                self.assertNotIn("2", evidence(preview(journal("我醒了。", via))))

    def test_independent_branches_with_hidden_host_positions(self):
        rows = messages("我没来。", "我醒了。", "他走了。", "我很失望。")
        rows[2]["speaker"] = "B"
        for parent in ("0", "1"):
            rows[3]["reply_to"] = [parent, 1]
            out = preview(rows, budget_utf16=0)
            self.assertIsNone(out["sources"][2])
            if parent == "1":
                self.assertEqual(evidence(out)["3"]["dependencies"], [out["sources"][1]])
                self.assertEqual(personal(out, "emotion"), [[3, 2, 4]])
            else:
                self.assertNotIn("3", evidence(out))
                self.assertFalse(personal(out, "emotion"))
            events = out["consumer_views"]["emotion"]["events"]
            self.assertEqual([e["predicate"][0] for e in events], [3])
            self.assertFalse(any(arm["context"] for arm in paths(out)))

        # A later uncertain feeling must stay uncertain even on the safe branch.
        rows.append(dict(rows[3], id="4", text="我很高兴。"))
        late = preview(rows)
        self.assertNotIn("4", evidence(late))
        self.assertIn("unconfirmed_claim", late["consumer_views"]["core"]["review"][-1]["reasons"])

    def test_historical_roles_need_a_witness_on_the_named_branch(self):
        # Isolate role provenance independently of the choice made by the ranker.
        rows = messages("我买了咖啡。", "我买了果汁。", "嗯。", "我喝了咖啡。")
        rows[2]["reply_to"] = ["0", 1]
        rows[3]["reply_to"] = ["2", 1]
        original = shadow._host_coordinates
        for origin, veto in ((0, None), (1, "unrelated_argument_source"), (2, "unverified_argument_source")):
            def project(views, positions):
                mapped = original(views, positions)
                if len(positions) == 4:
                    for section in ("core", "life"):
                        event = next(e for e in mapped[section]["events"] if e["predicate"][0] == 3)
                        arg = next(a for a in event["arguments"] if a["role"] == "theme")
                        arg["span"] = [origin, 3, 5] if origin < 2 else [2, 0, 1]
                return mapped

            with patch.object(shadow, "_host_coordinates", side_effect=project):
                out = preview(rows)
            decision, = (d for d in out["consumer_views"]["core"]["review"] if d["predicate"][0] == 3)
            self.assertEqual(decision["reasons"], [veto, "outside_life"] if veto else [])
            self.assertEqual("3" in evidence(out), veto is None)

    def test_restore_rechecks_versions_and_rejects_policy_switch(self):
        rows = journal("我醒了。", "嗯。")
        for source, wrong in ((GUARDED, VERIFIED), (VERIFIED, GUARDED), (GUARDED, OPTS)):
            live = ReportSession(**source)
            run(rows[:-1], live)
            blob = live.checkpoint()
            opts = dict(checkpoint=blob, expected_sha256=sha256(blob).hexdigest())
            with patch.object(shadow, "analyze_dialogue", side_effect=AssertionError):
                with self.assertRaises(ContractError):
                    ReportSession.restore(rows[:-1], **opts, **wrong)
                resumed = ReportSession.restore(rows[:-1], **opts, **source)
            changed = [*rows[:-1], withdrawal("0")]
            self.assertIsNone(resumed.begin(changed))
            final = resumed.begin([*changed, rows[-1]], compare=True)
            self.assertEqual(set(evidence(final)), {"3"})
            self.assertFalse(any(arm["context"] for arm in paths(final)))
        with self.assertRaises(ContractError):
            ReportSession(**dict(GUARDED, modal_policy="qualified"))

    def test_denied_current_and_grant_expiry_during_guard(self):
        rows = journal("我醒了。")
        rows[-1]["allow_context"] = False
        out = preview(rows)
        self.assertNotIn("2", evidence(out))
        self.assertNotIn([2, 1, 2], personal(out))
        self.assertEqual(out["pas"]["current"]["text"], rows[-1]["text"])
        self.assertFalse(any(arm["context"] for arm in paths(out)))
        rows = journal("我醒了。")
        rows[0]["expires_at"] = 12
        real = personal_evidence.guard_lineage
        with patch.object(association, "monotonic", return_value=11) as clock:
            def expire(*args):
                clock.return_value = 12
                return real(*args)

            session = ReportSession(**GUARDED)
            run(rows[:-1], session)
            with patch.object(personal_evidence, "guard_lineage", side_effect=expire):
                out = session.begin(rows, compare=True)
            self.assertFalse(out["authorized"])
            self.assertEqual(out["errors"]["context"], "expired")
            self.assertFalse(any(arm["context"] for arm in paths(out)))
            self.assertFalse(any(out["sources"]) or personal(out) or evidence(out))
