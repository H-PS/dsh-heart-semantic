"""Edit removal must not revive old personal claims or retarget another version."""
from hashlib import sha256
import json
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.affect.session import LivingSession
from s90_lanes.integration import association, shadow
from s90_lanes.integration.report_journal import ReportSession
from .test_ancestor79 import paths
from .test_lineage80 import GUARDED, evidence
from .test_report_session58 import run, withdrawal
from .test_views56 import messages, personal

OPTS = dict(GUARDED, ancestor_policy="revision")


def preview(rows):
    return run(rows, ReportSession(**OPTS))


def resume(rows, checkpoint, opts=OPTS):
    return ReportSession.restore(rows, checkpoint=checkpoint,
                                 expected_sha256=sha256(checkpoint).hexdigest(), **opts)


class RevisionAdmission(TestCase):
    def test_versioned_utf16_predicate_and_stale_controller_after_recovery(self):
        rows = messages("🧊我订了咖啡。", "我取消咖啡。", "我喝了咖啡。")
        live = ReportSession(**OPTS)
        before = run(rows[:2], live)
        self.assertEqual(before["consumer_version"], "report-continuity/13")
        self.assertEqual(before["report_links"], [
            dict(reason="semantic_cancel", origin=[1, 0, 6], content=[0, 3, 4])])
        self.assertEqual(live.begin([*rows[:2], rows[0]], compare=True), before)
        checkpoint = live.checkpoint()
        self.assertNotIn("咖啡", str(json.loads(checkpoint)))
        with patch.object(shadow, "analyze_dialogue", side_effect=AssertionError):
            with self.assertRaises(ContractError):
                resume(rows[:2], checkpoint, GUARDED)
            restored = resume(rows[:2], checkpoint)
            changed = [*rows[:2], withdrawal("1")]
            self.assertIsNone(restored.begin(changed))
            restored = resume(changed, restored.checkpoint())
        with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decode:
            out = restored.begin(changed + [rows[-1]], compare=True)
            decode.assert_called_once()
        self.assertEqual(out["report_links"], [
            dict(reason="prior_restriction", origin=None, content=[0, 3, 4])])
        self.assertEqual(set(evidence(out)), {"2"})
        self.assertTrue(any(e["predicate"] == [0, 3, 4] for e in out["consumer_views"]["core"]["events"]))
        self.assertFalse(any(branch["context"] for branch in paths(out)))
        self.assertEqual(out["pas"]["current"]["text"], rows[-1]["text"])
        self.assertNotIn(rows[1]["text"], str(out))

    def test_new_target_version_is_independent_of_retired_predicate(self):
        old, edit, query = messages("我订了咖啡。", "我撤回上一句。", "我喝了咖啡。")
        rows = [old, edit, withdrawal("1"), dict(old, version=2), query]
        out = preview(rows)
        self.assertEqual(out["report_links"], [])
        self.assertEqual(evidence(out)["0"]["source"]["version"], 2)
        for branch in paths(out):
            self.assertEqual(branch["context"], [dict(turn=0, text=old["text"])])

    def test_multiple_clauses_are_reviewed_separately_but_no_whole_material(self):
        old, edit, query = messages("我买了咖啡。我订了红茶。", "我取消咖啡。", "我喝了红茶。")
        out = preview([old, edit, dict(edit, version=2, text="嗯。"), query])
        self.assertEqual(out["report_links"], [
            dict(reason="prior_restriction", origin=None, content=[0, 1, 2])])
        self.assertIn([0, 7, 8], personal(out))
        self.assertNotIn([0, 1, 2], personal(out))
        self.assertEqual(evidence(out)["0"]["predicate"], [0, 7, 8])
        self.assertFalse(any(branch["context"] for branch in paths(out)))

    def test_revision_ancestry_stays_held_across_expiry_but_not_sibling(self):
        rows = messages("我订了咖啡。", "我说错了，我买了茶叶。", "嗯。",
                        "我买了咖啡。", "我带了咖啡。", "我喝了咖啡。")
        rows[1]["expires_at"] = 10
        rows[2]["reply_to"] = ["0", 1]
        rows[3]["reply_to"] = ["2", 1]
        with patch.object(association, "monotonic", return_value=9) as clock:
            live = ReportSession(**OPTS)
            prior = run(rows[:2], live)
            self.assertIn("1", evidence(prior))
            self.assertEqual(prior["report_links"][0]["reason"], "semantic_correction")
            clock.return_value = 10
            for i in range(3, len(rows) + 1):
                out = live.begin(rows[:i], compare=True)
        self.assertIsNone(out["sources"][1])
        self.assertEqual(set(evidence(out)), {"4", "5"})
        self.assertIn("restricted_reply", next(
            r["reasons"] for r in out["consumer_views"]["core"]["review"] if r["predicate"][0] == 3))
        for branch in paths(out):
            self.assertEqual(branch["context"], [dict(turn=4, text=rows[4]["text"])])

    def test_quoted_uncertain_or_mistargeted_edits_are_not_persisted(self):
        for marker in ("我没有取消咖啡。", "如果取消咖啡，我会告诉你。", "她说：“我取消咖啡。”", "我取消咖啡吗？"):
            with self.subTest(marker=marker):
                old, edit, query = messages("我订了咖啡。", marker, "我喝了咖啡。")
                out = preview([old, edit, withdrawal("1"), query])
                self.assertIn("0", evidence(out))
                self.assertFalse(out["report_links"])
        old, middle, cue, query = messages("我订了咖啡。", "我读了画报。", "我取消咖啡。", "我喝了咖啡。")
        for mid, ctrl in ((dict(middle, text="她说："), cue), (middle, dict(cue, reply_to=["1", 1])),
                          (dict(middle, speaker="peer"), dict(cue, text="我撤回上一句。"))):
            with self.subTest(mid=mid["speaker"], marker=ctrl["text"]):
                out = preview([old, mid, ctrl, withdrawal("2"), query])
                self.assertIn("0", evidence(out))
                self.assertFalse(out["report_links"])
        # Explicit object evidence may cross an unrelated visible message.
        out = preview([old, middle, cue, withdrawal("2"), query])
        self.assertNotIn("0", evidence(out))
        self.assertIn("1", evidence(out))

    def test_earlier_ambiguous_edit_cannot_gain_confirmation_from_later_deletion(self):
        rows = messages("我订了咖啡。", "我买了咖啡。", "我取消咖啡。", "我喝了咖啡。")
        live = ReportSession(**OPTS)
        self.assertFalse(run(rows[:3], live)["report_links"])
        prefix = [*rows[:3], withdrawal("1")]
        self.assertIsNone(live.begin(prefix))
        self.assertFalse(live.begin(prefix + [rows[3]])["report_links"])
        change = prefix + [rows[3], withdrawal("2"), dict(rows[3], id="4")]
        self.assertIsNone(live.begin(change[:-1]))
        self.assertIn("0", evidence(live.begin(change)))

    def test_living_session_retains_emotional_veto_and_preserves_diagnostics(self):
        old, edit, query = messages("我很失望。", "我撤回上一句。", "我喝了咖啡。")
        rows = [old, edit, withdrawal("1"), query]
        live = LivingSession(**OPTS, agent="helper", zone="UTC")
        for i in range(1, len(rows) + 1):
            out = live.begin(rows[:i], activities=[], now_utc=1900000000 + i)
            if i == 1:
                self.assertEqual(personal(out, "emotion"), [[0, 2, 4]])
        self.assertNotIn("0", evidence(out))
        self.assertFalse(personal(out, "emotion"))
        self.assertIn([0, 2, 4], [e["predicate"] for e in out["consumer_views"]["emotion"]["events"]])
        self.assertEqual(out["pas"]["current"]["text"], query["text"])

    def test_pinned_invalid_edit_geometry_or_version_is_rejected(self):
        rows = messages("🧊我订了咖啡。", "我撤回上一句。")
        live = ReportSession(**OPTS)
        run(rows, live)
        state = json.loads(live.checkpoint())
        edge, = state["edges"]
        for change in (dict(origin=None), dict(origin=[0, 3, 4]), dict(content=[0, 1, 4])):
            mutated = dict(state, edges=[dict(edge, **change)])
            data = json.dumps(mutated, sort_keys=True, separators=(",", ":")).encode()
            with self.assertRaises(ContractError):
                resume(rows, data)
        with self.assertRaises(ContractError):
            ReportSession(**dict(OPTS, modal_policy="qualified"))
