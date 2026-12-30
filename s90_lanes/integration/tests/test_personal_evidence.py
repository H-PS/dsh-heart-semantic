"""Public development controls. These exercise only the disposable read-only view."""
from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.affect.session import LivingSession
from s90_lanes.integration import association, personal_evidence, shadow, views56
from .test_views56 import messages

OPTIONS = dict(scope="local", self_speaker="A", modal_policy="evidence")


def build(rows):
    return views56.build_journal(rows, compare=True, **OPTIONS)


def core(out):
    return out["consumer_views"]["core"]


def by_source(out):
    return {e["source"]["id"]: e for e in core(out)["personal_evidence"]}


class PersonalEvidence(TestCase):
    def test_single_inference_stable_holes_explicit_sources_and_legacy_parity(self):
        rows = messages("我喝了咖啡。", "我害怕了。", "🧊 我买了手机。", "我又买了手机。")
        rows[1]["speaker"] = "B"
        rows[2]["reply_to"] = ["0", 1]
        rows[3]["reply_to"] = ["2", 1]
        before = deepcopy(rows)
        with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decoder:
            out = build(rows)
        decoder.assert_called_once()
        self.assertEqual(before, rows)
        self.assertEqual(out["consumer_version"], "report-continuity/8")
        self.assertIsNone(out["sources"][1])
        admitted = by_source(out)
        self.assertEqual(admitted["2"]["predicate"], [2, 4, 5])
        self.assertEqual(admitted["3"]["dependencies"], [out["sources"][i] for i in (0, 2)])
        for arg in admitted["2"]["arguments"]:
            self.assertEqual(arg["source"], out["sources"][2])
        with self.assertRaises(TypeError):
            admitted["2"]["source"]["version"] = 7
        legacy = views56.build_journal(rows, compare=True, **dict(OPTIONS, modal_policy="passage"))
        payload = json.loads(json.dumps(out))
        payload["consumer_version"] = legacy["consumer_version"]
        for k in ("review", "personal_evidence"):
            del core(payload)[k]
        self.assertEqual(payload, legacy)

    def test_withhold_replies_even_without_a_decoded_parent_and_keep_sibling(self):
        rows = messages("我买了咖啡。", "嗯。", "我喝了咖啡。", "这件事我不确定。", "我买了水果。")
        for i, parent in ((1, 0), (2, 1), (3, 0)):
            rows[i]["reply_to"] = [str(parent), 1]
        session = views56.ReportSession(**OPTIONS)
        snapshots = [session.begin(rows[:i], compare=True) for i in range(1, 6)]
        self.assertIn("2", by_source(snapshots[2]))
        self.assertNotIn("2", by_source(snapshots[3]))
        current = snapshots[-1]
        self.assertIn("4", by_source(current))
        self.assertEqual(current, build(rows))
        self.assertTrue(any(e["memory_eligible"] and e["predicate"][0] == 2 for e in core(current)["events"]))
        reasons = {e["predicate"][0]: e["reasons"] for e in core(current)["review"]}
        self.assertIn("restricted_span", reasons[0])
        self.assertIn("restricted_reply", reasons[2])
        self.assertNotIn("restricted_span", reasons[2])

    def test_current_text_permission_does_not_grant_context(self):
        rows = messages("我喝了咖啡。")
        rows[0]["allow_context"] = False
        out = build(rows)
        self.assertTrue(out["authorized"])
        self.assertEqual(out["pas"]["current"]["text"], rows[-1]["text"])
        self.assertFalse(by_source(out))
        self.assertIn("context_denied", core(out)["review"][0]["reasons"])

    def test_cross_turn_argument_exact_version_and_hidden_or_quoted_object(self):
        rows = messages("我买了咖啡。", "我喝了咖啡。")
        out = build(rows)
        event = json.loads(json.dumps(core(out)["events"][-1]))
        arg = next(a for a in event["arguments"] if a["role"] == "theme")
        arg["span"] = [0, 3, 5]
        views = dict(core=dict(events=[event]), life=dict(events=[event]))
        refs = json.loads(json.dumps(out["sources"]))

        def audit(links=()):
            return personal_evidence.review(views, rows, refs, links, "A")

        record, = audit()["personal_evidence"]
        self.assertEqual(record["source"], refs[1])
        self.assertEqual(next(a for a in record["arguments"] if a["role"] == "theme")["source"], refs[0])
        self.assertFalse(audit([dict(content=[0, 4, 5])])["personal_evidence"])
        self.assertTrue(audit([dict(content=[0, 5, 6])])["personal_evidence"])
        rows[0]["text"] = "这是“咖啡”。"
        self.assertIn("local_report", audit()["review"][0]["reasons"])
        original = refs[0]
        for ref in (dict(original, id="1"), dict(original, version=True), dict(original, version=2),
                    dict(original, speaker="B"), None):
            refs[0] = ref
            with self.assertRaises(ContractError):
                audit()

    def test_mixed_clause_in_living_and_expiry_during_review(self):
        rows = messages("我猜想：", "我喝了咖啡。我买了手机。")
        live = LivingSession(**OPTIONS, agent="helper", zone="UTC")
        live.begin(rows[:1], activities=[], now_utc=1900000000)
        out = live.begin(rows, activities=[], now_utc=1900000001)
        self.assertEqual([e["predicate"] for e in core(out)["personal_evidence"]], [[1, 7, 8]])
        self.assertEqual(out["pas"]["current"]["text"], rows[-1]["text"])
        rows[0]["expires_at"] = 12
        actual = personal_evidence.review
        now = 11

        def expire(*args):
            nonlocal now
            result = actual(*args)
            self.assertTrue(result["personal_evidence"])
            now = 12
            return result

        with patch.object(association, "monotonic", side_effect=lambda: now), \
                patch.object(personal_evidence, "review", side_effect=expire):
            denied = build(rows)
        self.assertFalse(denied["authorized"] or denied["healthy"] or any(denied["sources"]))
        self.assertEqual(core(denied), dict(events=[], review=[], personal_evidence=[]))
        self.assertFalse(denied["report_links"] or denied["pas"]["context"])

    def test_recheck_host_geometry_and_identity_after_coordinate_projection(self):
        rows = messages("🧊 我买了手机。")
        out = build(rows)
        refs = out["sources"]
        original = next(e for e in core(out)["events"] if e["predicate"] == [0, 4, 5])

        def audit(event, life=None, links=()):
            payload = dict(core=dict(events=[event]), life=dict(events=[event] if life is None else life))
            return personal_evidence.review(payload, rows, refs, links, "A")

        for span in ([0, 1, 2], [0, 3, 200], [False, 3, 4], [0, -1, 4], [0, 3, 3]):
            with self.subTest(span=span):
                with self.assertRaises(ContractError):
                    audit(dict(original, predicate=span))
                with self.assertRaises(ContractError):
                    audit(dict(original, arguments=[dict(original["arguments"][0], span=span)]))
                with self.assertRaises(ContractError):
                    audit(original, links=[dict(content=span)])
        for amendment in (dict(speaker="B"), dict(quoted=True), dict(negated=True), dict(span=[0, 6, 8])):
            arguments = [dict(a, **amendment) if a["role"] == "actor" else a for a in original["arguments"]]
            self.assertFalse(audit(dict(original, arguments=arguments))["personal_evidence"])
        self.assertFalse(audit(dict(original, speaker="B"))["personal_evidence"])
        with self.assertRaises(ContractError):
            audit(original, life=[original, original])
        with self.assertRaises(ContractError):
            audit(original, life=[dict(original, arguments=[])])
        with self.assertRaises(ContractError):
            audit(original, life=[dict(original, predicate=[0, 3, 4])])

    def test_do_not_read_hidden_text_or_accept_two_versions_of_one_message(self):
        rows = messages("我喝了咖啡。", "我买了手机。")
        views = dict(life=dict(events=[]), core=dict(events=[]))
        refs = [association._source(row) for row in rows]
        rows[0] = dict(id="0", version=1)
        self.assertEqual(personal_evidence.review(views, rows, [None, refs[1]], [], "A")["review"], [])
        with self.assertRaises(ContractError):
            personal_evidence.review(views, rows, [None, refs[1]], [dict(content=[0, 0, 1])], "A")
        rows[0] = dict(rows[1], version=1)
        rows[1]["version"] = 2
        with self.assertRaises(ContractError):
            personal_evidence.review(views, rows, [association._source(r) for r in rows], [], "A")
