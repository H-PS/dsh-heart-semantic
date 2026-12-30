import json
import unittest
from scripts.audit_retirement89 import PROTOCOL, locate, project, scenarios, summarize


class RetirementAudit(unittest.TestCase):
    def test_pairing(self):
        cases = list(scenarios())
        self.assertEqual(48, len(cases))
        self.assertEqual(48, len({(x["group"], x["change"], x["action"], x["renew"]) for x in cases}))
        self.assertEqual(4, sum(x["rows"][1]["speaker"] == "B" for x in cases))
        self.assertEqual([3, 4], locate("🪁我买了风筝。", "买"))

    def test_wrong_version_and_wrong_geometry(self):
        rows = next(scenarios())["rows"][:1]
        views = {"core": {"personal_evidence": [
            {"predicate": [0, 1, 2], "source": {"id": "start", "version": 2}}]},
            "life": {"events": [{"predicate": [0, 1, 3]}]}}
        self.assertEqual([0, 0], project({"consumer_views": views, "sources": [dict(id="start", version=1, speaker="A")]}, rows, "买"))
        self.assertIsNone(project(None, rows, "买"))

    def test_renewal_uses_the_live_slot_not_the_delivery_number(self):
        for change, slot in (("withdraw", 0), ("amend", 1)):
            case = next(c for c in scenarios() if c["renew"] and c["change"] == change
                        and c["group"] == "身份" and c["action"] == "keep")
            rows = case["rows"]
            source = dict(id="start", version=2, speaker="A")
            span = [slot, 1, 2]
            views = dict(core=dict(personal_evidence=[dict(predicate=span, source=source)]),
                         life=dict(events=[dict(predicate=span)]))
            out = dict(consumer_views=views, sources=[None] * slot + [source, dict(id="end")])
            self.assertEqual(project(out, rows, "买"), [1, 1])
            out["sources"][slot] = dict(source, version=1)
            with self.assertRaisesRegex(ValueError, "coordinates"):
                project(out, rows, "买")

    def test_no_inference_from_missing_observations(self):
        frame = [[1, 1], [1, 1]]
        row = dict(action="retire", renew=False, checks={}, companion_path=[])
        records = [dict(row, target_path=[frame, during, frame])
                   for during in ([None, None], [[0, 0], [0, 0]], frame)]
        counts = summarize(records)
        self.assertEqual(1, counts["old_retire_living_life_revival"])
        self.assertEqual(1, counts["old_retire_report_evidence_continuous"])
        self.assertEqual(3, counts["old_retire_report_evidence_final"])

    def test_archived_totals(self):
        data = json.loads(PROTOCOL.with_name("RETIREMENT89-results.json").read_text())
        for arm in data["arms"].values():
            self.assertEqual(48, len(arm["records"]))
            self.assertEqual(arm["totals"], summarize(arm["records"]))
            self.assertEqual(216, arm["totals"]["checkpoint_checks"])
            self.assertEqual(384, arm["totals"]["tail_checks"])


if __name__ == "__main__":
    unittest.main()
