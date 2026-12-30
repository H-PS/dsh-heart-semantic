from collections import defaultdict
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError


class DirectionTests(TestCase):
    def test_sequence_is_not_a_dependency(self):
        from scripts import audit_self_origin_direction as audit
        report = audit.measure()
        self.assertEqual(report["paired_errors"], {
            "parent": {"false_release": 8, "false_refusal": 0},
            "strict": {"false_release": 0, "false_refusal": 8},
            "sequence": {"false_release": 4, "false_refusal": 4},
        })
        groups = defaultdict(list)
        for row in report["rows"]:
            if row["case"] in ("note_copied", "proof_copied"):
                groups[row["visible"]].append(row)
        self.assertEqual(len(groups), 8)
        for pair in groups.values():
            self.assertEqual(len(pair), 2)
            self.assertEqual({row["expected"] for row in pair}, {True, False})
            self.assertEqual(pair[0]["released"], pair[1]["released"])
            self.assertEqual(pair[0]["released"]["sequence"], pair[0]["proof_first"])
            self.assertFalse(pair[0]["released"]["strict"])
            self.assertTrue(pair[0]["released"]["parent"])

    def test_controls_and_withdrawals(self):
        from scripts import audit_self_origin_direction as audit
        rows = audit.measure()["rows"]
        self.assertEqual(len(rows), 40)
        for case in ("independent", "proof_withdrawn", "return_copied"):
            subset = [row for row in rows if row["case"] == case]
            self.assertEqual(len(subset), 8)
            self.assertEqual(len({(r["kind"], r["proof_first"], r["withdraw_note"]) for r in subset}), 8)
            for row in subset:
                self.assertEqual(row["claims"], int(not row["withdraw_note"]))
                self.assertEqual(row["strict_refused"], case == "return_copied")
                self.assertEqual(row["released"]["strict"], case == "independent")
                self.assertEqual(row["released"]["sequence"], row["expected"])
                self.assertEqual(row["released"]["parent"], case != "proof_withdrawn")

    def test_unrelated_contract_failure_does_not_score_as_safe(self):
        from scripts import audit_self_origin_direction as audit
        with patch.object(audit.OriginHistory, "project", side_effect=ContractError("bad checkpoint")):
            with self.assertRaisesRegex(ContractError, "bad checkpoint"):
                audit.measure()

    def test_saved_truth_and_fingerprints_are_recomputed(self):
        from scripts import audit_self_origin_direction as audit
        from scripts.replay_self_history import encoded
        import json
        commit = "1" * 40
        raw = encoded(audit.document(commit, {}))
        audit.verify(raw, {})
        for field, forged in (("expected", False), ("visible", "changed")):
            changed = json.loads(raw)
            changed["rows"][0][field] = forged
            with self.assertRaisesRegex(ValueError, "direction drift"):
                audit.verify(encoded(changed), {})
        with self.assertRaisesRegex(ValueError, "direction drift"):
            audit.verify(raw, {"added": "new"})
