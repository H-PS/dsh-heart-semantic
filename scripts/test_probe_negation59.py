"""Keep the inherited development interventions separate from release inference."""
from unittest import TestCase
from unittest.mock import patch
from scripts import probe_negation59 as study
from s90_lanes.eval.dataset import surface


class DevProbe(TestCase):
    def test_unique_targets_and_utf16(self):
        rows = list(study.cases())
        self.assertEqual(len(rows), 60)
        self.assertEqual(len(set(r["name"] for r in rows)), len(rows))
        self.assertEqual(sum(r["negated"] for r in rows), 36)
        for row in rows:
            self.assertEqual(surface(row["turns"], row["predicate"]), row["name"][-1])

    def test_restore_on_failure(self):
        with patch.object(study, "analyze_dialogue", side_effect=ValueError("inference")):
            with self.assertRaisesRegex(ValueError, "inference"):
                study.decode([], "subject")
        self.assertIs(study.scope._negations, study.ORIGINAL)
        with self.assertRaisesRegex(ValueError, "unknown arm"):
            study.decode([], "other")

    def test_only_target_gets_credit(self):
        row = next(r for r in study.cases() if r["name"] == "focus-4-买")
        _, arms, _ = study.replay([row])
        self.assertIs(study.scope._negations, study.ORIGINAL)
        observed = study.inspect([row], arms["subject"], arms["base"])
        self.assertEqual(observed["observations"][row["name"]][-1], ["否认"])
        self.assertEqual(observed["total"]["true_positive"], 1)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            study.inspect([row], [dict(events=arms["subject"][0]["events"] * 2)], arms["base"])
        empty = study.inspect([row], [dict(arms["subject"][0], events=[])], arms["base"])
        self.assertEqual(empty["total"]["correct"], 0)
        self.assertEqual(empty["total"]["rows"], 1)

    def test_existing_operators_are_preserved(self):
        text = "不是我没喝过茶。"
        for arm in study.ARMS:
            self.assertEqual(study.operators(arm, text, 0, 4, 5), [(0, 2), (3, 4)])
