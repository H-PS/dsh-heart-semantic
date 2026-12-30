import shutil
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from s90_integrated.schema import ContractError

from .api import score_all
from .author import compile_row
from .dataset import DATA, audit, check_row, read_rows, verify_holdout


class DatasetTests(unittest.TestCase):
    def test_frozen_counts(self):
        counts = audit()
        self.assertEqual([counts[name]["samples"] for name in counts], [200, 80, 50, 120])
        self.assertEqual(counts["HOLDOUT"]["families"], 120)
        self.assertEqual(counts["HOLDOUT"]["long"], 5)
        self.assertEqual(counts["HOLDOUT"]["history"], 210)
        self.assertEqual(counts["HOLDOUT"]["events"], 492)

    def test_frozen_bytes_and_file_set(self):
        with tempfile.TemporaryDirectory(dir=DATA.parent) as directory:
            root = Path(directory)
            shutil.copytree(DATA / "HOLDOUT", root / "HOLDOUT")
            for name in ("SHA256SUMS.txt", "HOLDOUT-SHA256.txt"):
                shutil.copy(DATA / name, root)
            self.assertEqual(verify_holdout(root), verify_holdout())
            extra = root / "HOLDOUT" / "other.jsonl"
            extra.touch()
            with self.assertRaisesRegex(ValueError, "file set"):
                read_rows("holdout", root)
            extra.unlink()
            (root / "HOLDOUT-SHA256.txt").write_text("changed")
            with self.assertRaisesRegex(ValueError, "manifest"):
                verify_holdout(root)
            with (root / "HOLDOUT" / "rows.jsonl").open("ab") as output:
                output.write(b" ")
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                verify_holdout(root)

    def test_utf16_disambiguation(self):
        row = compile_row("demo", "球场 daily 🎈我打球，他打鼓。|噢。 打#2:a他,b鼓")
        self.assertEqual(row["gold"]["events"][0]["predicate"], [0, 7, 8])
        with self.assertRaisesRegex(ValueError, "non-unique"):
            compile_row("demo", "球场 daily 🎈我打球，他打鼓。|噢。 打:a他,b鼓")
        row["gold"]["events"][0]["predicate_text"] = "踢"
        with self.assertRaisesRegex(ValueError, "predicate mismatch"):
            check_row(row)
        with self.assertRaises(ContractError):
            score_all([row], [{"events": [{"predicate": [0, 1, 2]}]}])


class ScorerTests(unittest.TestCase):
    def setUp(self):
        self.row = {"id": "one", "domain": "qa", "turns": [
            {"speaker": "A", "text": "小朱带了红苹果。"},
            {"speaker": "B", "text": "她没吃。"},
            {"speaker": "A", "text": "下雨了。"}], "gold": {"events": [
                {"predicate": [0, 2, 3], "roles": {"actor": [0, 0, 2], "theme": [0, 4, 7]},
                 "factuality": "asserted", "memory_eligible": False, "negated": False},
                {"predicate": [1, 2, 3], "roles": {"actor": [0, 0, 2], "theme": [0, 4, 7]},
                 "factuality": "not_asserted", "memory_eligible": False, "negated": True},
                {"predicate": [2, 0, 2], "roles": {}, "factuality": "asserted", "memory_eligible": False}]}}
        self.output = {"events": [
            {"predicate": [0, 2, 3], "arguments": [{"role": "actor", "span": [0, 0, 2]},
                                                    {"role": "theme", "span": [0, 5, 7]}],
             "status": "asserted", "memory_eligible": True},
            {"predicate": [1, 2, 3], "arguments": [{"role": "actor", "span": [0, 4, 7]},
                                                    {"role": "theme", "span": [0, 4, 7]}],
             "factuality": "not_asserted", "negated": True, "memory_eligible": False}],
            "argument_candidates": [{"predicate": [0, 2, 3], "role": "theme", "span": [0, 4, 7]}]}

    def test_hand_counted_partial(self):
        candidates = {"one": [{"span": [0, 2, 3]}, {"predicate": [0, 2, 3]}, [2, 0, 2], [1, 0, 1]]}
        metrics = score_all([self.row], {"one": self.output}, candidates)
        self.assertEqual(metrics["predicate_candidate_recall"], .666667)
        self.assertEqual(metrics["predicate_candidate_precision"], .666667)
        self.assertEqual(metrics["predicate_candidates_hit"], 2)
        self.assertEqual(metrics["predicate_precision"], 1)
        self.assertEqual(metrics["predicate_recall"], .666667)
        self.assertEqual(metrics["predicate_f1"], .8)
        self.assertEqual(metrics["argument_oracle_coverage"], .25)
        self.assertEqual(metrics["role_f1"], .5)
        self.assertEqual(metrics["loose_role_f1"], .75)
        self.assertEqual(metrics["historical_role_hit_rate"], 1)
        self.assertEqual(metrics["historical_role_recall"], .5)
        self.assertEqual(metrics["historical_role_precision"], .5)
        self.assertEqual(metrics["historical_wrong_reference_rate"], .5)
        self.assertEqual(metrics["complete_event_accuracy"], 0)
        self.assertEqual(metrics["turn_accuracy"], 0)
        self.assertEqual(metrics["factuality_accuracy"], .666667)
        self.assertEqual(metrics["matched_status_accuracy"], 1)
        self.assertEqual(metrics["attribute_misses"]["factuality"], 1)
        self.assertEqual(metrics["memory_eligible_accuracy"], .333333)
        self.assertEqual(metrics["negated_f1"], 1)
        self.assertEqual(metrics["negated_accuracy"], .5)
        self.assertEqual(metrics["by_domain"]["qa"]["by_role"]["theme"]["hit"], 1)
        self.assertEqual(metrics["role_misses"], dict(no_candidate=1, not_selected=0, no_argument=0, wrong_choice=1))

    def test_empty_and_no_role_predicate(self):
        metrics = score_all([self.row], [{}])
        self.assertIsNone(metrics["predicate_candidate_recall"])
        self.assertIsNone(metrics["argument_oracle_coverage"])
        self.assertEqual(metrics["refusal_rate"], 1)
        self.assertEqual(metrics["complete_event_accuracy"], 0)
        self.assertEqual(metrics["historical_wrong_reference_rate"], 0)
        self.assertEqual(metrics["memory_eligible_accuracy"], 0)
        self.assertEqual(score_all([self.row], [{"events": [{"predicate": [2, 0, 2]}]}])["complete_event_accuracy"], .333333)
        self.assertEqual(score_all([], [])["role_f1"], 0)

    def test_extra_and_missing_roles(self):
        output = deepcopy(self.row["gold"])
        output["events"][0]["roles"]["time"] = [0, 4, 7]
        metrics = score_all([self.row], [output])
        self.assertEqual(metrics["role_precision"], .8)
        self.assertEqual(metrics["role_recall"], 1)
        self.assertEqual(metrics["role_f1"], .888889)
        self.assertEqual(metrics["complete_event_accuracy"], 1)
        self.assertEqual(metrics["strict_complete_event_accuracy"], .666667)
        output["events"][0]["roles"].pop("theme")
        self.assertEqual(score_all([self.row], [output])["role_f1"], .75)

    def test_overlap_is_one_to_one(self):
        output = {"triples": [{"predicate": [0, 2, 3], "role": "theme", "span": span}
                              for span in ([0, 4, 6], [0, 5, 7], [0, 5, 7], [1, 0, 3])]}
        metrics = score_all([self.row], [output])
        self.assertEqual(metrics["loose_role_hit"], 1)
        self.assertEqual(metrics["role_predicted"], 3)
        self.assertEqual(metrics["role_hit"], 0)
        self.assertEqual(metrics["complete_event_accuracy"], 0)

    def test_non_greedy_iou_and_exact_threshold(self):
        event = self.row["gold"]["events"][0]
        event.pop("roles")
        event["arguments"] = [{"role": "theme", "span": span} for span in ([0, 4, 6], [0, 4, 5])]
        predicted = {"events": [{"predicate": [0, 2, 3], "arguments": [
            {"role": "theme", "span": span} for span in ([0, 4, 6], [0, 5, 6])]}]}
        metrics = score_all([self.row], [predicted])
        self.assertEqual(metrics["role_hit"], 1)
        self.assertEqual(metrics["loose_role_hit"], 2)

    def test_scopes_false_positives_and_ids(self):
        row = compile_row("scope", '借阅 daily 小耿说书没丢。|要是丢了咋办？ -"0丢:b书,q小耿 ^1丢:b书')
        negative = compile_row("idle", "停顿 daily 呃……|嗯。")
        output = deepcopy(row["gold"])
        output["events"][0].pop("quoted")
        output["events"][1].update(hypothetical=False, quoted=True)
        metrics = score_all([negative, row], {"scope": output, "idle": {"candidates": []}})
        self.assertEqual(metrics["negative_accuracy"], 1)
        self.assertEqual(metrics["quoted_f1"], .666667)
        self.assertEqual(metrics["hypothetical_f1"], 0)
        self.assertEqual(metrics["source_span_accuracy"], 1)
        self.assertEqual(metrics["predicate_candidate_recall"], 0)

    def test_reject_misalignment_and_invalid_data(self):
        for outputs in ([], [{}, {}], {"wrong": {}}, [{"events": [{"predicate": [9, 0, 1]}]}],
                        [{"events": self.output["events"] * 2}],
                        [dict(self.output, triples=self.output["argument_candidates"])],
                        [{"triples": [{"predicate": [0, 2, 3], "role": "bogus", "span": [0, 0, 2]}]}]):
            with self.subTest(outputs=outputs), self.assertRaises(ValueError):
                score_all([self.row], outputs)
        with self.assertRaises(ValueError):
            score_all([self.row, self.row], [{}, {}])
        with self.assertRaises(ValueError):
            score_all([self.row], [{}], {"wrong": []})


if __name__ == "__main__":
    unittest.main()
