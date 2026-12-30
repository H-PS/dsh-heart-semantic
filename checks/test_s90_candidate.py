"""A precommit view must be backed by measured changed groups and preserve coverage."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from checks import s90_candidate as candidate
from checks import s90_suite as suite


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.group = dict(read_paths=["a", "b"], caught="case",
                          runs=[dict(tests_ms={"case": 1, "extra": 2}) for _ in suite.SEEDS])
        self.old = dict(inputs={"a": "old", "b": "same", "c": "same"},
                        groups={"hit": self.group, "other": dict(self.group, read_paths=["c"])})
        self.inputs = dict(self.old["inputs"], a="new")
        self.measured = deepcopy(self.group)
        self.measured["runs"][0]["tests_ms"]["case"] = 4

    def replay(self):
        with patch.object(suite, "exercise", return_value=self.measured) as run:
            groups, changed = candidate.replay_changed(self.old, self.inputs)
            run.assert_called_once_with("hit")
        return groups, changed

    def test_changed_group_uses_real_replay_and_unchanged_group_is_preserved(self):
        original = deepcopy(self.old)
        groups, names = self.replay()
        self.assertEqual(names, ["hit"])
        self.assertEqual(groups, dict(hit=self.measured, other=original["groups"]["other"]))
        self.assertEqual(self.old, original)

    def test_lost_path_test_or_mutation_witness_is_rejected(self):
        for change in ("path", "test", "witness"):
            self.measured = deepcopy(self.group)
            if change == "path":
                self.measured["read_paths"].remove("a")
            elif change == "test":
                self.measured["runs"][-1]["tests_ms"].pop("extra")
            else:
                self.measured["caught"] = "extra"
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.replay()

    def test_input_loss_is_rejected_before_replay(self):
        del self.inputs["b"]
        with patch.object(suite, "exercise") as run, self.assertRaises(ValueError):
            candidate.replay_changed(self.old, self.inputs)
        run.assert_not_called()

    def test_changed_input_outside_recorded_paths_requires_full_refresh(self):
        self.old["inputs"]["other"] = "old"
        self.inputs["other"] = "new"
        with self.assertRaisesRegex(ValueError, "unobserved"):
            self.replay()

    def test_prior_unclassified_methods_cannot_disappear(self):
        old = {"test.py": {"groups": {"unclassified": ["a", "b"]}}}
        with self.assertRaisesRegex(ValueError, "declaration"):
            candidate.check_declarations(old, [("test.py", "other", ["a", "c"])])
        candidate.check_declarations(old, [("test.py", "other", ["a", "b", "c"])])

    def test_never_chain_candidates(self):
        with self.assertRaisesRegex(ValueError, "official"):
            candidate.check_origin({"candidate": {"status": "pending"}})


class AppendTests(unittest.TestCase):
    def setUp(self):
        from scripts.audit_slots_rotation import RUNNER, strip_probes
        self.key = list(suite.PROBES)[-1]
        parent = strip_probes((suite.ROOT / RUNNER).read_bytes(), [self.key])
        self.old = dict(schema="s90.suite.v1", hash_seeds=list(suite.SEEDS),
                        pending_pins=list(suite.BLOCKED), inputs={RUNNER: suite.digest(parent)},
                        groups=dict.fromkeys(list(suite.PROBES)[:-1]))

    def test_explicit_append_preserves_default_refusal(self):
        with self.assertRaisesRegex(ValueError, "roster"):
            candidate.check_origin(self.old)
        self.assertEqual(candidate.check_origin(self.old, append_affected=True), [self.key])

    def test_other_runner_changes_and_reordered_parent_are_refused(self):
        for key in ("inputs", "groups"):
            old = deepcopy(self.old)
            if key == "inputs":
                old[key] = dict.fromkeys(old[key], "changed")
            else:
                old[key] = dict(reversed(list(old[key].items())))
            with self.subTest(key=key), self.assertRaises(ValueError):
                candidate.check_origin(old, append_affected=True)

    def test_non_affected_or_removed_probe_is_refused(self):
        from dataclasses import replace
        previous = suite.PROBES[self.key]
        with patch.dict(suite.PROBES, {self.key: replace(previous, layer="core")}):
            with self.assertRaisesRegex(ValueError, "affected"):
                candidate.check_origin(self.old, append_affected=True)
        self.old["groups"]["gone"] = {}
        with self.assertRaises(ValueError):
            candidate.check_origin(self.old, append_affected=True)
