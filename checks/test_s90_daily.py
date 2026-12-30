from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from checks import s90_daily as daily
from checks import s90_suite as suite


class DailyTests(TestCase):
    def setUp(self):
        self.groups = {k: dict(read_paths=["shared", k], runs=[
            dict(tests_ms={k+".test": ms}) for ms in (t, t+1, 1000-t)])
            for k, t in zip("abcd", [1, 2, 4, 8])}
        self.doc = dict(groups=self.groups, inputs=dict.fromkeys([*self.groups, "shared"], "0"*64))

    def result(self, names, *, seed):
        paths = sorted(["shared", *names])
        return dict(seed=seed, tests_ms={k+".test": 1.0 for k in names},
                    wall_ms=10, read_paths=paths, read_sha256=suite.read_digest(paths, self.doc["inputs"]))

    def test_balance_uses_median_and_original_order_within_each_partition(self):
        self.assertEqual(daily.partition(self.groups, 2), [["d"], ["a", "b", "c"]])
        self.assertEqual(daily.partition(self.groups, 1), [list("abcd")])
        for count in (0, True, 4, 1.5):
            with self.assertRaises(ValueError):
                daily.partition(self.groups, count)

    def test_each_method_and_observed_file_is_accounted_for(self):
        with patch.object(suite, "run", side_effect=self.result):
            one = daily.run(self.doc, 1, 11)
            split = daily.run(self.doc, 3, 11)
        self.assertEqual(one["evidence"], split["evidence"])
        self.assertEqual(split["evidence"]["tests"], 4)
        self.assertEqual(split["evidence"]["files"], 5)
        self.assertEqual(len(split["workers_ms"]), 3)

    def test_missing_extra_duplicate_or_stale_read_and_foreign_methods_are_refused(self):
        result = self.result(["a"], seed=11)
        for edit in (lambda r: r.update(seed=True), lambda r: r.update(seed=23),
                     lambda r: r.update(tests_ms={"b.test": 1}),
                     lambda r: r.update(tests_ms={"a.test": False}),
                     lambda r: r.update(read_sha256="b"*64), lambda r: r.update(wall_ms=-1),
                     lambda r: r["read_paths"].pop(), lambda r: r["read_paths"].append("shared"),
                     lambda r: r["read_paths"].append("b"), lambda r: r["read_paths"].reverse()):
            bad = deepcopy(result)
            edit(bad)
            with self.assertRaises(ValueError):
                daily.validate(self.doc, ["a"], bad, 11)

    def test_partition_cannot_skip_or_duplicate_a_group(self):
        for chunks in ([["a", "b"], ["c"]], [["a", "b"], ["b", "c", "d"]]):
            with patch.object(daily, "partition", return_value=chunks), patch.object(
                    suite, "run", side_effect=self.result), self.assertRaises(ValueError):
                daily.run(self.doc, 2, 11)

    def test_worker_failure_aborts_run(self):
        with patch.object(suite, "run", side_effect=RuntimeError("worker")), self.assertRaisesRegex(
                RuntimeError, "worker"):
            daily.run(self.doc, 2, 11)
