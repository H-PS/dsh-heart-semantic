"""Six equal observations are insufficient if all six name the wrong inputs."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from checks import s90_daily as daily
from checks import s90_suite as suite


class EvidenceTests(TestCase):
    def setUp(self):
        groups = {k: dict(read_paths=[k, "shared"], runs=[
            dict(tests_ms={k+".test": 1}) for _ in suite.SEEDS]) for k in "abcd"}
        self.doc = dict(groups=groups, inputs=dict.fromkeys([*groups, "shared"], "0"*64),
                        counts=dict(core=1, affected=3))

        def fake_run(names, seed):
            paths = sorted([*names, "shared"])
            return dict(seed=seed, tests_ms={k+".test": 1 for k in names}, wall_ms=2,
                        read_paths=paths, read_sha256=suite.read_digest(paths, self.doc["inputs"]))

        with patch.object(suite, "run", side_effect=fake_run):
            self.rows = daily.compare(self.doc)

    def test_recomputed_identity_and_six_matching_but_wrong_readings(self):
        from scripts import audit_daily_evidence as audit
        self.assertEqual(audit.validate(self.doc, self.rows), self.rows[0][0]["evidence"])
        for key, value in (("tests_sha256", "a"*64), ("read_sha256", "b"*64), ("files", 1),
                           ("groups", 4.0), ("tests", 5)):
            changed = deepcopy(self.rows)
            for pair in changed:
                for row in pair:
                    row["evidence"][key] = value
            with self.assertRaisesRegex(ValueError, "evidence"):
                audit.validate(self.doc, changed)

    def test_omitted_duplicate_or_reordered_observation(self):
        from scripts import audit_daily_evidence as audit
        for edit in (lambda x: x.pop(), lambda x: x.reverse(), lambda x: x[1].reverse(),
                     lambda x: x[2].append(x[2][0]), lambda x: x[0][0].update(seed=11.0),
                     lambda x: x[1][0]["workers_ms"].pop()):
            changed = deepcopy(self.rows)
            edit(changed)
            with self.assertRaises(ValueError):
                audit.validate(self.doc, changed)

    def test_invalid_costs(self):
        from scripts import audit_daily_evidence as audit
        for cost in (True, False, 0, -1., float("inf"), float("nan")):
            for worker in (True, False):
                changed = deepcopy(self.rows)
                if worker:
                    changed[0][0]["workers_ms"][0] = cost
                else:
                    changed[0][0]["wall_ms"] = cost
                with self.assertRaisesRegex(ValueError, "cost"):
                    audit.validate(self.doc, changed)

    def test_atomic_publication_and_record_verification(self):
        from contextlib import ExitStack
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from scripts import audit_daily_evidence as audit
        self.doc["commit"] = "a"*40
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            (root/"v3").mkdir()
            stack.enter_context(patch.object(audit, "REPORTS", root))
            stack.enter_context(patch.object(suite, "current", return_value=self.doc))
            stack.enter_context(patch.object(audit, "inputs", return_value={}))
            stack.enter_context(patch("builtins.print"))
            compare = stack.enter_context(patch.object(daily, "compare", return_value=self.rows))
            audit.audit(True)
            path, = (root/"v3").iterdir()
            raw = path.read_bytes()
            audit.audit(False)
            with self.assertRaisesRegex(ValueError, "already recorded"):
                audit.audit(True)
            self.assertEqual(path.read_bytes(), raw)
            path.write_bytes(raw+b" ")
            with self.assertRaisesRegex(ValueError, "changed record"):
                audit.audit(False)
            compare.assert_called_once_with(self.doc)

    def test_late_inventory_change_cannot_publish(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from scripts import audit_daily_evidence as audit
        self.doc["commit"] = "b"*40
        with TemporaryDirectory() as root, patch.object(audit, "REPORTS", Path(root)), \
                patch.object(audit, "inputs", return_value={}), \
                patch.object(suite, "current", side_effect=[self.doc, {}]), \
                patch.object(daily, "compare", return_value=self.rows), \
                patch.object(audit, "publish_json") as publish:
            with self.assertRaisesRegex(ValueError, "late input drift"):
                audit.audit(True)
            publish.assert_not_called()

    def test_only_the_exact_slots_bytes_checked_are_pinned(self):
        from pathlib import Path
        from scripts import audit_daily_evidence as audit
        doc = dict(commit="c"*40)
        expected = dict(suite_commit=doc["commit"])
        raw = audit.encoded(expected)
        original = Path.read_bytes
        observed = []

        def replacing(path):
            if path.name.startswith("S08-slots16-"):
                observed.append(path)
                return raw if len(observed) == 1 else b"{}"
            return original(path)

        with patch.object(audit.slots, "measure", return_value=expected), \
                patch.object(Path, "read_bytes", replacing):
            files = audit.inputs(doc)
        pinned = files[observed[0].relative_to(suite.ROOT).as_posix()]
        self.assertTrue(pinned == suite.digest(raw), "recorded an unchecked replacement")
