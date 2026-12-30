"""The runner change cannot excuse changed evidence or any other input."""
from copy import deepcopy
import json
from unittest import TestCase

from checks import s90_suite as suite
from scripts import audit_slots_rotation as study


class RotationTests(TestCase):
    def setUp(self):
        self.base = json.loads(study.legacy.OUTPUT.read_bytes())
        self.live = deepcopy(self.base)
        manifest = json.loads(suite.STEM.with_suffix(".json").read_bytes())
        self.paths = manifest["groups"]["slots"]["read_paths"]
        self.now = suite.file_hashes(self.paths)
        self.live["source_sha256"][study.RUNNER] = self.now[study.RUNNER]
        self.live["observed_sha256"] = suite.read_digest(self.paths, self.now)

    def test_explains_only_pinned_runner_change_without_mutating_records(self):
        before = deepcopy((self.live, self.now))
        report = study.reconcile(self.live, self.paths, self.now)
        self.assertEqual(report["previous_observed_sha256"], self.base["observed_sha256"])
        self.assertEqual(report["current"], self.live)
        self.assertFalse(report["current"]["retired"])
        self.assertEqual((self.live, self.now), before)

    def test_another_file_or_runner_cannot_be_excused_by_rehashing(self):
        for key in (study.RUNNER, "scripts/research_support16.py"):
            hashes = dict(self.now, **{key: "a"*64})
            changed = dict(self.live, observed_sha256=suite.read_digest(self.paths, hashes))
            if key == study.RUNNER:
                changed["source_sha256"] = dict(changed["source_sha256"], **{key: hashes[key]})
            with self.assertRaises(ValueError):
                study.reconcile(changed, self.paths, hashes)

    def test_bad_read_set_or_current_observation_is_refused(self):
        for paths in (self.paths[1:], sorted([*self.paths, "scripts/extra.py"]),
                      self.paths[::-1], self.paths*2):
            with self.assertRaises(ValueError):
                study.reconcile(self.live, paths, self.now)
        with self.assertRaises(ValueError):
            study.reconcile(self.base, self.paths, self.now)

    def test_scalar_types_rows_and_pin_are_exact(self):
        for change in (lambda d: d.update(retired=0), lambda d: d.update(original_status="PASS"),
                       lambda d: d["source_sha256"].update({study.legacy.PIN: "0"*64}),
                       lambda d: d["full"]["rejected"].update(boolean_pair=True),
                       lambda d: d["full"].update(attribution_sha256="0"*64),
                       lambda d: d["calibration"].update(rows=4)):
            changed = deepcopy(self.live)
            change(changed)
            with self.assertRaises(ValueError):
                study.reconcile(changed, self.paths, self.now)

    def test_archived_bytes_cannot_be_replaced_even_with_equivalent_json(self):
        from unittest.mock import patch
        raw = study.legacy.OUTPUT.read_bytes()
        with patch.object(type(study.legacy.OUTPUT), "read_bytes", return_value=raw + b" "):
            with self.assertRaisesRegex(ValueError, "R38 evidence changed"):
                study.reconcile(self.live, self.paths, self.now)

    def test_both_prior_read_sets_and_the_added_probe_names_are_bound(self):
        report = study.reconcile(self.live, self.paths, self.now)
        row = json.loads(study.R41.read_bytes())
        self.assertEqual(report["r41_observed_sha256"], row["current"]["observed_sha256"])
        self.assertEqual(report["r41_runner_sha256"], row["current"]["source_sha256"][study.RUNNER])
        self.assertEqual(report["added_probes"], ["deadline", "reviewed_voice", "catalog_immediate"])
        self.assertEqual(report["observed_inputs"], 55)

    def test_intermediate_archive_and_non_probe_code_are_independently_checked(self):
        from unittest.mock import patch
        from pathlib import Path
        read = Path.read_bytes
        with patch.object(Path, "read_bytes", lambda p: read(p) + (b" " if p == study.R41 else b"")):
            with self.assertRaisesRegex(ValueError, "R41 evidence changed"):
                study.reconcile(self.live, self.paths, self.now)

        altered = (suite.ROOT / study.RUNNER).read_bytes().replace(b"SEEDS = (11,", b"SEEDS = (10,")
        with patch.object(Path, "read_bytes", lambda p: altered if p == suite.ROOT / study.RUNNER else read(p)):
            with self.assertRaisesRegex(ValueError, "outside the added probes"):
                study.reconcile(self.live, self.paths, self.now)

    def test_old_runner_cannot_sign_a_current_measurement(self):
        prior = json.loads(study.R41.read_bytes())["current"]
        old = dict(self.now, **{study.RUNNER: prior["source_sha256"][study.RUNNER]})
        with self.assertRaisesRegex(ValueError, "runner revision"):
            study.reconcile(prior, self.paths, old)

    def test_r43_manifest_is_recovered_before_comparing_the_older_two_archives(self):
        report = study.reconcile(self.live, self.paths, self.now)
        archived = json.loads(study.R43.read_bytes())
        self.assertEqual(report["r43_observed_sha256"], archived["group"]["runs"][0]["read_sha256"])
        self.assertEqual(report["r43_runner_sha256"], archived["inputs"][study.RUNNER])
        self.assertEqual(report["new_probes"], ["self_history"])
        self.assertEqual(report["r43_manifest_sha256"], archived["manifest_sha256"])
        with self.assertRaisesRegex(ValueError, "runner revision"):
            study.reconcile(self.live, self.paths, archived["inputs"])

    def test_r43_extract_and_final_probe_body_are_pinned(self):
        from unittest.mock import patch
        from pathlib import Path
        read = Path.read_bytes
        with patch.object(Path, "read_bytes", lambda p: read(p) + (b" " if p == study.R43 else b"")):
            with self.assertRaisesRegex(ValueError, "R43 manifest"):
                study.reconcile(self.live, self.paths, self.now)
        runner = suite.ROOT / study.RUNNER
        altered = read(runner).replace(b"the independent digest", b"a retired digest")
        self.assertNotEqual(altered, read(runner))
        with patch.object(Path, "read_bytes", lambda p: altered if p == runner else read(p)):
            with self.assertRaisesRegex(ValueError, "unknown runner revision"):
                study.reconcile(self.live, self.paths, self.now)
