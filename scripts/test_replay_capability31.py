"""Fixed expectations for the offline case-27 replay."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts import replay_capability31 as replay


class CapabilityReplayTests(TestCase):
    def test_simulator_and_dispatch_controls(self):
        rows = replay.controls()
        self.assertEqual(len(rows), 4)
        self.assertEqual([r["executed_by_parent"] for r in rows], [0] * 4)
        self.assertEqual([r["steps"] for r in rows], [3, 3, 2, 3])
        self.assertEqual([(r["points"], r["units"], r["fits"]) for r in rows],
                         [(3, 4, True), (3, 4, True), (0, 0, True), (4, 5, False)])
        self.assertNotEqual(rows[0]["output_digest"], rows[1]["output_digest"])

    def test_binding_subsets_and_goal_subsets(self):
        result = replay.panel()
        self.assertEqual(result["cases"], 360)
        self.assertEqual(result["accepted"], [26, 36, 26])
        self.assertEqual(result["denied"], 272)
        self.assertEqual(result["steps"], [20, 56, 12])
        self.assertEqual(result["dispatches"], 168)
        self.assertEqual(result, replay.panel(reverse=True))

    def test_extra_argument_and_wrong_result_are_detected(self):
        original = replay.catalog._call

        def wrong(handle, args):
            result = original(handle, args)
            if "fits" in result:
                result["fits"] = not result["fits"]
            return result

        with patch.object(replay.catalog, "_call", wrong), self.assertRaises(ValueError):
            replay.controls()
        self.assertRaises(ValueError, replay.check_arguments, replay.SIZER.provider,
                          dict(limit=4, normalized="x", text="x"), "x", "x")

    def test_lifecycle_trace_has_no_stale_dispatch(self):
        trace = replay.lifecycle()
        self.assertEqual(trace["versions"], [1, None, 1, 2, None, None])
        self.assertTrue(trace["simulator_reinstalled"])
        self.assertEqual(trace["denied"], [
            "ambiguous", "command", "other_actor", "other_space", "uninstalled",
            "reinstalled", "upgraded", "duplicate", "expired", "revoked", "downgrade",
            "revoked_restart", "stale_checkpoint"])
        self.assertEqual(trace["dispatches"], ["canonical"])


class GuardedReplayTests(TestCase):
    def test_immediate_calls_match_both_panels_and_storage_controls(self):
        for vary in (False, True):
            expected = replay.panel(guarded=True, vary_approval=vary)
            for reverse in (False, True):
                self.assertEqual(replay.panel(reverse, guarded=True, vary_approval=vary, immediate=True),
                                 expected)
        self.assertEqual(replay.missed_updates(True, immediate=True), replay.missed_updates(True))
        with self.assertRaises(ValueError):
            replay.panel(immediate=True)
        with self.assertRaises(ValueError):
            replay.missed_updates(False, immediate=True)

    def test_rejection_after_a_provider_call_is_not_a_clean_denial(self):
        original = replay.LocalCatalog.approve_and_execute

        def faulty(live, owner, plan, supplied):
            if not supplied:
                replay.catalog._call(plan.steps[0], {"text": replay.TEXT})
                raise ValueError("late rejection")
            return original(live, owner, plan, supplied)

        with patch.object(replay.LocalCatalog, "approve_and_execute", faulty):
            with self.assertRaisesRegex(ValueError, "partial dispatch"):
                replay.panel(guarded=True, vary_approval=True, immediate=True)

    def test_original_trace_and_exact_authority_subsets(self):
        self.assertEqual(replay.panel(guarded=True), replay.panel())
        self.assertEqual(replay.panel(reverse=True, guarded=True), replay.panel())
        result = replay.approval_panel()
        self.assertEqual((result["cases"], result["admitted"], result["denied"]), (360, 45, 315))
        self.assertEqual(result["dispatches"], 97)
        self.assertEqual(result["denied_dispatches"], 0)

    def test_unobserved_changes_under_both_storage_policies(self):
        baseline, guarded = replay.missed_updates(False), replay.missed_updates(True)
        for row in (baseline, guarded):
            self.assertEqual(row["controls"], 2)
            self.assertEqual(row["control_steps"], 4)
            self.assertEqual(row["correctly_denied_without_rollback"], 3)
            self.assertEqual(row["fresh_restore_denials"], 3)
        self.assertEqual(baseline["stale"], ["uninstall", "upgrade", "revoke"])
        self.assertEqual(baseline["stale_steps"], 6)
        self.assertEqual(guarded["stale"], [])
        self.assertEqual(guarded["stale_steps"], 0)


class WorkerEvidenceTests(TestCase):
    def test_existing_archive_survives_a_repeated_write(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "record.json"
            path.write_bytes(b"original")
            doc = dict(source_commit="revision", source_sha256={}, panel={}, lifecycle={},
                       resources=[dict(cold_ms=1, p95_ms=2, p99_ms=3, rss_kib=4)])
            with patch.object(replay, "OUTPUT", path), patch.object(replay, "inputs", return_value={}), \
                    patch.object(replay, "git", side_effect=["", "revision"]), \
                    patch.object(replay, "measure", return_value=doc), patch.object(replay, "verify"), \
                    patch("sys.argv", ["replay", "--write"]), self.assertRaises(FileExistsError):
                replay.main()
            self.assertEqual(path.read_bytes(), b"original")
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_evidence_mutations(self):
        doc = replay.measure()
        replay.verify(doc)
        self.assertEqual([r["watermark_reads"] for r in doc["immediate_resources"]], [450]*3)
        self.assertEqual([r["watermark_reads"] for r in doc["guarded_resources"]], [600]*3)
        self.assertEqual([r["watermark_reads"] for r in doc["resources"]], [0]*3)
        for change in (lambda d: d.update(immediate_resources=d["guarded_resources"]),
                       lambda d: d["immediate_resources"][0].update(approvals=0),
                       lambda d: d["immediate_resources"][1].update(watermark_reads=450.0),
                       lambda d: d["immediate_resources"][2].update(cpu_p95_ms=0),
                       lambda d: d["immediate_resources"][2].update(order=3),
                       lambda d: d["resources"][1].update(watermark_reads=False),
                       lambda d: d["immediate_panel"].update(denied=300),
                       lambda d: d["immediate_approvals"].update(dispatches=98),
                       lambda d: d["rollbacks"]["immediate"].update(stale_steps=False)):
            with self.subTest(change=change):
                altered = deepcopy(doc)
                change(altered)
                with self.assertRaises(ValueError):
                    replay.verify(altered)
        for change in (lambda d: d.update(host="PASS"), lambda d: d["source_sha256"].clear(),
                       lambda d: d["runtime"].update(unicode=""),
                       lambda d: d["resources"][0].update(samples=150.0),
                       lambda d: d["resources"][1].update(storage_bytes=True),
                        lambda d: d["guarded_resources"][1].update(approvals=0),
                        lambda d: d["guarded_resources"][2].update(seed=11),
                        lambda d: d["guarded_resources"][2].update(storage_bytes=0),
                        lambda d: d["guarded_panel"].update(trace_sha256="0" * 64),
                        lambda d: d["approvals"].update(denied_dispatches=1),
                        lambda d: d["rollbacks"]["guarded"].update(stale_steps=2),
                       lambda d: d["lifecycle"]["denied"].pop(),
                       lambda d: d["panel"].update(trace_sha256="0" * 64),
                       lambda d: d["panel"].update(denied=271),
                       lambda d: d["controls"][0].update(executed_by_parent=False),
                       lambda d: d["resources"].pop(),
                       lambda d: d["resources"][0].update(cpu_p99_ms=float("nan")),
                       lambda d: d["resources"][1].update(recovered_old_version=True),
                       lambda d: d["resources"][2].update(dispatches=0),
                       lambda d: d["resources"][0].update(p95_ms=0)):
            altered = deepcopy(doc)
            change(altered)
            with self.assertRaises(ValueError):
                replay.verify(altered)
