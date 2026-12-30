"""Disposable offline fixtures only. They never populate the published worksheets."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from scripts import host25 as join, host_acceptance as host, test_host_acceptance as fixtures


class JoinedTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.routes = host.read_rows(host.template())
        self.blind = fixtures.AcceptanceTests.bound_slots()
        self.env = dict(commit="d" * 40, model_sha256="a" * 64, config_sha256="b" * 64,
                        scorer_sha256="c" * 64)
        self.pin = join.register(*self.data(), **self.env)["registration_sha256"]
        self.plan = host.blind_plan(self.blind)

    def data(self):
        return fixtures.serialize(self.routes), fixtures.serialize(self.blind, blind=True)

    def audit(self, **updates):
        args = dict(self.env, registration_sha256=self.pin)
        args.update(updates)
        return join.audit(*self.data(), self.root, **args)

    def evidence(self, row, *, body=None, changes=None, raw_header=None, **review_updates):
        blind = "contrast" in row
        scope = "BLIND" if blind else ("SIM_CONTRACT" if row["requires"] == "SIM" else "LOCAL_HOST")
        record = dict(scope=scope, commit=self.env["commit"], run_id="R-000001",
                      observed_at="2026-01-01T00:00:00Z", case_id=row["case_id"],
                      status="SCORED" if blind else "PASS", operator="P-0001", reviewer="P-0002",
                      cleanup="RESTORED", observed="synthetic only")
        if blind:
            record.update(plan_sha256=self.plan, case_sha256=row["case_sha256"])
        else:
            record.update(route=row["route"])
        record.update(review_updates)
        header = {k: record[k] for k in ("run_id", "case_id", "scope", "commit", "status", "observed_at")}
        header.update(registration_sha256=self.pin)
        header.update(changes or {})
        if raw_header is None:
            raw_header = json.dumps(header).encode() + b"\n"
        if body is None:
            body = b"disposable:" + row["case_id"].encode()
        trace = raw_header + body
        path = self.root / f"{record['run_id']}-{row['case_id']}.trace"
        path.write_bytes(trace)
        record["trace_sha256"] = fixtures.digest(trace)
        raw = json.dumps(record).encode()
        path.with_suffix(".json").write_bytes(raw)
        row.update(run_id=record["run_id"], status=record["status"], evidence_sha256=fixtures.digest(raw))
        return path

    def test_empty_and_blocked_have_no_execution_decision(self):
        summary = join.audit(host.template(), host.template(blind=True))
        self.assertEqual((summary["state"], summary["unique_traces"]), ("NOT_RUN", 0))
        self.assertEqual(summary["unscored_triples"], 120)
        self.assertEqual(summary["by_trajectory_length"]["unbound"]["NOT_RUN"], 40)
        self.assertIsNone(summary["release_decision"])
        self.assertIsNone(summary["registration_sha256"])
        self.blind[-1].update(status="BLOCKED", blocker="REVIEW")
        self.assertEqual(self.audit()["state"], "BLOCKED")
        self.assertEqual(self.audit()["blockers"], {"REVIEW": 1})

    def test_exact_replay_rechecks_evidence_and_rejects_replacement(self):
        self.evidence(self.blind[-1])
        first = self.audit()
        self.assertFalse(first["snapshot_verified"])
        archived = first["snapshot_sha256"]
        self.routes.reverse()
        self.blind.reverse()
        self.assertEqual(self.audit(expected_snapshot_sha256=archived),
                         dict(first, snapshot_verified=True))
        new_trace = self.evidence(self.blind[0], body=b"new disposable observation")
        self.assertEqual(self.audit()["state"], "INCOMPLETE")
        with self.assertRaisesRegex(ValueError, "archived snapshot mismatch"):
            self.audit(expected_snapshot_sha256=archived)
        replacement = self.audit()["snapshot_sha256"]
        new_trace.write_bytes(new_trace.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "mismatched trace"):
            self.audit(expected_snapshot_sha256=replacement)

    def test_all_error_groups_and_overlapping_blockers_keep_denominators(self):
        for row in self.blind[:3]:
            self.evidence(row, status="ERROR")
        self.evidence(self.blind[3])
        self.evidence(self.blind[4], status="ERROR")
        self.blind[5].update(status="BLOCKED", blocker="REVIEW")
        for row in self.blind[6:9]:
            self.evidence(row)
        report = self.audit()
        self.assertEqual(report["state"], "ISSUES")
        self.assertEqual(report["by_triple"]["C1"],
                         dict(scored=1, partial=1, unscored=18, with_error=2, with_blocker=1))
        self.assertEqual((report["scored_triples"], report["partial_triples"],
                          report["unscored_triples"]), (1, 1, 118))

    def test_track_length_boundaries_do_not_count_contrast_slots(self):
        for row, n in zip(self.blind[-5:], (2, 19, 20, 50, 51)):
            row["turns"] = str(n)
        self.blind[0]["turns"] = "50"
        self.pin = join.register(*self.data(), **self.env)["registration_sha256"]
        self.plan = host.blind_plan(self.blind)
        self.evidence(self.blind[-1], status="ERROR")
        self.evidence(self.blind[-2])
        lengths = self.audit()["by_trajectory_length"]
        self.assertEqual(lengths["2-19"]["NOT_RUN"], 2)
        self.assertEqual(lengths["20-50"]["NOT_RUN"], 36)
        self.assertEqual(lengths["20-50"]["SCORED"], 1)
        self.assertEqual(lengths["51+"]["ERROR"], 1)

    def test_registration_before_execution_only_and_bound_plan(self):
        with self.assertRaisesRegex(ValueError, "blind plan"):
            join.register(host.template(), host.template(blind=True), **self.env)
        for key in self.env:
            for bad in (None, "0" * len(self.env[key]), 5, "g" * len(self.env[key])):
                with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                    join.register(*self.data(), **dict(self.env, **{key: bad}))
        self.evidence(self.routes[0])
        with self.assertRaises(ValueError):
            join.register(*self.data(), **self.env)
        with self.assertRaises(ValueError):
            join.audit(*self.data(), self.root)
        for key, value in self.env.items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "registered"):
                self.audit(**{key: "e" * len(value)})
        with self.assertRaisesRegex(ValueError, "registered"):
            self.audit(registration_sha256=None)
        self.blind[4]["turns"] = "2"
        with self.assertRaisesRegex(ValueError, "registered"):
            self.audit()

    def test_cross_listed_capabilities_keep_host_and_simulation_apart(self):
        self.evidence(self.routes[18], status="FAIL")
        self.evidence(self.routes[28])
        report = self.audit()
        matrix = report["capability_cases"]
        self.assertEqual(set(matrix), {f"{i:02}" for i in range(1, 37)})
        self.assertEqual(matrix["35"]["LOCAL_HOST"]["FAIL"], ["DSH-19"])
        self.assertEqual(matrix["35"]["SIM_CONTRACT"]["PASS"], ["DSH-29"])
        self.assertEqual(matrix["20"]["LOCAL_HOST"]["FAIL"], ["DSH-19"])
        self.assertEqual(report["unique_traces"], 2)
        self.assertEqual(len(matrix["09"]["LOCAL_HOST"]["NOT_RUN"]), 12)

    def test_ledger_order_does_not_change_commitments(self):
        self.evidence(self.routes[27])
        self.evidence(self.blind[2], body=b"x" * 150000)
        first = self.audit()
        self.routes.reverse()
        self.blind.reverse()
        self.assertEqual(self.audit(), first)
        self.assertEqual(first["state"], "INCOMPLETE")
        self.assertEqual(first["by_scope"]["SIM_CONTRACT"]["PASS"], 1)
        self.assertEqual(first["partial_triples"], 1)
        self.evidence(self.blind[-1])
        self.assertNotEqual(first["snapshot_sha256"], self.audit()["snapshot_sha256"])

    def test_two_individually_valid_ledgers_with_different_commits(self):
        self.evidence(self.routes[0])
        self.evidence(self.blind[0], commit="e" * 40)
        routes, blind = self.data()
        host.validate(routes, self.root)
        host.validate_blind(blind, self.root, expected_plan=self.plan)
        with self.assertRaisesRegex(ValueError, "outside registered revision"):
            self.audit()

    def test_same_body_cannot_be_relabeled_even_with_bound_headers(self):
        self.evidence(self.routes[0], body=b"only one observation")
        for row in (self.routes[27], self.routes[32], self.blind[0]):
            with self.subTest(case=row["case_id"]):
                self.evidence(row, body=b"only one observation")
                with self.assertRaisesRegex(ValueError, "reused trace body"):
                    self.audit()
                self.evidence(row)
                self.audit()

    def test_trace_missing_empty_changed_or_not_independent(self):
        row = self.routes[0]
        path = self.evidence(row)
        path.unlink()
        host.validate(self.data()[0], self.root)
        with self.assertRaisesRegex(ValueError, "inaccessible"):
            self.audit()
        for raw in (b"", b" \n\t"):
            self.evidence(row, body=raw)
            with self.assertRaisesRegex(ValueError, "empty"):
                self.audit()
        self.evidence(row)
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "mismatched"):
            self.audit()
        self.evidence(row)
        alias = self.root / "alias"
        alias.hardlink_to(path)
        with self.assertRaisesRegex(ValueError, "independent"):
            self.audit()
        path.unlink()
        path.symlink_to(alias)
        with self.assertRaisesRegex(ValueError, "independent"):
            self.audit()

    def test_bound_headers_include_context_timestamp_and_scope(self):
        for key in ("case_id", "run_id", "scope", "commit", "observed_at", "status",
                    "registration_sha256", "extra"):
            self.evidence(self.routes[0], changes={key: "changed"})
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "metadata mismatch"):
                self.audit()
        for raw in (b'{"a":"1","a":"2"}\n', b'{"a":false}\n', b"\xff\n", b" " * 4096 + b"\n"):
            self.evidence(self.routes[0], raw_header=raw)
            with self.assertRaises(ValueError):
                self.audit()

    def test_all_slots_include_failures_and_never_imply_semantic_pass(self):
        for row in self.routes + self.blind:
            self.evidence(row)
        report = self.audit()
        self.assertEqual(report["state"], "RECORDS_COMPLETE")
        self.assertIsNone(report["release_decision"])
        self.assertEqual(report["unique_traces"], 496)
        self.assertEqual(report["scored_triples"], 120)
        self.assertEqual(report["partial_triples"], 0)
        self.assertEqual(report["by_scope"]["LOCAL_HOST"]["PASS"], 87)
        self.assertEqual(report["by_scope"]["SIM_CONTRACT"]["PASS"], 9)
        self.assertEqual(report["by_contrast"]["TRACK"]["SCORED"], 40)
        self.evidence(self.routes[0], status="FAIL", cleanup="QUARANTINED")
        self.evidence(self.blind[0], status="ERROR")
        summary = self.audit()
        self.assertEqual(summary["state"], "ISSUES")
        self.assertEqual(summary["cleanup"], {"RESTORED": 495, "QUARANTINED": 1})
        self.assertEqual((summary["scored_triples"], summary["partial_triples"]), (119, 1))

    def test_cli_nonzero_incomplete_or_invalid_no_echo(self):
        first, second = self.root / "routes.csv", self.root / "blind.csv"
        first.write_bytes(self.data()[0])
        second.write_bytes(self.data()[1])
        paths = [str(first), str(second)]
        args = [arg for k, v in self.env.items() for arg in ("--" + k.replace("_", "-"), v)]
        output, error = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(error):
            self.assertEqual(join.main(["register", *paths, *args]), 0)
            self.assertEqual(json.loads(output.getvalue())["registration_sha256"], self.pin)
            self.assertEqual(join.main(["audit", *paths]), 2)
            self.assertEqual(join.main(["audit", *paths, "--expected-snapshot-sha256", "1" * 64]), 1)
            self.evidence(self.routes[0], raw_header=b"private fixture sentinel\n")
            first.write_bytes(self.data()[0])
            self.assertEqual(join.main(["audit", *paths, *args, "--registration-sha256", self.pin,
                                        "--evidence-dir", str(self.root)]), 1)
        self.assertNotIn("sentinel", output.getvalue() + error.getvalue())


if __name__ == "__main__":
    unittest.main()
