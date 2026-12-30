"""Offline regression tests. All review records and digests are disposable fixtures."""
from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from scripts import host_acceptance as host


TEMPLATES = Path(__file__).resolve().parents[1] / "reports" / "s90-final" / "host"


def serialize(rows, *, blind=False):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, host.BLIND_HEADER if blind else host.HEADER, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


class AcceptanceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.rows = host.read_rows(host.template())

    def file_record(self, row, status="PASS", *, plan=None, **updates):
        row.update(status=status, run_id="R-000001")
        record = dict(run_id=row["run_id"], case_id=row["case_id"], status=status,
                      commit="d"*40, observed_at="2026-01-16T12:03:44Z", operator="P-0001",
                      reviewer="P-0002", observed="temporary test fixture",
                      trace_sha256=digest(b"fixture"), cleanup="RESTORED")
        if plan:
            record.update(scope="BLIND", case_sha256=row["case_sha256"], plan_sha256=plan)
        else:
            scope = "SIM_CONTRACT" if row["requires"] == "SIM" else "LOCAL_HOST"
            record.update(route=row["route"], scope=scope)
        record.update(updates)
        path = self.directory / f"R-000001-{row['case_id']}.json"
        data = json.dumps(record).encode()
        path.write_bytes(data)
        row["evidence_sha256"] = digest(data)
        return path

    def test_published_worksheets_match_generated_catalogs(self):
        self.assertEqual((TEMPLATES / "acceptance.csv").read_bytes(), host.template())
        self.assertEqual((TEMPLATES / "blind.csv").read_bytes(), host.template(blind=True))
        self.assertEqual(len(host.CATALOG), 96)
        self.assertEqual(len(host.BLIND_CATALOG), 400)
        self.assertEqual(host.validate(host.template(), pristine=True),
                         {route: {"NOT_RUN": 32} for route in host.ROUTES})
        self.assertEqual(host.validate(host.template(), by_scope=True),
                         {"LOCAL_HOST": {"NOT_RUN": 87}, "SIM_CONTRACT": {"NOT_RUN": 9}})
        for route in host.ROUTES:
            covered = {code for row in self.rows if row["route"] == route
                       for code in row["capabilities"].split("+")}
            self.assertEqual(covered, {f"{i:02}" for i in range(1, 37)})

    def test_structural_damage_and_relabeling_rejected(self):
        for rows in (self.rows[:-1], self.rows + self.rows[:1],
                     [dict(self.rows[0], action="changed"), *self.rows[1:]],
                     [dict(self.rows[0], route="Private API"), *self.rows[1:]]):
            with self.assertRaises(ValueError):
                host.validate(serialize(rows))
        host.validate(serialize(list(reversed(self.rows))))
        with self.assertRaises(ValueError):
            host.validate(serialize(list(reversed(self.rows))), pristine=True)

    def test_unexecuted_cannot_keep_evidence(self):
        for change in (dict(status="PENDING"), dict(status="BLOCKED"),
                       dict(status="BLOCKED", blocker="MODEL", evidence_sha256="a"*64),
                       dict(blocker="CORE"), dict(run_id="R-000001")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                host.validate(serialize([dict(self.rows[0], **change), *self.rows[1:]]))
        self.rows[0].update(status="BLOCKED", blocker="APPROVAL")
        self.assertEqual(host.validate(serialize(self.rows))["QQ-DSH"]["BLOCKED"], 1)

    def test_execution_requires_matching_local_file(self):
        path = self.file_record(self.rows[0])
        with self.assertRaises(ValueError):
            host.validate(serialize(self.rows))
        self.assertEqual(host.validate(serialize(self.rows), self.directory)["QQ-DSH"]["PASS"], 1)
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "digest"):
            host.validate(serialize(self.rows), self.directory)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "regular"):
            host.validate(serialize(self.rows), self.directory)

    def test_evidence_cannot_move_between_slots_or_scopes(self):
        sim = self.rows[27]
        self.file_record(sim, scope="LOCAL_HOST")
        with self.assertRaisesRegex(ValueError, "scope"):
            host.validate(serialize(self.rows), self.directory)
        self.file_record(sim)
        self.file_record(self.rows[0], status="FAIL", cleanup="QUARANTINED")
        totals = host.validate(serialize(self.rows), self.directory, by_scope=True)
        self.assertEqual(totals["SIM_CONTRACT"]["PASS"], 1)
        self.assertEqual(totals["LOCAL_HOST"]["FAIL"], 1)
        self.file_record(self.rows[0], case_id="DSH-02")
        with self.assertRaises(ValueError):
            host.validate(serialize(self.rows), self.directory)

    def test_review_requires_an_independent_regular_file(self):
        path = self.file_record(self.rows[0])
        (self.directory / 'alias').hardlink_to(path)
        with self.assertRaisesRegex(ValueError, 'regular'):
            host.validate(serialize(self.rows), self.directory)

    def test_zero_revision_or_trace_is_not_evidence(self):
        for field, width in [('commit', 40), ('trace_sha256', 64)]:
            self.file_record(self.rows[0], **{field: '0' * width})
            with self.assertRaisesRegex(ValueError, 'missing revision'):
                host.validate(serialize(self.rows), self.directory)

    def test_review_shape_independence_and_revision(self):
        for change in (dict(reviewer="P-0001"), dict(observed=" "), dict(observed_at="invalid"),
                       dict(cleanup="QUARANTINED"), dict(trace_sha256="x"), dict(extra="text"),
                       dict(route="QQ-native"), dict(operator=4)):
            self.file_record(self.rows[0], **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                host.validate(serialize(self.rows), self.directory)
        self.file_record(self.rows[0])
        self.file_record(self.rows[1], commit="e"*40)
        with self.assertRaisesRegex(ValueError, "mixed target"):
            host.validate(serialize(self.rows), self.directory)

    def test_duplicate_json_fields_and_oversized_files_rejected(self):
        row = self.rows[0]
        path = self.file_record(row)
        data = b'{"scope":"LOCAL_HOST",' + path.read_bytes()[1:]
        for payload in (data, b"x"*16385, b"\xff"):
            path.write_bytes(payload)
            row.update(evidence_sha256=digest(payload))
            with self.assertRaises(ValueError):
                host.validate(serialize(self.rows), self.directory)

    @staticmethod
    def bound_slots():
        rows = host.read_rows(host.template(blind=True), blind=True)
        for row in rows:
            row["turns"] = "20" if row["contrast"] == "TRACK" else "1"
            row["case_sha256"] = digest(row["case_id"].encode())
        return rows

    def test_blind_slots_without_labels(self):
        counts, plan = host.validate_blind(host.template(blind=True), pristine=True)
        self.assertIsNone(plan)
        self.assertEqual(counts.pop("TRACK"), {"NOT_RUN": 40})
        self.assertEqual(counts, {f"C{i}": {"NOT_RUN": 60} for i in range(1, 7)})
        rows = self.bound_slots()
        groups = {}
        for row in rows[:360]:
            groups.setdefault(row["group_id"], set()).add(row["variant"])
        self.assertEqual(len(groups), 120)
        self.assertTrue(all(variants == set("ABC") for variants in groups.values()))
        rows[0]["contrast"] = "C2"
        with self.assertRaises(ValueError):
            host.validate_blind(serialize(rows, blind=True))

    def test_partial_duplicates_and_invalid_trajectories_rejected(self):
        rows = self.bound_slots()
        for change in (dict(turns="1"), dict(turns="0"), dict(turns="+20"), dict(case_sha256=""),
                       dict(case_sha256=rows[0]["case_sha256"])):
            changed = [*rows[:-1], dict(rows[-1], **change)]
            with self.subTest(change=change), self.assertRaises(ValueError):
                host.validate_blind(serialize(changed, blind=True))
        for row in rows[360:]:
            row["turns"] = "19"
        with self.assertRaisesRegex(ValueError, "long-history"):
            host.validate_blind(serialize(rows, blind=True))

    def test_blind_scores_require_pre_registered_plan(self):
        rows = self.bound_slots()
        counts, plan = host.validate_blind(serialize(rows, blind=True))
        self.assertEqual(counts["C1"]["NOT_RUN"], 60)
        row = rows[0]
        self.file_record(row, "SCORED", plan=plan)
        data = serialize(list(reversed(rows)), blind=True)
        with self.assertRaisesRegex(ValueError, "pinned"):
            host.validate_blind(data, self.directory)
        counts, same = host.validate_blind(data, self.directory, expected_plan=plan)
        self.assertEqual(plan, same)
        self.assertEqual(counts["C1"], {"SCORED": 1, "NOT_RUN": 59})
        rows[1]["turns"] = "2"
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            host.validate_blind(serialize(rows, blind=True), self.directory, expected_plan=plan)
        rows[1]["turns"] = "1"
        self.file_record(row, "ERROR", plan=plan, case_sha256=rows[1]["case_sha256"])
        with self.assertRaisesRegex(ValueError, "case mismatch"):
            host.validate_blind(serialize(rows, blind=True), self.directory, expected_plan=plan)

    def test_rehearsal_uses_only_mock_settings(self):
        config = json.loads((TEMPLATES / "mock.json").read_text(encoding="utf-8"))
        for update in (dict(mode="live"), dict(routes=["QQ-DSH"]), dict(budget_utf16=True),
                       dict(budget_utf16=4097), dict(send=True)):
            with self.subTest(update=update), self.assertRaises(ValueError):
                host.rehearse(json.dumps(dict(config, **update)).encode())
        result = host.rehearse(json.dumps(dict(config, budget_utf16=0)).encode())
        self.assertEqual(result["scope"], "OFFLINE_SHADOW_ONLY")
        self.assertEqual(len(result["snapshots"]), 6)
        for snapshot in result["snapshots"]:
            self.assertEqual((snapshot["active"], snapshot["rejected"], snapshot["pas_utf16"]),
                             (2, 3, 0))

    def test_cli_does_not_overwrite_filled_ledger_or_echo_rejected_content(self):
        path = self.directory / "ledger.csv"
        output, error = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(error):
            self.assertEqual(host.main(["generate", str(path)]), 0)
            self.assertEqual(host.main(["validate", str(path), "--by-scope", "--template"]), 0)
            path.write_bytes(b"never echo this")
            self.assertEqual(host.main(["generate", str(path)]), 1)
            self.assertEqual(host.main(["validate", str(path)]), 1)
        self.assertIn("SIM_CONTRACT NOT_RUN=9", output.getvalue())
        self.assertEqual(path.read_bytes(), b"never echo this")
        self.assertNotIn("never echo this", error.getvalue())


if __name__ == "__main__":
    unittest.main()
