from unittest import TestCase


class PreferenceHistoryTests(TestCase):
    def test_retry_and_replacement_after_the_decoder_horizon(self):
        from scripts.audit_preference_history import trace
        for fault, state in (("entry", "recovered"), ("release", "consumed"), ("revision", "refused")):
            with self.subTest(fault=fault):
                result = trace(fault, 52)
                self.assertEqual(result["retry"], state)
                self.assertEqual(result["messages_before_fault"], 52)
                self.assertEqual(result["working_review"], 4)
                self.assertGreater(result["overrides"], 0)
                self.assertGreater(result["daily"], 0)
                self.assertGreater(result["work"], 0)

    def test_late_authoritative_change_cannot_be_undone_by_replay(self):
        from scripts.audit_preference_history import trace
        for fault in ("late_denial", "late_change", "withdrawal"):
            with self.subTest(fault=fault):
                row = trace(fault, 7)
                self.assertEqual(row["retry"], "refused")
                self.assertEqual(row["retry_reason"], "stale preference approval" if fault != "withdrawal"
                                 else "expected current explicit long-term preference")
                self.assertEqual(row["working_review"], 4)
                self.assertEqual(row["resumed_review"], 2 if fault == "late_change" else 9 + 5)

    def test_control_rejects_duplicate_delivery(self):
        from scripts.audit_preference_history import trace
        row = trace("control", 7)
        self.assertTrue(row["first_packet"])
        self.assertEqual(row["retry"], "consumed")
        self.assertEqual(row["working_review"], 4)
        self.assertEqual(row["resumed_review"], 2)

    def test_counts_fingerprints_and_refusal_reasons_are_independently_checked(self):
        from scripts.audit_preference_history import CASES, summarize, trace
        rows = {case: trace(case, 6) for case in CASES}
        self.assertEqual(summarize(rows, 6), dict(recovered=1, consumed=2, refused=4,
                                                lost_after_timeout=1, work_available=7, daily_available=7))
        for case, field, value in (
            ("release", "first_reason", None), ("entry", "retry_packet", "changed"),
            ("revision", "first_reason", "approval unavailable"), ("control", "daily", True),
            ("late_change", "retry_reason", "approval unavailable"), ("late_denial", "retry_reads", [2, 2]),
            ("withdrawal", "working_review", 2), ("control", "resumed_review", 4),
            ("release", "retry_packet", "duplicate"), ("entry", "prefix", "unpaired"),
        ):
            with self.subTest(case=case, field=field), self.assertRaises(ValueError):
                summarize({**rows, case: dict(rows[case], **{field: value})}, 6)

    def test_run_verification_rejects_bad_resources_seed_or_observation(self):
        from scripts.audit_preference_history import validate
        row = dict(seed=11, measurements={"7": {"stories": []}}, wall_ns=100, cpu_ns=80, rss_kib=30)
        validate(row, row["measurements"], 11)
        for key, value in (("seed", 23), ("wall_ns", False), ("rss_kib", 0), ("cpu_ns", -1),
                           ("measurements", {"7": {}}), ("untracked", 1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate({**row, key: value}, row["measurements"], 11)
