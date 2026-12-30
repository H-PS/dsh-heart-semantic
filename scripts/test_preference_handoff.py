from copy import deepcopy
from unittest import TestCase

from scripts import audit_preference_handoff as audit
from scripts.replay_personality_recovery import digest


class HandoffTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {fault: audit.trial(fault, 7) for fault in audit.CASES}

    def test_ablation_is_specific_and_no_arm_reissues(self):
        summary = audit.score(self.rows, 7)
        self.assertEqual(summary["stale"], dict(continuous=0, restored=0, drop_denials=1, drop_revisions=1))
        self.assertEqual(summary["duplicates"], 0)
        self.assertEqual(summary["work_and_override"], 12)
        self.assertEqual(summary["legitimate_fresh"], 4)
        self.assertEqual(summary["restored_matches"], 3)

    def test_correct_total_with_swapped_failures_is_rejected(self):
        rows = deepcopy(self.rows)
        for name in ("late_denial", "late_change"):
            arms = rows[name]["arms"]
            arms["drop_denials"], arms["drop_revisions"] = arms["drop_revisions"], arms["drop_denials"]
        with self.assertRaises(ValueError):
            audit.score(rows, 7)

    def test_unexpected_reply_reads_and_identity_change_are_rejected(self):
        for event, field, value in (("retry", "packet", "wrong"), ("work", "reads", []),
                                    ("override", "source", 2), ("fresh", "packet", "wrong")):
            with self.subTest(event=event):
                rows = deepcopy(self.rows)
                rows["control"]["arms"]["restored"][event][field] = value
                with self.assertRaises(ValueError):
                    audit.score(rows, 7)

    def test_seed_timing_and_aggregate_are_independently_verified(self):
        from unittest.mock import patch

        with patch.object(audit, "COUNTS", (7,)):
            panel = {"7": dict(stories=self.rows, summary=audit.score(self.rows, 7))}
            run = dict(seed=11, observations=panel, rss_kib=25, wall_ns=100, cpu_ns=80,
                       child_cpu_ns=70, child_rss_kib=28,
                       restore_ns={"7": [1, 3, 2]})
            run["reopened"] = {f"7/{name}": dict(wrong_pin_denied=True, result=digest(row["arms"]["continuous"]))
                               for name, row in self.rows.items()}
            audit.validate(run, panel, 11)
            altered = deepcopy(run)
            altered["reopened"]["7/control"]["wrong_pin_denied"] = 1
            with self.assertRaises(ValueError):
                audit.validate(altered, panel, 11)
            with self.assertRaises(ValueError):
                audit.validate(dict(run, reopened={}), panel, 11)
            for changes in (dict(seed=True), dict(cpu_ns=0), dict(wall_ns=False), dict(rss_kib=-1),
                            dict(child_cpu_ns=False), dict(child_rss_kib=0),
                            dict(restore_ns={"7": [1, 2]}), dict(restore_ns={"7": [1, False, 3]}),
                            dict(restore_ns={"7": [1, 2, 101]})):
                with self.assertRaises(ValueError):
                    audit.validate(dict(run, **changes), panel, 11)
            bad = deepcopy(panel)
            bad["7"]["summary"]["duplicates"] = 1
            with self.assertRaises(ValueError):
                audit.validate(dict(run, observations=bad), bad, 11)

    def test_independent_reader_rejects_a_swapped_head(self):
        from s90_integrated.schema import ContractError

        copies = {}
        reference = {name: audit.trial(name, 7, copies=copies) for name in audit.CASES}
        payloads = {name: value[0] for name, value in copies.items()}
        heads = {name: value[1] for name, value in copies.items()}
        replies = audit.reopen(payloads, heads.__getitem__)
        for name, row in reference.items():
            result = replies["7/" + name]
            self.assertIs(result["wrong_pin_denied"], True)
            self.assertEqual(result["result"], digest(row["arms"]["continuous"]))
        heads["7/late_denial"] = heads["7/late_change"]
        with self.assertRaisesRegex(ContractError, "stale personality head"):
            audit.reopen(payloads, heads.__getitem__)
