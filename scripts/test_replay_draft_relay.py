"""Functional paired replay and rejection of changed results or missing denominators."""
from copy import deepcopy
from unittest import TestCase

from scripts import replay_draft_relay as relay


class RelayComparison(TestCase):
    def test_panel_separates_late_and_already_written_cases(self):
        rows = list(relay.panel(False))
        self.assertEqual(len(rows), 58)
        self.assertEqual(len({(row[0], row[1]) for row in rows if row[1] != "complete"}), 54)
        self.assertEqual(sum(row[1] == "complete" for row in rows), 4)
        self.assertEqual(len({relay.digest(row) for row in rows}), 58)

    def test_calibration_transports_only_a_withdrawal(self):
        doc = relay.measure(smoke=True)
        evidence = doc["runs"][0]["evidence"]
        self.assertEqual(evidence["writes"], dict(local=4, cancel=3, ordinal=3, relay=2))
        self.assertEqual(evidence["late"], dict(local=2, cancel=1, ordinal=1, relay=0))
        self.assertEqual(evidence["cases"], 4)
        self.assertEqual(evidence["generation_calls"], 0)
        self.assertEqual([r["cut"] for r in evidence["rows"]], ["complete", "choice", "claimed", "written"])
        relay.verify(doc, evidence, smoke=True)

    def test_omission_swap_and_false_denominators_are_rejected(self):
        doc = relay.measure(smoke=True)
        evidence = doc["runs"][0]["evidence"]
        for change in (lambda x: x.update(host="PASS"), lambda x: x.update(inputs={}),
                       lambda x: x["runs"][0].update(seed=False),
                       lambda x: x["runs"][0]["evidence"]["rows"].reverse(),
                       lambda x: x["runs"][0]["evidence"]["late"].update(relay=False),
                       lambda x: x["runs"][0]["metrics"]["relay"].update(samples=4.0),
                       lambda x: x["runs"][0]["metrics"]["cancel"].update(cpu_p95_ms=0),
                       lambda x: x["runs"][0]["metrics"]["relay"].update(relay_bytes=0)):
            other = deepcopy(doc)
            change(other)
            with self.assertRaises(ValueError):
                relay.verify(other, evidence, smoke=True)

    def test_real_process_death_after_reservation_requires_final_veto(self):
        rows = relay.crash_panel()
        self.assertEqual([(r["exit"], r["unprotected"], r["relay"]) for r in rows],
                         [(41, "verified_local", "cancelled"), (42, "cancelled", "cancelled")])

    def test_checking_an_ordinal_does_not_cancel_an_existing_database_entry(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with relay.receiver() as remote:
            for cut in ("preview", "confirmed"):
                case = next(row for row in relay.panel(False) if row[1] == cut)
                for arm in ("ordinal", "relay"):
                    with self.subTest(cut=cut, arm=arm), TemporaryDirectory() as tmp:
                        outcome = relay.attempt(Path(tmp), arm, case, remote)[0]
                        self.assertEqual(outcome["status"], cut if arm == "ordinal" else "cancelled")
                        self.assertEqual(outcome["writes"], 0)
                        self.assertEqual(relay.expected(arm, cut), outcome)
