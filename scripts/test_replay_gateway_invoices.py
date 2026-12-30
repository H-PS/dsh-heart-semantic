"""Independent expectations for the invoice study and process controls."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from scripts import replay_gateway_invoices as study


class Controls(TestCase):
    def test_crash_before_or_after_progress_commit(self):
        cuts = study.crash_controls()
        self.assertEqual([c["exit"] for c in cuts], [51, 52, 53])
        self.assertEqual([c["old_read"] for c in cuts], ["prior", "denied", "denied"])
        self.assertTrue(all(c["recovered"] == "unknown" and c["repeat_calls"] == 0 for c in cuts))

    def test_issued_partial_and_withdrawn_controls(self):
        for family in study.FAMILIES:
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                study.prepare(root, family)
                with study.open_gateway(root, family, []) as gateway:
                    ledger = study.billing.ledger_epoch(gateway)
                    for reason in study.REASONS:
                        path = root/reason
                        creation = study.billing.provision(path, gateway)
                        controls = study.controls(family, ledger, creation)
                        self.assertEqual(set(controls), set(study.REASONS))
                        data = controls[reason]
                        with self.subTest(family=family, reason=reason):
                            original = deepcopy(data)
                            result = study.observe("journal", gateway, path, creation, data)[0]
                            self.assertEqual(study.expected(family, reason), result)
                            self.assertEqual(data, original)

    def test_panel_and_isolated_ablations(self):
        panel = list(study.panel(False))
        self.assertEqual(len(set(panel)), 195)
        self.assertEqual(len(panel), 195)
        self.assertEqual(len(study.ARMS), 6)
        checks = {"ledger": {"no_epoch"}, "billing": {"no_epoch"}, "position": {"last"},
                  "provider": {"last"}, "version": {"last"}, "unattested": {"replica"},
                  "old_clock": {"replica", "no_memory"}, "old_head": {"replica", "no_memory"},
                  "replaced_head": {"replica", "no_memory"}, "gap": {"replica", "no_memory"}}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            study.prepare(root, "skipped")
            with study.open_gateway(root, "skipped", []) as gateway:
                for i, (reason, exposed) in enumerate(checks.items()):
                    outcomes = study.compare(root, gateway, "skipped", reason, i)[0]
                    self.assertEqual({a for a, view in outcomes.items()
                                      if view != "denied" and view[2] is not None}, exposed)

    def test_smoke_runs_real_recovery_and_retains_missed_costs(self):
        run = study.worker(11, True)
        proof = run["evidence"]
        self.assertEqual(proof["cases"], 4)
        self.assertEqual(proof["counts"]["receipt"]["late_exact"], 0)
        self.assertEqual(proof["counts"]["journal"]["late_exact"], 3)
        self.assertEqual(proof["counts"]["journal"]["exact"], 4)
        self.assertEqual(proof["calls"], 5)
        self.assertEqual(proof["repeats"], 0)

    def test_reject_coverage_drift_and_invalid_cost_metrics(self):
        run = study.worker(11, True)
        run.update(cold_ms=20, elapsed_ms=10000)
        doc = dict(study.SCOPE, runs=[run], inputs=study.inputs(), source_commit="a"*40)
        reference = run["evidence"]
        study.verify(doc, reference, True)
        for change in (
                lambda d: d["inputs"].pop("s90_lanes/gateway_invoice.py"),
                lambda d: d["runs"][0].update(seed=True),
                lambda d: d["runs"][0]["evidence"].update(calls=0),
                lambda d: d["runs"][0]["evidence"]["controls"].pop(),
                lambda d: d["runs"][0]["evidence"]["cuts"][0].update(old_read="denied"),
                lambda d: d["runs"][0]["metrics"]["receipt"].update(cpu_p95_ms=0),
                lambda d: d["runs"][0]["metrics"]["last"].update(samples=True),
                lambda d: d["runs"][0]["metrics"]["journal"].update(per_second=float("inf")),
                lambda d: d.update(external_calls=False)):
            modified = deepcopy(doc)
            change(modified)
            with self.assertRaises(ValueError):
                study.verify(modified, reference, True)
        forged = deepcopy(doc)
        forged["runs"][0]["evidence"]["counts"]["journal"]["late_exact"] = 0
        with self.assertRaises(ValueError):
            study.verify(forged, forged["runs"][0]["evidence"], True)
