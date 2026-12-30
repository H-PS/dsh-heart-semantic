"""Recount the R56 and R57 process evidence without importing either catalog."""
from copy import deepcopy
import json
from pathlib import Path
from unittest import TestCase

REPORTS = Path(__file__).resolve().parents[1] / "reports/s90-final/v3"


class PublicationAudit(TestCase):
    def test_calibration_requires_absence_of_intermediate_dispatch(self):
        from scripts.audit_catalog_publication import compare
        cases = [
            ("revoke", 7, False, [2, 0, 2], "replay"),
            ("none", 7, True, [2, 2, 2], "unchanged"),
            ("upgrade", 0, True, [0, 0, 0], "confirm"),
            ("uninstall", 3, False, [0, 0, 0], "blocked"),
        ]
        old, new = [], []
        for change, mask, immediate, steps, recovery in cases:
            old.append(dict(change=change, mask=mask, immediate=immediate, steps=steps,
                            restart=recovery in ("unchanged", "confirm")))
            new.append(dict(change=change, mask=mask, immediate=immediate, steps=steps,
                            recovery=recovery, exit=[0, 0] if change == "none" else [83, 83]))
        keys = {(c, m, a) for c, m, a, *_ in cases}
        result = compare(old, new[::-1], keys)
        self.assertEqual(result["steps"], {"valid": [2, 2, 2], "stale": [2, 0, 2]})
        for index, changes in [(0, dict(steps=[2, 1, 2])), (1, dict(exit=[False, False])),
                               (2, dict(recovery="replay")), (3, dict(mask=7)),
                               (3, dict(immediate=0))]:
            wrong = deepcopy(new)
            wrong[index].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                compare(old, wrong, keys)
        with self.assertRaises(ValueError):
            compare(old, new + new[:1], keys)

    def test_archived_protocols_and_costs(self):
        from scripts.audit_catalog_publication import audit
        summary = audit()
        self.assertEqual(summary["steps"], {"valid": [32]*3, "stale": [12, 0, 12]})
        self.assertEqual(summary["recoveries"], dict(blocked=36, confirm=6, replay=6, unchanged=16))
        self.assertEqual(summary["profiles"], 6)
        self.assertEqual(summary["observations"], 1200)

    def test_measurement_integrity(self):
        from scripts.audit_catalog_publication import costs
        doc = json.loads((REPORTS/"CATALOG-ANCHOR-r57.json").read_bytes())
        for field, value in [("cpu_ms", [1.]*100), ("wall_ms", [True]*100),
                             ("p_cpu", [0, 1, 2]), ("per_second", 0)]:
            runs = deepcopy(doc["runs"])
            runs[0]["costs"]["intent:install"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                costs(runs, doc["proof"])
