from copy import deepcopy
from unittest import TestCase


class IndexedStudy(TestCase):
    def test_paired_replay_and_cost_integrity(self):
        from scripts import replay_indexed_evolution as study
        from scripts.paired_projection import verify_samples
        result, data = study.measure(11, True, False)
        check, _ = study.measure(23, True, True)
        self.assertEqual(result, check)
        self.assertEqual([r["transitions"] for r in result["lengths"]], [7, 13, 37, 109])
        self.assertEqual(len(result["decisions"]), 10)
        self.assertEqual([r["pending"] for r in result["controls"]], [1, 0, 0, 0])
        verify_samples(data, study.counts(True))
        for edit in (lambda d: d.pop("252:first:index"),
                     lambda d: d["252:first:index"]["cpu_ms"].pop(),
                     lambda d: d["252:first:index"]["wall_ms"].append(False),
                     lambda d: d["252:first:index"].update(per_second=1),
                     lambda d: d["14:repeat:parent"].update(p_cpu=[1, 1, 1])):
            changed = deepcopy(data)
            edit(changed)
            with self.assertRaises(ValueError):
                verify_samples(changed, study.counts(True))
