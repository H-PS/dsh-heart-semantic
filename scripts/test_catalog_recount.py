"""Count the two case-27 matrices without importing the planner or its replay."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from unittest import TestCase


def expected_panel(exact):
    trace = []
    lengths = Counter()
    for name, version, text in (("canonical", 1, "Ａé🙂"), ("canonical", 2, "Ａé🙂"),
                                ("compatibility", 1, "Aé🙂")):
        for offered in range(8):
            for goals in range(1, 16):
                # Bits: normalize, measure, count. NFC v2 can count on its own.
                need_size = bool(goals & 12)
                need_count = bool(goals & 2 and version == 1)
                needed = 1 + 2 * need_size + 4 * need_count
                row = [name, version, offered, goals]
                if (offered == needed if exact else offered & needed == needed):
                    # The two independent observers follow provider name order.
                    steps = [name] + ["codepoints"] * need_count + ["utf16"] * need_size
                    values = {"normalized": text, "points": len(text), "units": 4, "fits": True}
                    row.extend([steps, {k: v for i, (k, v) in enumerate(values.items()) if goals & 1 << i}])
                    lengths[len(steps)] += 1
                else:
                    row.append(None)
                    lengths[0] += 1
                trace.append(row)
    return lengths, sha256(json.dumps(trace, sort_keys=True).encode()).hexdigest()


class CatalogRecount(TestCase):
    def test_archived_steps_and_exact_result_traces(self):
        folder = Path(__file__).resolve().parents[1] / "reports/s90-final/v3"
        for exact, prefix, expected in ((False, "panel", [272, 20, 56, 12]),
                                        (True, "approvals", [315, 5, 28, 12])):
            counts, trace = expected_panel(exact)
            self.assertEqual([counts[i] for i in range(4)], expected)
            for revision in (36, 43):
                report = json.loads((folder / f"CAPABILITY31-r{revision}.json").read_bytes())
                keys = [prefix] if exact else [prefix, "guarded_panel"]
                if revision == 43:
                    keys.append("immediate_" + prefix)
                for key in keys:
                    with self.subTest(revision=revision, key=key):
                        panel = report[key]
                        self.assertEqual(panel["cases"], sum(counts.values()))
                        self.assertEqual([panel["denied"], *panel["steps"]], expected)
                        self.assertEqual(panel["dispatches"], sum(k*v for k, v in counts.items()))
                        self.assertEqual(panel["trace_sha256"], trace)
