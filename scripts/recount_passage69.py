"""Offline set-based paired recount of the pinned 40 public passage controls.

The separate frozen reviewer checks link geometry. This audit consumes its
recorded per-target observations, with no decoder or reviewer imports.
"""
from hashlib import sha256
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1] / "reports/s90-final/v3"
HASHES = {
    "controls": "e4e1724884bbbf45b1880b5be52117f7f930ea3037bb1d5bf9be9e51558466b8",
    "results": "c41cbaa707ce4e345dbf422014cd7dc07d1079911700b288e4317502b0a8ba15",
}
FIELDS = ("life", "pas", "recall", "shadow", "bounded")


def load(name):
    raw = (ROOT / f"PASSAGE69-{name}.json").read_bytes()
    if sha256(raw).hexdigest() != HASHES[name]:
        raise ValueError(f"modified {name}")
    return json.loads(raw)


def targets(view, field):
    if any(type(row[field]) is not bool for row in view.values()):
        raise ValueError(f"invalid observation for {field}")
    return {key for key, row in view.items() if row[field]}


def paired(allowed, before, after):
    return {
        "risk_blocked": sorted(before - after - allowed),
        "risk_added": sorted(after - before - allowed),
        "allowed_lost": sorted((before - after) & allowed),
        "allowed_recovered": sorted((after - before) & allowed),
        "still_exposed": sorted((after & before) - allowed),
        "unavailable": sorted(allowed - after),
    }


def recount(doc, result):
    runs = result["runs"]
    arms = set(doc["arms"])
    paths = {"live", "cold"}
    if (runs.keys() != doc["cases"].keys() or any(v.keys() != arms for v in runs.values())
            or any(w.keys() != paths for v in runs.values() for w in v.values())):
        raise ValueError("unexpected observation grid")
    labels = {k: doc["expectations"][case["group"]] for k, case in doc["cases"].items()}
    groups = {g: {k for k, v in doc["cases"].items() if v["group"] == g}
              for g in doc["expectations"]}
    groups["all"] = set(labels)
    positive = {k for k, v in labels.items() if v["diagnostic"] == "covered"}
    negative = {k for k, v in labels.items() if v["diagnostic"] == "uncovered"}
    allowed = {f: {k for k, v in labels.items() if v["allow_life" if f == "life" else "allow_material"]}
               for f in FIELDS}
    summary, changes = {}, {}
    for path in paths:
        views = {arm: {k: v[arm][path] for k, v in runs.items()} for arm in arms}
        fields = {arm: {f: targets(view, f) for f in (*FIELDS, "eligible", "selected")}
                  for arm, view in views.items()}
        changes[path] = {f: paired(allowed[f], fields["journal"][f], fields["passage"][f])
                         for f in FIELDS}
        summary[path] = {}
        for arm, view in views.items():
            statuses = {k: {e["status"] for e in v["links"]} for k, v in view.items()}
            observed = dict(fields[arm], covered={k for k, s in statuses.items() if s},
                            matched={k for k, s in statuses.items() if "matched" in s},
                            hidden={k for k, s in statuses.items() if "hidden" in s})
            summary[path][arm] = {}
            for group, members in groups.items():
                n = {f: len(keys & members) for f, keys in observed.items()}
                n["n"] = len(members)
                if members & positive:
                    n["expected_link"] = len(members & positive)
                    n["expected_match"] = len(members & positive & observed["matched"])
                if members & negative:
                    n["unexpected_cover"] = len(members & negative & observed["covered"])
                for f in FIELDS:
                    if members - allowed[f]:
                        n[f+"_risk"] = len(members - allowed[f])
                        n[f+"_exposed"] = len((members - allowed[f]) & observed[f])
                    if members & allowed[f]:
                        available = members & allowed[f] & fields["local"][f]
                        n[f+"_available"] = len(available)
                        n[f+"_removed"] = len(available - observed[f])
                summary[path][arm][group] = n
    if json.dumps(summary, sort_keys=True) != json.dumps(result["summary"], sort_keys=True):
        raise ValueError("summary mismatch")
    return changes


class RecountTests(unittest.TestCase):
    def setUp(self):
        self.doc, self.record = load("controls"), load("results")

    def test_equal_counts_can_mask_swaps(self):
        diff = paired({"a", "b"}, {"a", "c"}, {"b", "d"})
        self.assertEqual(diff["risk_blocked"], ["c"])
        self.assertEqual(diff["risk_added"], ["d"])
        self.assertEqual(diff["still_exposed"], [])
        self.assertEqual(diff["allowed_lost"], ["a"])
        self.assertEqual(diff["allowed_recovered"], ["b"])

    def test_replay_and_mixed_targets(self):
        changes = recount(self.doc, self.record)
        live = changes["live"]
        self.assertIn("second_sentence", live["pas"]["risk_blocked"])
        self.assertNotIn("second_sentence", live["life"]["risk_blocked"])
        self.assertIn("opening", live["life"]["risk_blocked"])
        self.assertNotIn("opening", live["pas"]["risk_blocked"])
        self.assertEqual(changes["cold"]["life"]["unavailable"], ["corrected"])

    def test_miscounted_group(self):
        self.record["summary"]["live"]["passage"]["direct"]["life_removed"] = 1
        with self.assertRaisesRegex(ValueError, "summary mismatch"):
            recount(self.doc, self.record)

    def test_unknown_observation(self):
        self.record["runs"]["actual"]["local"]["cold"]["life"] = 1
        with self.assertRaisesRegex(ValueError, "invalid observation"):
            recount(self.doc, self.record)


if __name__ == "__main__":
    print(json.dumps(recount(load("controls"), load("results")), sort_keys=True, indent=2))
