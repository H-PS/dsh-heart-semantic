"""Offline verification of the paired transfer archive, with no runtime inference."""
from copy import deepcopy
from hashlib import sha256
import json
from math import ceil
from unittest import TestCase

from scripts import audit_transfer71 as audit

PIN = "75d304f312fb5a5d7103bcc83f5119bbd38525c6db1af0748b29bbe68baf233b"


class TransferArchive(TestCase):
    @classmethod
    def setUpClass(cls):
        raw = audit.ARCHIVE.read_bytes()
        if sha256(raw).hexdigest() != PIN:
            raise ValueError("changed transfer archive")
        cls.archive = json.loads(raw)
        cls.cases = audit.controls()

    def test_reproducible_comparison(self):
        audit.verify(self.archive)
        self.assertEqual(len(self.cases), 32)
        self.assertEqual(sum(c["restrict"] for c in self.cases.values()), 16)
        self.assertEqual(self.archive["inputs"]["scripts/audit_transfer71.py"],
                         "2444d7ac6f7a4422368c6b753e12ec15b592c6b20f7d0a3c2aeae6290057fd20")
        # No edits, expiry, withdrawal or duplicate delivery in this particular corpus.
        for run in self.archive["runs"].values():
            for output in run.values():
                self.assertEqual(output["cold"][0]["view"], output["live"][-1]["view"])

    @staticmethod
    def target(case, view):
        # Use raw UTF-16 byte offsets and original host rows. Each ID occurs once.
        i, = [j for j, r in enumerate(case["rows"]) if [r["id"], r["version"]] == case["target"]]
        row = case["rows"][i]
        raw, word = (s.encode("utf-16-le") for s in (row["text"], case["word"]))
        offset, = [k for k in range(0, len(raw), 2) if raw.startswith(word, k)]
        span = [i, offset // 2, (offset + len(word)) // 2]
        decisions = [d for d in view["decisions"] if d[0] == span]
        return {
            "selected": bool(decisions),
            "eligible": any(d[1] for d in decisions),
            "covered": any(e["content"][0] == i and e["content"][1] <= span[1] and
                           e["content"][2] >= span[2] for e in view["links"]),
            "personal_evidence": any(not d[2] for d in decisions),
            "life": any(p == span for p in view["life"]),
            **{k: i in view["materials"][k] for k in ("pas", "recall", "shadow", "bounded")},
        }

    def test_rebuild_every_paired_cell_from_last_observation(self):
        for path in ("live", "cold"):
            scores = {p: {n: self.target(self.cases[n], pair[p][path][-1]["view"])
                          for n, pair in self.archive["runs"].items()} for p in ("evidence", "qualified")}
            groups = self.archive["summary"][path]
            self.assertEqual(set(groups), {"all", "time", "condition", "reply", "after", "speaker"})
            for group, summary in groups.items():
                for bucket in ("restricted", "allowed"):
                    members = sorted(n for n, c in self.cases.items() if (group == "all" or c["group"] == group)
                                     and (bucket == "restricted") == c["restrict"])
                    counts = summary[bucket]
                    self.assertEqual(counts["n"], len(members))
                    self.assertEqual(counts["missed_core"],
                                     [n for n in members if not scores["evidence"][n]["selected"]])
                    for field in scores["evidence"][members[0]]:
                        old = [n for n in members if scores["evidence"][n][field]]
                        new = [n for n in members if scores["qualified"][n][field]]
                        self.assertEqual(counts[field], dict(evidence=len(old), qualified=len(new),
                                         added=[n for n in new if n not in old],
                                         removed=[n for n in old if n not in new]))

    def test_costs_include_peer_deliveries(self):
        for policy in ("evidence", "qualified"):
            for path, count, decodes in (("cold", 32, 32), ("live", 102, 99)):
                times = self.archive["timing"][policy][path]
                samples = [s["cost"] for pair in self.archive["runs"].values() for s in pair[policy][path]]
                self.assertEqual(len(samples), times["n"])
                self.assertEqual(times["n"], count)
                self.assertEqual(sum(item[2] for item in samples), times["calls"])
                self.assertEqual(times["calls"], decodes)
                for k, metric in enumerate(("cpu", "wall")):
                    ns = sorted(item[k] for item in samples)
                    self.assertEqual(times[metric+"_ms"], [
                        round(ns[ceil(count*p/100)-1] / 1_000_000, 3) for p in (50, 95, 99)])
                    self.assertEqual(times[metric+"_rate"], round(count * 1_000_000_000 / sum(ns), 2))

    def test_split_surrogate_and_forward_reference(self):
        case = self.cases["speaker-2"]
        for p in ([1, 1, 2], [4, 0, 1]):
            step = deepcopy(self.archive["runs"]["speaker-2"]["qualified"]["live"][-1])
            step["view"]["links"][0]["content"] = p
            with self.assertRaises(ValueError):
                audit.validate(case["rows"], step)

    def test_hidden_peer_cannot_be_material(self):
        step = deepcopy(self.archive["runs"]["speaker-3"]["qualified"]["cold"][0])
        step["view"]["materials"]["pas"] = [0]
        with self.assertRaisesRegex(ValueError, "material"):
            audit.validate(self.cases["speaker-3"]["rows"], step)

    def test_controls_require_zero_inferences(self):
        step = deepcopy(self.archive["runs"]["speaker-3"]["qualified"]["live"][0])
        step["cost"][2] = 1
        with self.assertRaisesRegex(ValueError, "calls"):
            audit.validate(self.cases["speaker-3"]["rows"][:1], step)

    def test_missing_delivery_or_changed_core(self):
        for mutation in ("omit", "drift"):
            runs = deepcopy(self.archive["runs"])
            steps = runs["reply-2"]["qualified"]["live"]
            if mutation == "omit":
                steps.pop(1)
            else:
                steps[0]["view"]["core"] = "changed"
            with self.assertRaisesRegex(ValueError, "delivery|core"):
                audit.recount(runs)

    def test_duplicate_or_contradictory_admission(self):
        for duplicate in (True, False):
            step = deepcopy(self.archive["runs"]["after-5"]["qualified"]["cold"][0])
            got = step["view"]["personal_evidence"]
            if duplicate:
                got.append(got[0])
            else:
                got.pop()
            with self.assertRaisesRegex(ValueError, "claim|admission"):
                audit.validate(self.cases["after-5"]["rows"], step)

    def test_summary_change(self):
        record = deepcopy(self.archive)
        record["summary"]["live"]["all"]["restricted"]["personal_evidence"]["qualified"] -= 1
        with self.assertRaisesRegex(ValueError, "recount"):
            audit.verify(record)
