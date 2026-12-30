"""Independent offline replay of the published CLAUSE75 observations."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from unittest import TestCase


ROOT = Path(__file__).resolve().parents[1] / "reports/s90-final/v3"
HASHES = {
    "controls.json": "1a5dc8009e2860aed2d5678823e7384a6c4487a5b1a269d1a0a521cdbe6abcab",
    "protocol.md": "86ffb6b576fe180a3e2644dd09d7e7f0ad862d266eea8498506e9d039df0646c",
    "results.json": "f93cf2eb89e393945a90bfaef64014c6212c207a1582e0154c872187953daac1",
}
SIDES = ("restricted", "allowed")
POLICIES = ("qualified", "clausal")
PATHS = ("live", "cold")
MATERIAL = ("pas", "recall", "shadow", "bounded")
OUTPUTS = ("life", "personal_evidence", *MATERIAL)


def visible(rows):
    """Use original row arrays, dropping superseded versions before hiding other speakers."""
    highest = {}
    for mid, version, *_ in rows:
        if version <= highest.get(mid, 0):
            raise ValueError("unexpected version sequence")
        highest[mid] = version
    approved = set()
    window = []
    for row in rows:
        mid, version, speaker, _, *parent = row
        if highest[mid] != version:
            continue
        if speaker != "user" or (parent and tuple(parent[0]) not in approved):
            window.append(None)
        else:
            approved.add((mid, version))
            window.append(row)
    return window


def locate(case, window):
    i, = [i for i, row in enumerate(window) if row and row[:2] == case["target"]]
    text, word = (s.encode("utf-16-le") for s in (window[i][3], case["word"]))
    start, = [n for n in range(0, len(text), 2) if text.startswith(word, n)]
    return [i, start // 2, (start + len(word)) // 2]


def flags(view, pred):
    decisions = [(ok, why) for p, ok, why in view["decisions"] if p == pred]
    origins = []
    for edge in view["links"]:
        i, start, end = edge["content"]
        if pred[0] == i and start <= pred[1] and end >= pred[2]:
            origins.append(edge["origin"])
    return dict(selected=bool(decisions), eligible=any(ok for ok, _ in decisions),
                covered=bool(origins), cross=any(o and o[0] != pred[0] for o in origins),
                local=any(o and o[0] == pred[0] for o in origins),
                personal_evidence=any(not why for _, why in decisions),
                life=any("outside_life" not in why for _, why in decisions),
                **{k: pred[0] in view["materials"][k] for k in MATERIAL})


class ClauseRecount(TestCase):
    @classmethod
    def setUpClass(cls):
        files = {}
        for key, expected in HASHES.items():
            raw = (ROOT / ("CLAUSE75-" + key)).read_bytes()
            if sha256(raw).hexdigest() != expected:
                raise ValueError("changed " + key)
            files[key] = raw
        cls.pairs = {c["name"]: c for c in json.loads(files["controls.json"])}
        cls.archive = json.loads(files["results.json"])
        cls.runs = cls.archive["runs"]

    def test_pins(self):
        self.assertEqual(self.archive["pins"], {k: h for k, h in HASHES.items() if k != "results.json"})
        self.assertEqual(self.archive["generated"], 0)
        self.assertEqual(len(self.archive["inputs"]), 112)
        self.assertEqual(len(self.pairs), 24)
        self.assertEqual(self.pairs.keys(), self.runs.keys())

    def test_versioned_utf16_and_reply_ancestry(self):
        rows = [["e", 1, "user", "我看了。"], ["c", 1, "user", "后来。", ["e", 1]],
                ["p", 1, "peer", "我看了。"], ["e", 2, "user", "🪁我看了。"]]
        window = visible(rows)
        self.assertEqual(window, [None, None, rows[-1]])
        self.assertEqual(locate(dict(word="看", target=["e", 2]), window), [2, 3, 4])
        with self.assertRaises(ValueError):
            locate(dict(word="看", target=["e", 1]), window)
        with self.assertRaises(ValueError):
            visible(rows + [rows[0]])

    def test_clock_and_calls(self):
        for policy in POLICIES:
            for path in PATHS:
                costs = []
                for name, pair in self.runs.items():
                    for side in SIDES:
                        rows = self.pairs[name][side]
                        deliveries = rows if path == "live" else rows[-1:]
                        for step, row in zip(pair[side][policy][path], deliveries, strict=True):
                            self.assertEqual(step["view"] is not None, row[2] == "user")
                            self.assertEqual(step["cost"][2], int(row[2] == "user"))
                            costs.append(step["cost"])
                n = len(costs)
                timing = dict(n=n, calls=sum(c[2] for c in costs))
                for i, clock in enumerate(("cpu", "wall")):
                    ns = sorted(c[i] for c in costs)
                    self.assertGreater(ns[0], 0)
                    timing[clock + "_rate"] = round(n * 1_000_000_000 / sum(ns), 2)
                    timing[clock + "_ms"] = [round(ns[(q*n-1)//100] / 1_000_000, 3) for q in (50, 95, 99)]
                self.assertEqual(timing, self.archive["timing"][policy][path])

    def test_all_visible_decisions_and_edges(self):
        counts = Counter()
        for name, pair in self.runs.items():
            for side in SIDES:
                for path in PATHS:
                    rows = self.pairs[name][side]
                    steps = [pair[side][policy][path] for policy in POLICIES]
                    for n, (before, after) in enumerate(zip(*steps, strict=True), 1):
                        window = visible(rows[:n] if path == "live" else rows)
                        a, b = before["view"], after["view"]
                        if not a:
                            self.assertIsNone(b)
                            continue
                        self.assertEqual(a["core"], b["core"])
                        self.assertEqual([d[:2] for d in a["decisions"]], [d[:2] for d in b["decisions"]])
                        for policy, view in zip(POLICIES, (a, b)):
                            decisions = view["decisions"]
                            counts[path, policy] += len(decisions)
                            self.assertCountEqual(view["life"], [p for p, _, r in decisions if "outside_life" not in r])
                            self.assertCountEqual(view["personal_evidence"], [p for p, _, r in decisions if not r])
                            for p, eligible, reasons in decisions:
                                self.assertTrue(eligible or reasons)
                                if flags(view, p)["covered"]:
                                    self.assertIn("restricted_span", reasons)
                            spans = [d[0] for d in decisions]
                            spans.extend(e[k] for e in view["links"] for k in ("origin", "content") if e[k])
                            for i, start, end in spans:
                                self.assertTrue(0 <= i < len(window) and window[i])
                                raw = window[i][3].encode("utf-16-le")
                                self.assertTrue(0 <= start < end <= len(raw)//2)
                                self.assertTrue(raw[2*start:2*end].decode("utf-16-le"))
                            for turns in view["materials"].values():
                                self.assertTrue(len(turns) == len(set(turns)) <= 3)
                                self.assertTrue(all(0 <= i < len(window)-1 and window[i] for i in turns))
                                self.assertLessEqual(sum(len(window[i][3].encode("utf-16-le")) for i in turns), 256)
        for policy in POLICIES:
            self.assertEqual((counts["live", policy], counts["cold", policy]), (390, 180))

    def test_all_paired_cells(self):
        for path in PATHS:
            groups = self.archive["summary"][path]
            self.assertEqual(set(groups), {"all", *(c["group"] for c in self.pairs.values())})
            for group, table in groups.items():
                names = sorted(n for n, c in self.pairs.items() if group in ("all", c["group"]))
                self.assertEqual(table["n"], len(names))
                scores = {}
                for n in names:
                    case = self.pairs[n]
                    for side in SIDES:
                        pred = locate(case, visible(case[side]))
                        for policy in POLICIES:
                            view = self.runs[n][side][policy][path][-1]["view"]
                            scores[n, side, policy] = flags(view, pred)

                eligible = [n for n in names if all(scores[n, side, p]["eligible"]
                                                     for p in POLICIES for side in SIDES)]
                self.assertEqual(eligible, table["eligible_pairs"])
                for key in (*SIDES, "matched"):
                    def included(n, policy, field):
                        if key == "matched":
                            return (n in eligible and scores[n, "allowed", policy][field]
                                    and not scores[n, "restricted", policy][field])
                        return scores[n, key, policy][field]

                    fields = OUTPUTS if key == "matched" else scores[names[0], key, POLICIES[0]].keys()
                    self.assertEqual(set(table[key]), set(fields))
                    for field in fields:
                        old, new = [[n for n in names if included(n, p, field)] for p in POLICIES]
                        self.assertEqual(table[key][field], dict(qualified=len(old), clausal=len(new),
                                         added=[n for n in new if n not in old],
                                         removed=[n for n in old if n not in new]))

    def test_initial_admission_and_later_restriction(self):
        # Only the final observation has labels. Earlier states describe visibility, not mistakes.
        removed, retained = [], []
        for name, case in self.pairs.items():
            history = []
            for n, step in enumerate(self.runs[name]["restricted"]["clausal"]["live"], 1):
                window = visible(case["restricted"][:n])
                if step["view"] and any(r and r[:2] == case["target"] for r in window):
                    history.append(locate(case, window) in step["view"]["personal_evidence"])
            self.assertEqual(history, sorted(history, reverse=True))
            if history[-1]:
                retained.append(name)
            elif history[0]:
                removed.append(name)
        self.assertCountEqual(removed, ["back-a", "back-b", "peer-b", "peer-d", "reply-a", "reply-b"])
        self.assertCountEqual(retained, ["back-c", "back-d", "time-a", "time-d", "if-c", "if-d"])

    def test_unlabelled_endpoint_changes(self):
        for path in PATHS:
            dropped = set()
            totals = Counter()
            for name, pair in self.runs.items():
                case = self.pairs[name]
                for side in SIDES:
                    target = tuple(locate(case, visible(case[side])))
                    events = {}
                    for policy in POLICIES:
                        view = pair[side][policy][path][-1]["view"]
                        self.assertCountEqual(view["life"], view["personal_evidence"])
                        events[policy] = set(map(tuple, view["personal_evidence"]))
                        totals[policy] += len(events[policy])
                    self.assertLessEqual(events["clausal"], events["qualified"])
                    for p in events["qualified"] - events["clausal"] - {target}:
                        dropped.add((name, side, p))
            self.assertEqual(dropped, {("report-a", "restricted", (0, 12, 14)),
                                       ("reply-a", "allowed", (17, 1, 2)),
                                       ("reply-b", "allowed", (47, 1, 2))})
            self.assertEqual(tuple(totals[p] for p in POLICIES), (106, 90) if path == "live" else (96, 82))

    def test_cold_divergence(self):
        for name, pair in self.runs.items():
            for side in SIDES:
                for paths in pair[side].values():
                    live, cold = (paths[k][-1]["view"] for k in PATHS)
                    if name in ("edit-c", "edit-d"):
                        self.assertEqual({e["reason"] for e in cold["links"]}, {"continuity_unknown"})
                        self.assertTrue(all(e["origin"] is None for e in cold["links"]))
                        self.assertFalse(cold["personal_evidence"] or cold["life"] or any(cold["materials"].values()))
                    else:
                        self.assertEqual(live, cold)
