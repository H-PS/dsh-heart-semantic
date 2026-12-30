"""Synthetic observations only. No decoder, predictions, or scoring labels go to the runtime."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from unittest import TestCase

from scripts import audit_lineage80 as audit
from scripts.test_recount_restore77 import invented_step


def record():
    runs = {}
    for i, (name, case) in enumerate(audit.cases().items()):
        runs[name] = dict(order=list(audit.order(i)))
        for arm, version in audit.VERSIONS.items():
            steps = []
            for n in range(1, len(case["rows"])+1):
                step = invented_step(case["rows"][:n])
                step["version"] = None
                if step["view"] is not None:
                    step["view"].update(emotion=[], self_reports=[])
                    step["version"] = "report-continuity/" + str(version)
                steps.append(step)
            runs[name][arm] = dict(live=steps, restored=deepcopy(steps[-1]), pin=audit.digest(i),
                                   checkpoint=[5, 6, 0], restore=[9, 10, 0], switched=[4, 5, 0],
                                   switch_result="ContractError", size=i+1)
    files = dict.fromkeys(audit.offline.RUNTIME | {"s90_lanes/integration/association.py"}, audit.digest(None))
    files.update({n: sha256((audit.ROOT / n).read_bytes()).hexdigest() for n in audit.SCORERS})
    header = dict(files=files, pins=audit.PINS, generated=0, peak_kib=1, python="test", runs=audit.digest(runs))
    return dict(header=header, header_digest=audit.digest(header), runs=runs, result=audit.recount(runs))


def admit(view, p):
    view.update(decisions=[[p, True, []]], arguments=[[]], personal_evidence=[p], life=[p],
                evidence=[dict(source=view["sources"][p[0]], dependencies=view["sources"][:p[0]], arguments=[])],
                emotion=[p], self_reports=[p])


class Lineage(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = record()

    def test_denominators_and_alternation(self):
        cases = audit.cases()
        self.assertEqual(Counter((k[-1], audit.order(i)[0]) for i, k in enumerate(cases)),
                         {(side, arm): 12 for side in "AB" for arm in audit.VERSIONS})
        self.assertEqual(Counter(c["expected"] for c in cases.values()), {"permit": 26, "suspend": 22})
        self.assertEqual(Counter(c["expected"] for c in cases.values() if c["mood"]), {"permit": 8, "suspend": 6})
        self.assertEqual(Counter(len(c["rows"]) for c in cases.values() if len(c["rows"]) >= 20), {20: 2, 50: 2})
        scores = self.fixture["result"]["scores"]
        self.assertEqual(len(scores["suspend"]["verified"]["invisible"]), 2)
        self.assertIn("off-topic/B", scores["permit"]["guarded"]["visible"])

    def test_header_integrity(self):
        rec = deepcopy(self.fixture)
        rec["runs"]["market/A"]["verified"]["live"][0]["cost"][0] += 1
        with self.assertRaisesRegex(ValueError, "corrupt observations"):
            audit.verify(rec)
        rec["header"]["runs"] = audit.digest(rec["runs"])
        rec["header"]["files"]["scripts/audit_lineage80.py"] = audit.digest("old")
        rec["header_digest"] = audit.digest(rec["header"])
        with self.assertRaisesRegex(ValueError, "changed scorer"):
            audit.verify(rec)

    def test_all_paths_and_corruption(self):
        audit.verify(self.fixture)
        self.assertFalse(self.fixture["result"]["technical"] or self.fixture["result"]["exposed"])
        for arm in audit.VERSIONS:
            timing = self.fixture["result"]["timing"][arm]
            self.assertEqual((timing["live"]["n"], timing["restored"]["n"]), (304, 48))
        rec = deepcopy(self.fixture)
        rec["result"]["scores"]["permit"]["verified"]["pas"].append("market/A")
        with self.assertRaisesRegex(ValueError, "recount failed"):
            audit.verify(rec)
        with self.assertRaisesRegex(ValueError, "target recount mismatch"):
            audit.crosscheck(rec)

    def test_control_is_not_suspended_before_revision(self):
        runs = deepcopy(self.fixture["runs"])
        step = runs["withdrawal/B"]["guarded"]["live"][2]
        step["view"].update(decisions=[[[2, 1, 2], True, ["uncertain"]]], arguments=[[]], life=[[2, 1, 2]])
        self.assertFalse(audit.recount(runs)["exposed"])

    def test_precise_utf16_and_wrong_event_on_same_source(self):
        rec = deepcopy(self.fixture)
        name = "race/B"
        steps = rec["runs"][name]["verified"]
        for step, p in ((steps["live"][1], [1, 9, 11]), (steps["live"][2], [1, 7, 8])):
            admit(step["view"], p)
        steps["restored"] = deepcopy(steps["live"][-1])
        rec["result"] = audit.recount(rec["runs"])
        audit.crosscheck(rec)
        scores = rec["result"]["scores"]["suspend"]["verified"]
        self.assertNotIn(name, scores["self_reports"])
        self.assertIn(name, scores["any_self_reports"])
        self.assertEqual(set(rec["result"]["exposed"][name]["verified"]), {"2", "3"})
        fields = audit.flags(audit.cases()[name], 2, steps["live"][1]["view"])
        self.assertTrue({"emotion", "self_reports", "life", "selected", "personal_evidence"} <= fields)

    def test_restore_switch_core_and_calls(self):
        runs = deepcopy(self.fixture["runs"])
        r = runs["market/A"]["verified"]
        r["live"][0]["view"]["core"] = audit.digest("changed")
        r["restored"]["full"] = audit.digest("other")
        r["switch_result"] = "accepted"
        self.assertEqual(audit.recount(runs)["technical"],
                         {"market/A": ["policy_switch/verified", "restore/verified", {"diagnostic": [1]}]})
        r["restore"][2] = 1
        with self.assertRaisesRegex(ValueError, "extra decode"):
            audit.recount(runs)

    def test_unbacked_or_duplicate_self_report(self):
        step = deepcopy(self.fixture["runs"]["market/A"]["verified"]["live"][-1])
        rows = audit.cases()["market/A"]["rows"]
        step["view"]["self_reports"].append([1, 1, 2])
        with self.assertRaisesRegex(ValueError, "unbacked report"):
            audit.check_step(rows, step, "verified")
        step["view"]["self_reports"].append([1, 1, 2])
        with self.assertRaisesRegex(ValueError, "repeated emotion"):
            audit.check_step(rows, step, "verified")
