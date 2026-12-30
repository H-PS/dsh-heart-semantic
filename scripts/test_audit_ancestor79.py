"""Protocol fixtures only. Do not load or exercise either consumer."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from unittest import TestCase

from scripts import audit_ancestor79 as audit
from scripts import recount_ancestor79 as offline
from scripts.test_recount_restore77 import invented_step
from scripts.recount_restore77 import digest


def invented_record():
    runs, views, index = {}, [], {}
    for i, (name, case) in enumerate(offline.cases().items()):
        runs[name] = dict(order=list(offline.order(i)))
        for arm, v in offline.VERSIONS.items():
            steps = []
            for n in range(1, len(case["rows"])+1):
                step = invented_step(case["rows"][:n])
                view = step.pop("view")
                stable = digest(view)
                if stable not in index:
                    index[stable] = len(views)
                    views.append(view)
                version = None if view is None else "report-continuity/" + str(v)
                steps.append(dict(step, view=index[stable], version=version, stable=stable))
            runs[name][arm] = dict(live=steps, restored=deepcopy(steps[-1]), pin=digest(i),
                                   checkpoint=[5, 6, 0], restore=[9, 10, 0], switched=[4, 5, 0],
                                   switch_result="ContractError", size=i+1)
    files = dict.fromkeys(offline.prior.RUNTIME | {"s90_lanes/integration/association.py"}, digest(None))
    files.update({n: sha256((offline.ROOT / n).read_bytes()).hexdigest() for n in offline.SCORERS})
    header = dict(files=files, pins=offline.PINS, generated=0, peak_kib=1, python="test",
                  views=digest(views), runs=digest(runs))
    return dict(header=header, header_digest=digest(header), runs=runs, views=views,
                result=offline.recount(runs, views))


class Protocol(TestCase):
    def test_paired_inputs_and_balanced_order(self):
        cases = offline.cases()
        first = Counter()
        for i, (_, case) in enumerate(cases.items()):
            first[case["side"], offline.order(i)[0]] += 1
            self.assertTrue(all(row["scope"] == "restore77" for row in case["rows"]))
        self.assertEqual(first, {(side, arm): 9 for side in offline.SIDES for arm in offline.VERSIONS})
        self.assertEqual(Counter(len(c["rows"]) for c in cases.values() if len(c["rows"]) >= 20),
                         {20: 2, 50: 2})

    def test_crosscheck_all_measurements_without_inference(self):
        rec = invented_record()
        offline.verify(rec)
        audit.crosscheck(rec)
        result = rec["result"]
        self.assertFalse(result["failures"] or result["other_materials"])
        for arm in offline.VERSIONS:
            self.assertEqual(result["timing"][arm]["live"]["n"], 256)
            self.assertEqual(result["timing"][arm]["restored"]["calls"], 36)
            self.assertEqual(len(result["scores"]["allow"][arm]["counts"]["unrecognized"]), 18)
            self.assertEqual(len(result["scores"]["block"][arm]["counts"]["invisible"]), 4)
        rec["result"]["scores"]["allow"]["verified"]["counts"]["pas"].append("store/allow")
        with self.assertRaisesRegex(ValueError, "target mismatch"):
            audit.crosscheck(rec)
        with self.assertRaisesRegex(ValueError, "recount failed"):
            offline.verify(rec)

    def test_materials_do_not_excuse_changed_core_or_pas_current(self):
        base = dict(consumer_version="report-continuity/10", arms={}, association=[], core="events",
                    pas=dict(current="原句", context=[], used_utf16=0, budget_utf16=128))
        changed = dict(base, consumer_version="report-continuity/11", arms={"recall": []},
                       association=[1], pas=dict(base["pas"], context=["内容"], used_utf16=2))
        self.assertEqual(audit.stable_fields(base), audit.stable_fields(changed))
        for bad in (dict(changed, core="other"), dict(changed, pas=dict(changed["pas"], current="别句")),
                    dict(changed, pas=dict(changed["pas"], budget_utf16=96))):
            self.assertNotEqual(audit.stable_fields(base), audit.stable_fields(bad))

    def test_missing_permission_parent_and_role_change_not_credited(self):
        for case in ("withdraw", "supersede", "speaker", "permission"):
            c = offline.cases()[case + "/block"]
            self.assertEqual(offline.prior.flags(c["rows"], c["target"], c["word"], {}), {"invisible"})
        case = offline.cases()["store/allow"]
        view = invented_step(case["rows"])["view"]
        view["materials"]["pas"] = [1]
        view["decisions"] = [[[1, 6, 7], True, ["outside_life"]]]
        expected = {"visible", "selected", "eligible", "vetoed", "pas"}
        self.assertEqual(offline.prior.flags(case["rows"], case["target"], case["word"], view), expected)
        view["decisions"][0][0] = [1, 4, 5]
        self.assertEqual(offline.prior.flags(case["rows"], case["target"], case["word"], view),
                         {"visible", "unrecognized", "pas"})

    def test_replay_and_policy_errors_are_independently_reported(self):
        rec = invented_record()
        key = "station/allow"
        r = rec["runs"][key]["verified"]
        r["live"][0]["stable"] = digest("bad")
        r["restored"]["full"] = digest("other")
        r["switch_result"] = "accepted"
        self.assertEqual(offline.recount(rec["runs"], rec["views"])["failures"],
                         {key: ["policy_switch/verified", "restore/verified", {"nonmaterial": [1]}]})
        with self.assertRaisesRegex(ValueError, "corrupt measurements"):
            offline.verify(rec)
        r["switched"][2] = 1
        with self.assertRaisesRegex(ValueError, "decode in checkpoint"):
            offline.recount(rec["runs"], rec["views"])

    def test_distinguish_actual_ancestor_from_other_branch(self):
        c = offline.cases()["two-branches/block"]
        view = invented_step(c["rows"])["view"]
        view["materials"]["recall"] = [0, 1, 2, 4]
        other = offline.other_materials(c, view)["recall"]
        self.assertEqual([(e["source"]["id"], e["ancestor"]) for e in other],
                         [("base", False), ("other", True), ("via0", True)])

    def test_conditional_denominators(self):
        controls = {"x/allow": dict(side="allow", kind="example"),
                    "y/allow": dict(side="allow", kind="example")}
        results = {"x/allow": dict(default={"pas"}, verified={"personal_evidence"}),
                   "y/allow": dict(default=set(), verified={"pas", "personal_evidence"})}
        scores = offline.summarize(controls, results)["allow"]
        self.assertEqual(scores["changes"]["pas"], dict(gained=["y/allow"], lost=["x/allow"]))
        self.assertEqual(scores["verified"]["with_evidence"]["pas"], ["y/allow"])
        self.assertEqual(scores["default"]["with_evidence"]["pas"], [])
