from copy import deepcopy
from unittest import TestCase

from s90_integrated.decoder import decode_dialogue, MODAL_ROUTE
from s90_lanes.argument import link, transfer57
from s90_lanes.eval.dataset import read_rows
from s90_lanes.eval.worker import measure
from s90_lanes.joint import api as joint
from s90_lanes.predicate import consensus, fusion
from scripts import structured_controls as arms


def option(role, left, right, score):
    return dict(role=role, predicate=[1, 9, 10], span=[1, left, right],
                confidence=score, evidence=[link._MARKER])


class RoleControl(TestCase):
    def test_greedy_is_distinct_from_masked_schedule_and_keeps_conflicts(self):
        p = dict(predicate=[1, 9, 10])
        items = [option("actor", 0, 5, .92), option("theme", 0, 2, .86),
                 option("location", 2, 5, .85), option("experiencer", 5, 7, .8),
                 option("time", 7, 8, .5)]
        snapshot = deepcopy(items)
        self.assertEqual({a["role"] for a in link.select_links(p, items)[0]},
                         {"theme", "location", "experiencer"})
        for rows in (items, items[::-1]):
            chosen, rejected, conflicts = arms.greedy(p, rows)
            self.assertEqual([a["role"] for a in chosen], ["actor"])
            self.assertEqual(len(rejected), 4)
            self.assertEqual(conflicts, ["actor"])
            self.assertEqual(chosen[0]["joint_score"], .92)
        self.assertEqual(items, snapshot)

    def test_conflict_includes_a_later_winner_touching_an_earlier_rejection(self):
        items = [option("actor", 0, 2, .99), option("location", 1, 4, .9),
                 option("time", 3, 5, .7)]
        p = dict(predicate=[1, 9, 10])
        self.assertEqual(arms.greedy(p, items)[2], ["actor", "time"])

    def test_gate_still_rechecks_evidence_without_history(self):
        p = dict(predicate=[1, 9, 10], confidence=.55)
        history = dict(option("theme", 1, 2, .93), span=[0, 1, 2],
                       evidence=[transfer57._SLOT])
        self.assertLess(joint._frame_confidence(p, [], []), joint.PREDICATE_THRESHOLD)
        for arm in ("no_joint", "no_feedback"):
            with arms.intervene(arm):
                self.assertEqual(joint._frame_confidence(p, [], []), .55)
                self.assertTrue(transfer57.requires_support(p, [history], [history]))
                self.assertEqual(joint._frame_confidence(p, [], []), .55)

    def test_restore_after_errors_or_unknown_arm(self):
        def functions():
            return (link._WINDOW, link.refine, link.select_links, transfer57.refine, transfer57.requires_support,
                    fusion.fuse, joint._infer_predicate_candidates, joint._frame_confidence)
        original = functions()
        for arm in arms.CONTROLS:
            with self.assertRaises(ArithmeticError), arms.intervene(arm):
                raise ArithmeticError
            self.assertEqual(functions(), original)
        with self.assertRaises(ValueError), arms.intervene("invalid"):
            self.fail("unknown intervention")


class Backfill(TestCase):
    def test_only_disjoint_local_endorsed_non_vetoed_intervals(self):
        spans = [[0, 1, 3], [0, 2, 4], [0, 3, 5], [0, 3, 4], [0, 5, 6],
                 [0, 6, 7], [1, 1, 3], [1, 3, 4], [1, 5, 6]]
        rows = [dict(span=p, score=.3, evidence=[consensus.ALT]) for p in spans]
        rows[0].update(evidence=["active"], score=.8)
        rows[4]["evidence"].append(consensus.DROP)
        votes = [dict(predicate=p, confidence=.76, arguments=[dict(span=[p[0], 0, 1])])
                 for p in spans + [[2, 3, 4]]]
        votes[2]["confidence"] = .91
        votes[5]["confidence"] = .49
        votes[6]["arguments"] = [dict(span=[0, 0, 1])]
        votes[7]["arguments"] = []
        votes[8]["confidence"] = .5
        before = deepcopy((rows, votes))
        result = arms.backfill(rows, votes[::-1])
        self.assertEqual(before, (rows, votes))
        self.assertEqual(result, arms.backfill(rows, votes))
        self.assertEqual([r["span"] for r in result], spans)
        self.assertEqual([i for i, r in enumerate(result) if rows[i] != r], [2, 8])
        for i in (2, 8):
            self.assertNotIn(consensus.ALT, result[i]["evidence"])
            self.assertEqual(result[i]["score"], votes[i]["confidence"])
            self.assertIn(arms.B_VOTE, result[i]["evidence"])


class TrainControls(TestCase):
    @classmethod
    def setUpClass(cls):
        train = read_rows("train")
        cls.panel = [train[i]["turns"] for i in (0, 60, 145)]
        cls.original = measure(cls.panel, route=MODAL_ROUTE)["outputs"]

    def test_predicate_intervention_removes_only_non_seeds_before_ranking(self):
        with arms.intervene("no_predicate") as counts:
            outputs = measure(self.panel, route=MODAL_ROUTE)["outputs"]
            self.assertEqual(counts["predicate_calls"], 3)
            self.assertGreater(counts["removed_predicates"], 0)
        self.assertEqual([len(o["candidates"]) for o in outputs], [4, 1, 2])
        for o, ref in zip(outputs, self.original):
            self.assertLess({tuple(c["predicate"]) for c in o["candidates"]},
                            {tuple(c["predicate"]) for c in ref["candidates"]})

    def test_argument_control_removes_expansion_at_proposal_stage(self):
        with arms.intervene("no_argument") as counts:
            outputs = [decode_dialogue(d, route=MODAL_ROUTE) for d in self.panel]
            self.assertEqual(counts["argument_calls"], 3)
        unwanted = {"link:boundary", "link:serial", "link:anchor", "subject:boundary"}
        self.assertTrue(all(not unwanted.intersection(a["evidence"])
                            for out in outputs for a in out["argument_candidates"]))
        self.assertTrue(any(a["span"][0] < a["predicate"][0]
                            for out in outputs for a in out["argument_candidates"]))

    def test_history_control_reaches_pool_before_selection(self):
        with arms.intervene("no_state") as counts:
            outputs = measure(self.panel, route=MODAL_ROUTE)["outputs"]
            self.assertEqual(counts["state_calls"], 3)
        for out, ref in zip(outputs, self.original):
            self.assertEqual(out["candidates"], ref["candidates"])
            self.assertTrue(out["argument_candidates"])
            for field in ("argument_candidates", "triples"):
                self.assertTrue(all(a["span"][0] == a["predicate"][0] for a in out[field]))

    def test_selection_controls_keep_full_input_and_no_leakage(self):
        for arm in ("no_joint", "no_feedback"):
            with arms.intervene(arm) as counts:
                outputs = measure(self.panel, route=MODAL_ROUTE)["outputs"]
                self.assertEqual(counts["frame_calls"], 31)
                self.assertEqual(counts["greedy_calls"], 31 if arm == "no_joint" else 0)
            for out, ref in zip(outputs, self.original):
                for field in ("candidates", "argument_candidates"):
                    self.assertEqual(out[field], ref[field])
        self.assertEqual(measure(self.panel, route=MODAL_ROUTE)["outputs"], self.original)

    def test_empty_lattice_does_not_recover_implicit_predicates(self):
        from unittest.mock import patch
        from s90_lanes.predicate import api
        with patch.object(api, "predict_candidates", return_value=[]), arms.intervene("no_predicate"):
            data = measure([self.panel[0]], route=MODAL_ROUTE)["outputs"][0]
        self.assertTrue(all(not v for v in data.values()))

    def test_train_vote_is_an_unsafe_negative_control(self):
        from scripts.audit_research_routes import risks
        row = read_rows("train")[0]
        with arms.intervene("fusion_bc") as counts:
            out = measure([row["turns"]], route=MODAL_ROUTE)["outputs"][0]
        self.assertEqual(counts["b_calls"], 1)
        self.assertEqual(counts["b_votes"], 1)
        self.assertEqual(self.original[0]["candidates"], out["candidates"])
        added = risks(row, out)["false_assertion"] - risks(row, self.original[0])["false_assertion"]
        self.assertEqual(added, {(2, 1, 2)})
        vote, = [e for e in out["events"] if tuple(e["predicate"]) in added]
        self.assertEqual(vote["status"], "unknown")
        self.assertIs(vote["memory_eligible"], False)
