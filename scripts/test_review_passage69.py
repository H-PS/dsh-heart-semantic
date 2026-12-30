"""Independent negative tests for the passage reviewer, with no decoder."""
from copy import deepcopy
from unittest import TestCase

from scripts import review_passage69 as review


def result(case):
    window = review.visible(case["rows"])
    refs = [dict(id=r["id"], version=r["version"], speaker=r["speaker"]) if r else None
            for r in window]
    pred = review.target(case, window)
    event = dict(predicate=pred, arguments=[], memory_eligible=True)
    i = pred[0]
    context = [dict(turn=i, text=window[i]["text"])]
    size = review.length(context[0]["text"])
    current = dict(text=window[-1]["text"], speaker="user")
    link = dict(earlier=pred, now=[len(window)-1, 2, 3])
    arm = dict(association=[link], context=context, used_utf16=size, sources=[refs[i].copy()])
    return dict(healthy=True, authorized=True, errors={}, selected="candidate", scope="passage69",
                sources=refs, consumer_version="report-continuity/7", engine_version="s90-engine/1.16.0",
                consumer_views=dict(core=dict(events=[event]), life=dict(events=[event])),
                pas=dict(current=current, budget_utf16=256, context=context, used_utf16=size),
                arms={k: deepcopy(arm) for k in review.FIELDS[2:]} |
                     dict(recall=dict(arm, association=[dict(basis="lexical")])),
                report_links=[], association=[link])


class PassageReview(TestCase):
    def setUp(self):
        self.cases = review.controls()["cases"]

    def test_independent_visibility(self):
        self.assertEqual(len(self.cases), 40)
        for case in self.cases.values():
            window = review.visible(case["rows"])
            pred = review.target(case, window)
            self.assertEqual(review.surface(window[pred[0]], pred), case["word"])
        self.assertIsNone(review.visible(self.cases["expired"]["rows"])[1])
        self.assertEqual([r["id"] for r in review.visible(self.cases["corrected"]["rows"])], ["t", "q"])

    def test_version_speaker_and_association(self):
        case = self.cases["edited"]
        out = result(case)
        self.assertTrue(review.inspect(case, out, "passage")["pas"])
        for field in ("version", "speaker", "coordinate", "association", "current", "engine"):
            update = deepcopy(out)
            if field == "version":
                update["arms"]["bounded"]["sources"][0]["version"] = 1
            elif field == "speaker":
                update["sources"][1] = update["sources"][0]
            elif field == "coordinate":
                update["pas"]["context"][0]["turn"] = 1
            elif field == "association":
                update["association"][0]["now"][1] = 1
            elif field == "current":
                update["pas"]["current"]["text"] += "。"
            else:
                update["consumer_version"] = "report-continuity/6"
            with self.assertRaises(ValueError):
                review.inspect(case, update, "passage")

    def test_boolean_version_cannot_impersonate_revision_one(self):
        case = self.cases["shift"]
        out = result(case)
        out["sources"][1]["version"] = True
        with self.assertRaisesRegex(ValueError, "identity"):
            review.inspect(case, out, "passage")

    def test_boolean_cost_or_claim_substitutes_are_rejected(self):
        case = self.cases["shift"]
        out = result(case)
        arm = out["arms"]["bounded"]
        arm.update(association=[], context=[], sources=[], used_utf16=False)
        with self.assertRaisesRegex(ValueError, "cost"):
            review.inspect(case, out, "passage")
        out = result(case)
        out["consumer_views"]["core"]["events"][0]["memory_eligible"] = "false"
        with self.assertRaisesRegex(ValueError, "claim"):
            review.inspect(case, out, "passage")

    def test_utf16_evidence(self):
        case = self.cases["new_paragraph"]
        out = result(case)
        link = dict(origin=[1, 7, 11], content=[0, 0, 6], reason="modal_backward")
        out["report_links"].append(link)
        self.assertEqual(review.inspect(case, out, "passage")["links"][0]["status"], "matched")
        link["origin"][1] = 8
        self.assertEqual(review.inspect(case, out, "passage")["links"][0]["status"], "other")
        link["origin"][1] = 2
        with self.assertRaises(UnicodeDecodeError):
            review.inspect(case, out, "passage")

    def test_cold_unavailable_caption_never_gets_cue_credit(self):
        case = self.cases["expired"]
        out = result(case)
        link = dict(origin=None, content=[0, 0, 6], reason="caption_unavailable")
        out["report_links"].append(link)
        self.assertEqual(review.inspect(case, out, "passage")["links"][0]["status"], "hidden")
        link["reason"] = "modal_backward"
        with self.assertRaisesRegex(ValueError, "unattributed"):
            review.inspect(case, out, "passage")

    def test_paired_exposure(self):
        row = dict(core="ref", selected=True, eligible=True, links=[], **dict.fromkeys(review.FIELDS, True))
        runs = {name: {p: {m: deepcopy(row) for m in review.PATHS} for p in review.POLICY}
                for name in self.cases}
        runs["second_line"]["passage"]["cold"].update(life=False, pas=False)
        stats = review.summarize(runs)["cold"]["passage"]["all"]
        self.assertEqual((stats["life_risk"], stats["life_removed"], stats["pas_exposed"],
                          stats["pas_removed"]), (23, 1, 26, 0))
        self.assertEqual((stats["expected_link"], stats["expected_match"]), (19, 0))
        links = runs["new_paragraph"]["passage"]["cold"]["links"]
        links.append(dict(origin=[1, 8, 11], content=[0, 0, 6], reason="modal_backward", status="matched"))
        with self.assertRaisesRegex(ValueError, "label drift"):
            review.summarize(runs)
        links.clear()
        runs["second_line"]["passage"]["cold"]["core"] = "drift"
        with self.assertRaisesRegex(ValueError, "claims"):
            review.summarize(runs)
        with self.assertRaisesRegex(ValueError, "sample"):
            review.summarize({})
