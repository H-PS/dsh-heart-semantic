"""Training boundaries, role competition and paired accounting on synthetic inputs."""
from collections import Counter
from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import patch

from scripts import study_origin56 as study
from scripts.test_history48_probe import context
from scripts.test_research_origin55 import edge, example


def row(family="A", predicate="放", gap="在", factuality="asserted"):
    # A historical theme and a local complement, with a UTF-16 surrogate pair.
    end = 2 + len(predicate)
    start = end + len(gap)
    event = dict(predicate=[1, 2, end], factuality=factuality,
                 roles=dict(location=[1, start, start+1], theme=[0, 0, 1]))
    return dict(family=family, gold=dict(events=[event]),
                turns=[dict(speaker="甲", text="书"), dict(speaker="乙", text="🙂"+predicate+gap+"架")])


class OriginTransfer(TestCase):
    def test_argument_markers_are_not_all_locative(self):
        unsupported = [row(gap=m) for m in ("给", "交给", "向", "成为", "得", "变成", "因为", "由于", "造成")]
        self.assertFalse(study.learn(unsupported))
        self.assertFalse(study.learn([row(gap="放在"), row(gap="送到")]))
        self.assertEqual(study.learn([row(predicate="送到", gap="")]), {"送": 1})

    def test_utf16_out_of_bounds_and_split_surrogate(self):
        for span in ([1, 2, 88], [1, 1, 2], [-1, 2, 3]):
            with self.subTest(span=span), self.assertRaises(ValueError):
                study.text(row()["turns"], span)

    def test_full_writable_evidence_and_loss(self):
        event = dict(predicate=[1, 0, 1], arguments=[], memory_eligible=True,
                     source_span=[1, 1, 2], attribution={"reason": "asserted"})
        out = dict(events=[event])
        for change in (dict(source_span=None), dict(attribution={}), dict(retracted=True),
                       dict(arguments=[dict(role="location", span=[0, 0, 1])])):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "writable"):
                study.eligibility(dict(events=[dict(event, **change)]), out)
        self.assertEqual(study.eligibility(dict(events=[]), out), Counter(before=1, lost=1))

    def test_control_requires_correct_origin_and_denial(self):
        sample = next(r for r in study.probes() if r["kind"] == "withdraw")
        revision = dict(span=[2, 0, 7], confirmed=True)
        event = dict(predicate=[1, 1, 2], memory_eligible=False, arguments=[], retracted=True,
                     revision_provenance=revision, factuality="not_asserted", status="not_asserted")
        def score(**changes):
            out = {sample["id"]: dict(events=[dict(event, **changes)], triples=[])}
            return study.audit([sample], out)["withdraw_retracted"]
        self.assertEqual(score(), 1)
        self.assertEqual(score(status="asserted"), 0)
        self.assertEqual(score(factuality="asserted"), 0)
        self.assertEqual(score(revision_provenance=dict(revision, span=[1, 0, 1])), 0)
        self.assertEqual(score(revision_provenance=dict(revision, span=[2, 0, 2])), 0)

    def test_family_dedup_and_local_marker(self):
        self.assertEqual(study.learn([row(), row(), row(predicate="放进", gap=""), row("B")]),
                         Counter({"放": 2}))
        absent = row()
        del absent["gold"]["events"][0]["roles"]["theme"]
        elsewhere = row()
        elsewhere["gold"]["events"][0]["roles"]["location"] = [0, 0, 1]
        self.assertFalse(study.learn([absent, elsewhere, row(gap=""), row(factuality="possible")]))

    def test_transfer_requires_both_history_and_predicate_support(self):
        def decision(predicate, match):
            turns, candidates, roles = example(target=predicate)
            if match:
                roles.append(edge([1, 0, 1], "theme", [0, 4, 5]))
            original = deepcopy(roles)
            with patch.object(study.origin.old, "REFINE", return_value=roles):
                items = study.transfer(turns, candidates, [], context(2),
                                       stems=study.learn([row()]), weights={"bias": -1})
            self.assertEqual(roles, original)
            derived, = (i for i in items if study.origin.SOURCE in i["evidence"])
            return derived["confidence"]

        self.assertEqual(decision("放", True), .91)
        self.assertEqual(decision("放", False), 0.)
        self.assertEqual(decision("买", True), 0.)

    def test_inherited_replay_matches_frozen_controls(self):
        folder = study.origin.prior.REFERENCE.parent
        report = json.loads((folder / "STUDY56-inherited.json").read_bytes())
        target = json.loads((folder / "ORIGIN55-dev.json").read_bytes())
        self.assertEqual(report["calls"], (80 + len(list(study.probes()))) * len(study.ARMS))
        for arm in set(study.ARMS) & target["arms"].keys():
            for field, actual in report["arms"][arm]["dev"].items():
                self.assertEqual(actual, target["arms"][arm][field])
