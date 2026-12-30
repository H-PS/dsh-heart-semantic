"""Synthetic arithmetic checks only, no dialogue material needed."""
from unittest import TestCase

from scripts.blind42 import paired
from scripts.verify_blind42 import FREEZE, sign_p, verify


def observation(i, flag):
    emotional = i >= 11
    hit = bool(i % 3) if flag else bool(i % 4)
    chosen = hit or i % 2 == 0
    selected = chosen or i % 5 == 0
    life = i < 5 or 11 <= i < 32
    emotion = life and emotional
    return dict(dialogues=1, history=i < 7, emotional=emotional, role_only_error=False,
                exact_subject=hit, exact_singleton_subject=hit, singleton_subject=chosen,
                wrong=chosen and not hit, selected=selected, missing=not selected,
                empty=selected and not chosen, competing_subjects=False, reachable=selected,
                joint_reach=True, predicate_candidate=True, argument_candidate=True,
                life="tp" if life and hit else ("fn" if life else "tn"),
                emotion="tp" if emotion and hit else ("fn" if emotion else "tn"))


def synthetic():
    items = [(observation(i, False), observation(i, True)) for i in range(64)]
    return dict(protocol="blind42.subject.1", model_sha256="b"*64, freeze_sha256=FREEZE, rescored=5,
                totals=paired(items), groups={str(i): paired(items[i:i+8]) for i in range(0, 64, 8)},
                by_role=dict(actor=paired(items[:11]), experiencer=paired(items[11:])))


class AggregateValidation(TestCase):
    def test_paired(self):
        self.assertEqual(sign_p(3, 1), .625)
        self.assertEqual(sign_p(0, 0), 1.)
        self.assertEqual(sign_p(5, 5), 1.)
        self.assertEqual(sign_p(6, 0), .03125)
        self.assertEqual(verify(synthetic(), "b"*64)["scenes"], 64)

    def test_edits(self):
        for key, mutate in [
            ("freeze", lambda x: x.update(freeze_sha256="d"*64)),
            ("model", lambda x: x.update(model_sha256="e"*64)),
            ("subject PRF", lambda x: x["totals"]["candidate"]["target_subject"].update(f1=.7)),
            ("consumer PRF", lambda x: x["totals"]["state"]["emotion"]["all"].update(precision=.2)),
            ("paired p", lambda x: x["totals"]["paired"]["exact"].update(exploratory_two_sided_sign_p=.19)),
            ("paired exact", lambda x: x["totals"]["paired"]["exact"].update(added=True)),
            ("groups/", lambda x: x["groups"].update({"0": x["groups"]["8"]})),
            ("reach", lambda x: x["by_role"]["actor"]["candidate"].update(joint_reach=0)),
        ]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                report = synthetic()
                mutate(report)
                verify(report, "b"*64)
