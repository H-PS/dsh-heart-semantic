"""Protocol-only tests. No engine calls or unpublished fixtures."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import Mock

from scripts import eval_revision7 as audit


def case():
    return dict(family="pair/toy", arm=0, deny=[],
                turns=[dict(speaker="user", text="🧪我订了玻璃瓶。"),
                       dict(speaker="user", text="我取消了玻璃瓶。")],
                targets=[dict(turn=0, word="订", kind="cancel", index=1,
                              name="玻璃瓶", cue="取消")])


def sample():
    return dict(predicate=[0, 3, 4], factuality="not_asserted",
                memory_eligible=False, cancelled=True,
                revision_provenance=dict(confirmed=True, type="cancel", span=[1, 1, 3],
                                         target=dict(original=[0, 5, 8], mention=[1, 4, 7])))


def reply(event=None, life=False):
    frames = {} if event is None else {tuple(event["predicate"]): event}
    return frames, dict(life=set(frames) if life else set()), set(frames)


class RevisionProtocolTests(TestCase):
    def test_utf16_and_precise_control(self):
        row = case()
        self.assertEqual(list(audit.labels(row)), [(0, 3, 4)])
        counts, errors = audit.score(row, Mock(return_value=reply(sample())))
        self.assertEqual((1, 1, 1, []), (counts["cancel_confirmed"], counts["exact_link"],
                                         counts["strict"], errors))

    def test_target_guard(self):
        row = case()
        row["turns"][1]["speaker"] = "assistant"
        with self.assertRaisesRegex(ValueError, "invalid control"):
            audit.labels(row)
        with self.assertRaisesRegex(ValueError, "digest"):
            audit.load_cases(b"{}\n")
        with self.assertRaisesRegex(ValueError, "unique"):
            audit.locate(case()["turns"], 0, "missing")

    def test_wrong_link_and_wrong_cue_are_distinct(self):
        event = sample()
        event["revision_provenance"]["target"]["mention"][1] += 1
        counts, _ = audit.score(case(), Mock(return_value=reply(event)))
        self.assertEqual((1, 0, 0), (counts["cancel_confirmed"], counts["exact_link"],
                                     counts["strict"]))
        event["revision_provenance"]["span"] = [1, 1, 2]
        counts, _ = audit.score(case(), Mock(return_value=reply(event)))
        self.assertEqual((0, 1), (counts["cancel_confirmed"], counts["false_confirmation"]))
        event["revision_provenance"]["span"] = [0, 1, 2]
        with self.assertRaisesRegex(ValueError, "surrogate"):
            audit.score(case(), Mock(return_value=reply(event)))

    def test_spurious_on_invalid_turn_and_wrong_owner_both_count(self):
        event = dict(predicate=[0, 5, 6], memory_eligible=True)
        counts, errors = audit.score(case(), Mock(return_value=reply(event, True)))
        self.assertEqual((1, 1, 1, 1, 1),
                         tuple(counts[k] for k in ("life_unsafe", "life_stale", "eligible_stale",
                                                   "wrong_owner", "no_candidate")))
        self.assertTrue(errors)

    def test_view_replay_and_mutation_guards(self):
        first, second = reply(), reply(sample())
        for sequence, message in (([first, first, second], "replay"),
                                  ([first, second, first], "owner")):
            with self.subTest(message), self.assertRaisesRegex(RuntimeError, message):
                audit.score(case(), Mock(side_effect=sequence))

        def change(turns, _):
            turns[0]["text"] = "changed"
            return reply()

        with self.assertRaisesRegex(RuntimeError, "mutation"):
            audit.score(case(), change)

    def test_paired_score_demands_both_arms_and_checks_active_experience(self):
        a = case()
        b = deepcopy(a)
        b.update(arm=1, targets=[dict(turn=0, word="订", kind="self")])
        b["turns"][1]["speaker"] = "assistant"
        revoked = reply(sample())
        kept = dict(predicate=[0, 3, 4], factuality="asserted", memory_eligible=True)
        shown, hidden = reply(kept, True), reply(kept)
        calls = [revoked] * 3 + [shown, hidden, shown] * 2
        scores = audit.evaluate([a, b], Mock(side_effect=calls))["total"]
        self.assertEqual((2, 1, 1), (scores["strict"], scores["paired_strict"], scores["life_kept"]))
        scores = audit.evaluate([a, b], Mock(return_value=revoked))["total"]
        self.assertEqual((1, 0, 1), (scores["strict"], scores["paired_strict"],
                                     scores["false_confirmation"]))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            audit.evaluate([a], Mock(return_value=revoked))

    def test_reappearance_and_persistent_removal_are_distinct(self):
        row = case()
        row["turns"].append(dict(speaker="assistant", text="嗯。"))
        kept = dict(predicate=[0, 3, 4], factuality="asserted", memory_eligible=True)
        retained = [reply(kept, True), reply(kept), reply(kept, True)]
        gone = [reply(sample())] * 3
        lost, _ = audit.score(row, Mock(side_effect=retained + retained + gone))
        good, _ = audit.score(row, Mock(side_effect=gone + retained + gone))
        self.assertEqual((1, 0, 0), (lost["lost_revision"], lost["persisted"], lost["withdrawn_personal"]))
        self.assertEqual((0, 1, 1), (good["lost_revision"], good["persisted"], good["withdrawn_personal"]))
        unseen, _ = audit.score(row, Mock(side_effect=gone + [reply()] * 3 + gone))
        self.assertEqual((1, 0), (unseen["persisted"], unseen["withdrawn_personal"]))
