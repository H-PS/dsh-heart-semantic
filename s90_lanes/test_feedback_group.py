"""Cross-audience checks complement the single-recipient contract."""
import unittest

from scripts.feedback_group_cases import counts, logs, member, undo
from s90_integrated.schema import ContractError
from s90_lanes.feedback import FeedbackSession


def group(*names):
    from s90_lanes.feedback_group import FeedbackGroup
    return FeedbackGroup(group="room", members=[member(n) for n in names or ("left", "right")])


def read(live, records, who="left", now=30):
    return live.project(records, through=counts(records), audience=who, now_utc=now)


def separate(records, who, now=30):
    rows = records[who]
    return FeedbackSession(**member(who)).project(rows, through=len(rows), now_utc=now)


class FeedbackGroupTests(unittest.TestCase):
    def test_single_stream_accepts_a_reused_display_even_after_peer_undo(self):
        records = logs()
        records["right"][4]["evidence"] = records["left"][4]["evidence"]
        records["left"].append(undo("left", records["left"]))
        self.assertFalse(separate(records, "left")["feedback"])
        self.assertEqual(len(separate(records, "right")["feedback"]), 1)
        with self.assertRaises(ContractError):
            read(group(), records, "right")

    def test_operation_owner_is_unique_despite_distinct_proofs(self):
        records = logs(True)
        for row in records["right"]:
            if "operation" in row:
                row["operation"] = records["left"][2]["operation"]
        for who in records:
            self.assertEqual(len(separate(records, who)["feedback"]), 1)
            with self.assertRaises(ContractError):
                read(group(), records, who)

    def test_equal_message_numbers_are_local_and_feedback_stays_private(self):
        for effects in (False, True):
            records = logs(effects)
            live = group()
            for who in ("right", "left", "right"):
                view = read(live, records, who)
                self.assertEqual(view, separate(records, who))
                self.assertEqual(len(view["feedback"]), 1)
                self.assertNotIn("left" if who == "right" else "right", str(view))
                with self.assertRaises(TypeError):
                    view["feedback"].clear()

    def test_no_output_on_missing_peer_or_authorization_or_inconsistent_cut(self):
        records = logs()
        for change in (dict(audience="other"), dict(audience=False),
                       dict(records={"left": records["left"]}),
                       dict(through={"left": 7}), dict(through=dict(left=7, right=True)),
                       dict(through=dict(left=7, right=8)),
                       dict(records={**records, "third": []}),
                       dict(records={"right": records["left"], "left": records["right"]})):
            live = group()
            read(live, records)
            args = dict(records=records, through=counts(records), audience="left", now_utc=30)
            with self.assertRaises(ContractError):
                live.project(**dict(args, **change))
            with self.assertRaises(ContractError):
                read(live, records)

    def test_fixed_roster_includes_distinct_feedback_and_effect_streams(self):
        from s90_lanes.feedback_group import FeedbackGroup
        left, right = member("left"), member("right")
        for roster in ([], [left], [left, left], [left, dict(right, stream=left["stream"])],
                       [left, dict(right, stream=left["effect_binding"]["stream"])],
                       [left, dict(right, scope="other", effect_binding=None)],
                       [left, dict(right, agent="other", effect_binding=None)],
                       [left, dict(right, audience="assistant", effect_binding=None)],
                       [left, dict(right, extra=True)], [left, dict(right, effect_binding=[])],
                       [member(str(n)) for n in range(17)]):
            with self.assertRaises(ContractError):
                FeedbackGroup(group="room", members=roster)
        live = FeedbackGroup(group="room", members=[right, left])
        left["effect_binding"]["target"] = "different"
        right.clear()
        records = logs(True)
        self.assertEqual(read(live, records), separate(records, "left"))

    def test_hidden_proof_reference_cannot_alias_another_delivery(self):
        records = logs(True)
        records["left"][6]["proof_evidence"] = records["right"][9]["evidence"]
        self.assertFalse(separate(records, "left")["feedback"])
        self.assertTrue(separate(records, "right")["feedback"])
        with self.assertRaises(ContractError):
            read(group(), records, "right")

    def test_peer_undo_and_denied_sharing_do_not_hide_valid_sibling(self):
        for effects in (True, False):
            records = logs(effects, ("left", "middle", "right"))
            live = group(*records)
            records["middle"][-2]["allow_context"] = False
            self.assertEqual(len(read(live, records)["feedback"]), 1)
            records["left"].append(undo("left", records["left"]))
            for who in records:
                packet = read(live, records, who)
                self.assertEqual(packet, separate(records, who))
                self.assertEqual(bool(packet["feedback"]), who == "right")
            self.assertFalse(read(live, records, "right", 450)["feedback"])
            with self.assertRaises(ContractError):
                read(live, records, "right", 449)

    def test_peer_cannot_substitute_an_undo_even_when_not_selected(self):
        records = logs()
        records["right"].append(undo("right", records["right"]))
        live = group()
        self.assertTrue(read(live, records)["feedback"])
        records["right"].pop()
        with self.assertRaises(ContractError):
            read(live, records)
