"""Independent of live providers, PAS and the host acceptance run."""
import json
from unittest import TestCase

from s90_integrated.schema import ContractError
from s90_lanes.feedback import FeedbackSession
from scripts.replay_feedback102 import (SCOPE, SESSION, BINDING, REPLY, claim, comment,
                                        delivery, dialogue, effect, event, message, record, withdrawal)


def view(rows, now=30, session=None, through=None):
    return (session or FeedbackSession(**SESSION)).project(
        rows, through=len(rows) if through is None else through, now_utc=now)


def undo(seq, ref=7):
    return record(seq, "undo", actor="owner", claim=ref)


class FeedbackTests(TestCase):
    def test_all_prefixes_and_repeated_delivery(self):
        for effects in (False, True):
            rows = dialogue(effects)
            reference = json.loads(json.dumps(rows))
            session = FeedbackSession(**SESSION)
            for i in range(len(rows)+1):
                packet = view(rows[:i], i, session)
                self.assertEqual(packet, view(rows[:i], i, session))
                self.assertEqual(packet, view(rows[:i], i))
                self.assertEqual(len(packet["feedback"]), int(i == len(rows)))
                j = i - (5 if effects else 0)
                if j < 2:
                    self.assertFalse(packet["deliveries"])
                else:
                    stage = ("generated", "submitted", "delivered", "displayed")[min(j, 5)-2]
                    self.assertEqual(packet["deliveries"][0]["status"], stage)
            self.assertEqual(rows, reference)
            self.assertEqual(json.loads(json.dumps(packet)), packet)
            with self.assertRaises(TypeError):
                packet["feedback"][0]["target"]["span_utf16"].clear()

    def test_local_correction_does_not_change_the_original(self):
        rows = dialogue()
        item, = view(rows)["feedback"]
        self.assertEqual((item["claim"], item["display"], item["assessment"]), (7, 5, "correct"))
        self.assertEqual(item["target"], dict(id="a", version=1, speaker="assistant", message=1,
                                               at_utc=1, span_utf16=[12,14], text="小花"))
        self.assertEqual(item["source"]["text"], "小草")
        self.assertEqual(rows[0]["text"], REPLY)
        self.assertEqual(view(rows[:6], session=FeedbackSession(**SCOPE))["feedback"], [])
        self.assertEqual(len(view(rows, session=FeedbackSession(**SCOPE))["feedback"]), 1)
        for assessment in ("approve", "reject"):
            self.assertEqual(view(rows[:6]+[claim(7, assessment=assessment)])["feedback"][0]["assessment"],
                             assessment)

    def test_disjoint_and_overlapping_corrections(self):
        rows = dialogue() + [claim(8, source=6, start=5, end=7, source_start=7, source_end=9,
                                   source_quote="绿叶")]
        self.assertEqual([x["claim"] for x in view(rows)["feedback"]], [7, 8])
        self.assertEqual([x["claim"] for x in view(rows+[undo(9)])["feedback"]], [8])
        clash = rows + [comment(9), claim(10, start=12, end=15, quote="小花。")]
        self.assertEqual(view(clash)["disputed"], [7, 10])
        self.assertEqual([x["claim"] for x in view(clash+[undo(11,10)])["feedback"]], [8])
        self.assertFalse(view(clash+[undo(11,10),undo(12,7)])["disputed"])

    def test_ambiguous_reply_is_not_claimed(self):
        rows = dialogue()[:6] + [record(7, "ambiguous", source=6)]
        self.assertEqual(view(rows)["ambiguous"], [7])
        self.assertFalse(view(rows)["feedback"])
        self.assertFalse(view(rows+[withdrawal(8, rows[5])])["ambiguous"])
        rows[5].pop("reply")
        self.assertEqual(view(rows)["ambiguous"], [7])
        with self.assertRaises(ContractError):
            view(rows[:6]+[claim(7)])

    def test_withdrawn_display_and_undo_never_reappear(self):
        for suffix in [undo(8), *(record(8, "invalidate", receipt=i, evidence="undo") for i in range(2,6))]:
            rows = dialogue() + [suffix]
            self.assertEqual(view(rows)["feedback"], [])
            self.assertEqual(view(rows+[message(9, "unrelated")])["feedback"], [])
            with self.assertRaises(ContractError):
                view(rows + [claim(9, source=6)])
            with self.assertRaises(ContractError):
                view(rows + [dict(suffix, seq=9, at_utc=9)])

    def test_no_automatic_rebinding_on_revision_or_withdrawal(self):
        rows = dialogue()
        for i in (0, 5):
            update = dict(rows[i], seq=8, at_utc=8, version=2)
            for control in (update, withdrawal(8,rows[i])):
                self.assertFalse(view(rows + [control])["feedback"])
            with self.assertRaises(ContractError):
                view(rows + [withdrawal(8, rows[i]), dict(update, seq=9, at_utc=9, version=3)])
        new = message(8, version=2)
        revised = rows + [new, *delivery(new), comment(13, 8), claim(14, 8)]
        current, = view(revised)["feedback"]
        self.assertEqual((current["target"]["version"], current["display"]), (2, 12))
        self.assertFalse(view(revised+[undo(15,14)])["feedback"])
        with self.assertRaises(ContractError):
            view(revised[:-1]+[claim(14,8,display=5)])

    def test_no_leak_through_ancestor_and_expiry(self):
        rows = [message(1, "root", "owner"), message(2, reply=1)]
        rows.extend([*delivery(rows[-1]), comment(7,2), claim(8,2)])
        self.assertEqual(len(view(rows)["feedback"]), 1)
        self.assertFalse(view(rows + [withdrawal(9, rows[0])])["feedback"])
        for index in (0,1,6):
            for patch in (dict(world="fiction"), dict(world="unknown"), dict(allow_context=False),
                          dict(expires_utc=30)):
                changed = rows.copy()
                changed[index] = dict(changed[index], **patch)
                self.assertFalse(view(changed)["feedback"])
        self.assertFalse(view(rows, 450)["feedback"])

    def test_unrelated_controls_and_long_visible_history(self):
        rows = dialogue()
        rows.extend(message(i, f"m{i}") for i in range(8, 256))
        rows.append(withdrawal(256, rows[-1]))
        self.assertEqual(view(rows, 256)["feedback"], view(rows[:7], 256)["feedback"])
        with self.assertRaises(ContractError):
            view(rows+[message(257,"overflow")], 257)

    def test_reject_wrong_scope_actor_version_and_excerpt(self):
        rows = dialogue()
        for index, fields in (
            (0, dict(scope="elsewhere", audience="other", agent="peer", stream="other",
                     speaker="owner", version=2, allow_context=1)),
            (1, dict(target=True, digest="wrong", id="other", version=2, previous=1)),
            (3, dict(evidence="delivery-2", previous=2)),
            (5, dict(speaker="assistant", reply=2)),
            (6, dict(target=True, source=1, display=4, quote="别的", source_quote="小花", start=1,
                     end=True, source_start=0, source_end=99, assessment="maybe", expires_utc=7))):
            for k,v in fields.items():
                changes = rows.copy()
                changes[index] = dict(changes[index], **{k:v})
                with self.subTest(index=index,field=k), self.assertRaises(ContractError):
                    view(changes)
        for extra in (dict(undo(8), actor="other"), undo(8,5), dict(undo(8), claim=True),
                      dict(rows[0],seq=8,at_utc=8), dict(undo(8),other="field")):
            with self.assertRaises(ContractError):
                view(rows+[extra])

    def test_terminal_delivery_and_causality(self):
        rows = dialogue()
        for action in ("unknown","failed"):
            terminal = rows[:3]+[dict(rows[3], action=action)]
            self.assertEqual(view(terminal)["deliveries"][0]["status"], action)
            with self.assertRaises(ContractError):
                view(terminal+rows[4:])
        for i in (1,2,3):
            with self.assertRaises(ContractError):
                view(rows[:i]+[dict(rows[i], action="displayed")])
        with self.assertRaises(ContractError):
            view(rows[:4]+[comment(5),dict(rows[4],seq=6,at_utc=6),claim(7,display=6,source=5)])
        with self.assertRaises(ContractError):
            view(rows+[dict(rows[4], seq=8, at_utc=8, evidence="another", previous=5)])

    def test_withdrawn_effect_never_reappears(self):
        rows = dialogue(True)
        item, = view(rows)["feedback"]
        self.assertEqual(item["effect"]["binding"], BINDING)
        self.assertEqual(item["effect"]["verified_utc"], 5)
        for source in range(1,6):
            withdrawn = rows+[effect(13,event(6,"withdraw",source=source,at_utc=13))]
            self.assertFalse(view(withdrawn)["feedback"])
            self.assertEqual(view(withdrawn)["deliveries"][0]["status"], "displayed")
            self.assertFalse(view(withdrawn+[message(14,"new")])["feedback"])
        for outcome in ("failed","partial","unknown"):
            changed = rows.copy()
            changed[4] = dict(rows[4],outcome=outcome)
            self.assertFalse(view(changed)["feedback"])
        self.assertFalse(view(dialogue()[:-1]+[claim(7,about="effect")])["feedback"])

    def test_one_effect_link_cannot_bind_two_replies(self):
        rows = dialogue(True)
        second = message(13, "b")
        rows.extend([second, *delivery(second, operation="first", attempt=3,
                                       target_version=1, provider_version=1,
                                       proof=5, proof_evidence="effect1")])
        with self.assertRaises(ContractError):
            view(rows)

    def test_wrong_effect_object_receipt_version_and_time(self):
        rows = dialogue(True)
        for k,v in dict(attempt=2,operation="other",proof=4,proof_evidence="return1",
                        target_version=2,provider_version=2).items():
            changed = rows.copy()
            changed[6] = dict(changed[6], **{k:v})
            self.assertFalse(view(changed)["feedback"])
        for k,v in dict(target="other",self_stream="other",provider="other",evidence="delivery-7",
                        self_seq=True,scope="other",capability="other",agent="other").items():
            changed = rows.copy()
            changed[4] = dict(changed[4],**{k:v})
            with self.assertRaises(ContractError):
                view(changed)
        for binding in (None,dict(BINDING,target="other"),dict(BINDING,audience="other")):
            with self.assertRaises(ContractError):
                view(rows,session=FeedbackSession(**SCOPE,effect_binding=binding))
        with self.assertRaises(ContractError):
            view(rows[:6]+[dict(rows[6],proof=6)])
        with self.assertRaises(ContractError):
            view(rows[:6]+[dict(rows[6],at_utc=4)])

    def test_incomplete_or_bad_tail_cannot_replace_an_undo(self):
        rows = dialogue()
        for tail in ([],[None],[undo(9)],[dict(undo(9), actor=[])],[dict(undo(9),claim=True)]):
            session = FeedbackSession(**SESSION)
            view(rows,session=session)
            with self.assertRaises(ContractError):
                view(rows+[undo(8)]+tail,session=session,through=9)
            with self.assertRaises(ContractError):
                view(rows,session=session)
            with self.assertRaises(ContractError):
                view(rows+[message(8,"b"),message(9,"c")],session=session)
        session = FeedbackSession(**SESSION)
        with self.assertRaises(ContractError):
            view(rows+[undo(8)],session=session,through=9)
        self.assertFalse(view(rows+[undo(8),message(9,"c")],session=session)["feedback"])

    def test_regressed_watermark_with_new_undo_requires_trusted_recovery(self):
        rows = dialogue()
        for water in (6, True, "8"):
            with self.subTest(water=water):
                session = FeedbackSession(**SESSION)
                self.assertTrue(view(rows, session=session)["feedback"])
                with self.assertRaises(ContractError):
                    view(rows + [undo(8)], session=session, through=water)
                with self.assertRaises(ContractError):
                    view(rows, session=session)

    def test_lower_incomplete_delivery_cannot_erase_an_unseen_undo(self):
        session = FeedbackSession(**SESSION)
        rows = dialogue()
        with self.assertRaises(ContractError):
            view(rows, session=session, through=9)
        with self.assertRaises(ContractError):
            view(rows + [undo(8)], session=session, through=8)
        with self.assertRaises(ContractError):
            view(rows + [message(8, "b"), message(9, "c")], session=session)

    def test_shorter_replay_alone_does_not_poison_valid_feedback(self):
        session = FeedbackSession(**SESSION)
        rows = dialogue()
        current = view(rows, session=session)
        with self.assertRaises(ContractError):
            view(rows[:-1], session=session)
        self.assertEqual(view(rows, session=session), current)

    def test_old_view_is_not_a_usable_receipt_and_clock_cannot_rewind(self):
        rows = dialogue()
        session = FeedbackSession(**SESSION)
        seen = view(rows,session=session)
        self.assertFalse(view(rows,450,session)["feedback"])
        with self.assertRaises(ContractError):
            view(rows,449,session)
        with self.assertRaises(ContractError):
            view(rows+[seen],451,session)

    def test_denied_and_retired_sources_cannot_invalidate_another_claim(self):
        for patch in (dict(allow_context=False), dict(world="fiction"), dict(world="unknown"),
                      dict(expires_utc=9)):
            rows = dialogue()+[comment(8,**patch),claim(9)]
            self.assertEqual([x["claim"] for x in view(rows)["feedback"]], [7])
            self.assertFalse(view(rows)["disputed"])
            rows[5] = dict(rows[5],**patch)
            rows[7] = comment(8)
            self.assertEqual([x["claim"] for x in view(rows)["feedback"]], [9])
        for update in (withdrawal(8, dialogue()[5]), comment(8,name="user-6",version=2)):
            rows = dialogue()+[update,comment(9),claim(10)]
            self.assertEqual([x["claim"] for x in view(rows)["feedback"]], [10])
        revised = dialogue()+[comment(8,name="user-6",version=2),claim(9)]
        self.assertEqual([x["claim"] for x in view(revised)["feedback"]], [9])

    def test_whole_source_ambiguity_and_consumed_selections_are_terminal(self):
        rows = dialogue()
        for changed in (rows+[record(8,"ambiguous",source=6)],
                        rows[:6]+[record(7,"ambiguous",source=6),claim(8,source=6)],
                        rows+[undo(8),claim(9,source=6,source_start=1,source_quote="为小草")],
                        rows+[undo(8),claim(9,source=6,source_start=7,source_end=9,source_quote="绿叶")],
                        rows+[undo(8),claim(9,source=6,start=5,end=7)]):
            with self.subTest(last=changed[-1]["action"]), self.assertRaises(ContractError):
                view(changed)

    def test_disputed_effect_loses_its_evidence(self):
        rows = dialogue(True)+[comment(13,6),claim(14,6,about="effect")]
        self.assertEqual(view(rows)["disputed"], [12,14])
        rows.append(effect(15,event(6,"withdraw",at_utc=15,source=5)))
        self.assertFalse(view(rows)["disputed"])

    def test_paired_audit_includes_positive_and_negative_controls(self):
        from scripts.replay_feedback102 import audit
        result = audit()
        self.assertEqual(result["host"], "NOT_RUN")
        self.assertEqual(result["external_calls"], 0)
        self.assertGreater(result["prefix_checks"], 100)
        live = result["counts"]["session"]
        self.assertEqual(live["fp"] + live["fn"], 0)
        self.assertGreater(live["tp"], 0)
        self.assertGreater(live["tn"], 0)
        for arm in ("reply_reference","plus_two_quotes","without_effect_check"):
            self.assertEqual(result["counts"][arm]["tp"], live["tp"])
            self.assertGreater(result["counts"][arm]["fp"], 0)
