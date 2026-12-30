"""Original controls, ownership, attribution and horizon regressions."""
import unittest

from s90_lanes.crossturn.api import CrossTurnTracker, resolve
from s90_lanes.crossturn.controls import MAX_ANCHORS
from s90_lanes.integration.api import analyze_dialogue
from s90_lanes.joint.api import decode


def dialogue(*texts):
    return [dict(text=text, speaker="A") for text in texts]


def frames(turns):
    result = analyze_dialogue(turns, {"mode": "candidate", "self_speaker": "A"})
    assert result["diagnostics"]["selected"] == "candidate"
    return {tuple(e["predicate"]): e for e in result["events"]}


def order(i):
    return dict(predicate=[i, 1, 2], roles={"actor": [i, 0, 1], "theme": [i, 3, 6]})


class Controls(unittest.TestCase):
    def test_named_control_keeps_other_order_and_repetition_is_idempotent(self):
        turns = dialogue("我预订了木屋。", "我订了船票。", "只取消木屋，船票留着。", "我把木屋取消了。")
        events = frames(turns)
        old = events[0, 1, 3]
        self.assertTrue(old["cancelled"])
        self.assertEqual(old["revision_provenance"]["target"], dict(original=[0, 4, 6], mention=[2, 3, 5]))
        self.assertFalse(old["memory_eligible"])
        self.assertTrue(events[1, 1, 2]["memory_eligible"])

    def test_only_speaker_owned_positive_target_is_revised(self):
        for text in ("她预订了木屋。", "我没预订木屋。", "我朋友预订了木屋。"):
            with self.subTest(text=text):
                prior = [e for p, e in frames(dialogue(text, "我取消了木屋。")).items() if p[0] == 0]
                self.assertTrue(prior)
                self.assertTrue(all("revision_provenance" not in e for e in prior))
        for reply in ("他不去了。", "他更正了。", "她取消了木屋。", "我朋友撤销了。", "我取消了小木屋。"):
            old = frames(dialogue("我预订了木屋。", reply))[0, 1, 3]
            self.assertTrue(old["memory_eligible"], reply)

    def test_equal_names_suspend_but_never_confirm(self):
        result = frames(dialogue("我预订了木屋。", "我预订了木屋。", "我取消了木屋。"))
        for i in (0, 1):
            event = result[i, 1, 3]
            self.assertFalse(event["revision_provenance"]["confirmed"])
            self.assertFalse(event["memory_eligible"])
            self.assertEqual(event["factuality"], "asserted")

    def test_explicit_object_survives_eviction_only_within_horizon(self):
        for distance in (49, 50):
            turns = dialogue("我订了🍵屋。", "换个话题，我订了车票。", "我走了。",
                             *(["嗯。"] * (distance - 3)), "那份🍵屋订单，我取消了。")
            events = [order(0), dict(predicate=[1, 6, 7]), dict(predicate=[2, 1, 2])]
            result = resolve(turns, events, max_events=1)
            self.assertNotIn([0, 1, 2], [e["predicate"] for e in result["events"]])
            self.assertEqual(len(result["revisions"]), int(distance == 49))
            if distance == 49:
                link = result["revisions"][0]["target"]
                self.assertEqual(link, dict(original=[0, 3, 6], mention=[49, 2, 5]))

    def test_cursor_does_not_grow_past_cap(self):
        tracker = CrossTurnTracker(max_events=2)
        for i in range(30):
            tracker.feed(i, "A", "我订了🍵屋。", [order(i)] * 4)
        self.assertEqual(tracker.snapshot()["diagnostics"]["revision_anchors"], MAX_ANCHORS)
        tracker.feed(30, "A", "我取消了🍵屋。")
        self.assertEqual(len(tracker.snapshot()["revisions"]), MAX_ANCHORS)
        self.assertTrue(all(r["pending"] for r in tracker.updates))

    def test_same_turn_span_cannot_be_swapped_between_predicates(self):
        turns = dialogue("我订了🍵屋。我买了船票。", "我取消了🍵屋。")
        context = resolve(turns, [order(0)])
        target, = context["revisions"]
        self.assertEqual(target["predicate"], [0, 1, 2])
        target["predicate"] = [0, 8, 9]
        candidate = dict(predicate=[0, 8, 9], confidence=.99)
        args = [dict(candidate, role="actor", span=[0, 7, 8]), dict(candidate, role="theme", span=[0, 10, 12])]
        event, = decode(turns, [candidate], args, context)["events"]
        self.assertNotIn("revision_provenance", event)
        self.assertTrue(event["memory_eligible"])
