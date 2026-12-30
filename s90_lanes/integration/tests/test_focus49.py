"""Publication, lost targets and named controls through the public focus API."""
from unittest import TestCase
from unittest.mock import patch

from s90_lanes.integration import focus, shadow
from s90_lanes.integration.scripts.replay_focus47 import message, reference


def intent(key, text, **options):
    return message(key, text, allow_context=True, long_term_intent=True, **options)


def session(**options):
    return focus.FocusSession(scope="room", self_speaker="A", mode="candidate", **options)


class NamedControls(TestCase):
    def test_dropping_a_namesake_never_supplies_confirmation(self):
        for cue in ("我取消咖啡。", "我说错了，咖啡是红茶。", "我撤回咖啡那句话。"):
            for drop in (0, 1):
                with self.subTest(cue=cue, drop=drop):
                    s = session()
                    rows = [intent("one", "我买了咖啡。"), intent("two", "我订了咖啡。"),
                            intent("cue", cue)]
                    initial = s.snapshot(s.begin(rows))
                    self.assertEqual(initial["pco"]["intent_turns"], [0, 1])
                    self.assertEqual(initial["focus"]["events"], [])
                    self.assertEqual(initial["pas"]["current"]["text"], cue)
                    rows.extend([dict(reference(rows[drop]["id"], 2), withdrawn=True),
                                 intent("child", "我拿了杯子。", reply_to=["cue", 1]),
                                 message("next", "我喝了咖啡。")])
                    with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as run:
                        view = s.snapshot(s.begin(rows))
                    self.assertEqual(view["pco"]["intent_turns"], [0])
                    self.assertEqual(view["sources"][1:3], [None, None])
                    self.assertEqual([m["text"] for m in run.call_args.args[0]],
                                     [rows[1-drop]["text"], rows[-1]["text"]])
                    # New author evidence can still change the surviving intent.
                    rows.append(message("cue", "我取消咖啡。", version=2))
                    revised = s.snapshot(s.begin(rows))
                    self.assertEqual(revised["pco"]["intent_turns"], [])
                    self.assertEqual(revised["focus"]["priority"], "correction")

    def test_first_projection_with_lost_target_blocks_dependent_chain_only(self):
        for cue in ("我取消咖啡。", "我说错了，咖啡是红茶。", "我撤回订了咖啡那句话。"):
            with self.subTest(cue=cue):
                s = session()
                rows = [intent("order", "我订了咖啡。"),
                        message("cue", cue, allow_context=True),
                        intent("middle", "我买了杯子。", reply_to=["cue", 1]),
                        intent("child", "我带了红茶。", reply_to=["middle", 1]),
                        dict(reference("order", 2), withdrawn=True),
                        intent("other", "我买了红茶。"), message("query", "我喝了红茶。")]
                root = s.begin(rows)
                self.assertTrue(s.claim_recall(root))
                self.assertTrue(s.merge(root, [reference("child"), reference("other")]))
                view = s.snapshot(root)
                self.assertEqual(view["sources"][:3], [None, None, None])
                self.assertEqual(view["pco"]["intent_turns"], [3])
                self.assertEqual(view["pas"]["context"], [dict(turn=3, text=rows[-2]["text"])])

    def test_denied_quoted_and_hypothetical_control_keep_independent_children(self):
        for cue in ("我没有取消咖啡。", "她说：“我取消咖啡。”", "如果取消咖啡，我会告诉你。"):
            with self.subTest(cue=cue):
                s = session()
                rows = [message("cue", cue, allow_context=True),
                        intent("child", "我带了红茶。", reply_to=["cue", 1]),
                        message("query", "我喝了红茶。")]
                for suffix in ([], [message("next", "我喝了水。")]):
                    view = s.snapshot(s.begin(rows + suffix))
                    self.assertEqual(view["pco"]["intent_turns"], [1])
