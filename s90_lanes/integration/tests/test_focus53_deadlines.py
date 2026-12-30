"""Host callbacks must expire with their versioned semantic dependencies."""
import json
from unittest import TestCase
from unittest.mock import patch

from scripts.verify_focus49 import OWNER, SCOPE, post, read, ref
from s90_integrated.schema import ContractError
from s90_lanes.integration import focus_host, shadow
from s90_lanes.integration.tests.test_focus50_host import Store


class DeadlineTests(TestCase):
    def stream(self, cue="我取消红茶。", *, ttl=30):
        self.now = 1
        self.store = Store()
        self.options = dict(scope=SCOPE, self_speaker=OWNER, ttl=ttl,
                            publish=self.store.save, clock=lambda: self.now)
        self.rows = [post("a", "我订了咖啡。", True),
                     post("b", "我订了红茶。", True, expires_at=2),
                     post("control", cue),
                     post("reply", "我取消咖啡。", reply_to=["control", 1])]
        self.session = focus_host.create(**self.options)
        self.session.begin(self.rows[:1])
        self.session.begin(self.rows[:2])

    def restore(self, prefix, **overrides):
        self.session = focus_host.resume(prefix=prefix, **self.store.options(),
                                         **(self.options | overrides))
        self.assertIsNone(self.session.begin(prefix))

    def late_commit(self, previous, payload):
        self.now = 2
        return self.store.save(previous, payload)

    def test_inherited_expiry_during_decode_must_not_publish_partial_restrictions(self):
        self.stream()
        self.session.begin(self.rows[:3])
        self.restore(self.rows[:3])
        before = self.store.options()
        analyze = shadow.analyze_dialogue

        def delayed(*args, **kwargs):
            result = analyze(*args, **kwargs)
            self.now = 2
            return result

        with patch.object(shadow, "analyze_dialogue", delayed), self.assertRaises(ContractError):
            self.session.begin(self.rows)
        self.assertEqual(self.store.options(), before)
        self.assertEqual(self.store.writes, 3)
        with self.assertRaises(ContractError):
            self.session.begin(self.rows)
        self.restore(self.rows[:3])

    def test_expiry_during_commit_keeps_confirmed_edits_but_never_returns_a_handle(self):
        for cue in ("我取消红茶。", "我撤回上一句。"):
            for length in (3, 4):
                with self.subTest(cue=cue, position=length):
                    self.stream(cue)
                    if length == 4:
                        self.session.begin(self.rows[:3])
                    self.restore(self.rows[:length - 1], publish=self.late_commit)
                    journal = self.rows[:length]
                    self.assertIsNone(self.session.begin(journal))
                    self.assertIsNone(self.session.begin(journal))
                    self.assertEqual(self.store.writes, length)
                    self.assertEqual(json.loads(self.store.latest)["revisions"],
                                     [[1, 2]] if length == 3 else [[0, 3], [1, 2]])
                    self.now = 3
                    self.restore(journal)
                    query = [*journal, post("query", " 🐝我喝了咖啡。\n")]
                    root = self.session.begin(query)
                    self.assertEqual(self.session.claim_recall(root), length == 3)
                    if length == 3:
                        self.assertTrue(self.session.merge(root, [ref(journal[0])]))
                    keep = ["a.1"] if length == 3 else []
                    self.assertEqual(read(self.session, root, query), dict(pco=keep, pas=keep))

    def test_live_duplicate_keeps_identity_expired_duplicate_cannot_cancel(self):
        for cue in ("我取消红茶。", "我撤回上一句。", "算了。"):
            for length in (3, 4):
                with self.subTest(cue=cue, position=length):
                    self.stream(cue)
                    if length == 4:
                        self.session.begin(self.rows[:3])
                    journal = self.rows[:length]
                    root = self.session.begin(journal)
                    self.assertEqual(root.expires_at, 2)
                    self.assertEqual(self.session.snapshot(root)["focus"]["expires_at"], 2)
                    self.assertIs(root, self.session.begin([*journal, dict(journal[-1])]))
                    self.now = 2
                    self.assertIsNone(self.session.begin(journal))
                    self.assertIsNone(self.session.snapshot(root))
                    self.assertFalse(self.session.cancel(root))
                    self.assertEqual(self.store.writes, length)

    def test_recovered_expired_ancestor_even_outside_the_live_window(self):
        for length in (4, 51, 256):
            with self.subTest(length=length):
                self.stream()
                self.session.begin(self.rows[:3])
                # Peer traffic pushes the first version out of the 50-row view.
                journal = self.rows[:3]
                for i in range(length - 4):
                    journal.append(post(str(i), "好。", speaker="peer"))
                    self.assertIsNone(self.session.begin(journal))
                self.now = 2
                self.restore(journal)
                with patch.object(shadow, "analyze_dialogue", side_effect=AssertionError):
                    self.assertIsNone(self.session.begin([*journal, self.rows[-1]]))
                self.assertEqual(self.store.writes, length)

    def test_new_binding_expiring_in_decode_is_not_a_partial_commit(self):
        self.stream()
        before = self.store.options()
        analyze = shadow.analyze_dialogue

        def delayed(*args, **kwargs):
            result = analyze(*args, **kwargs)
            self.now = 2
            return result

        with patch.object(shadow, "analyze_dialogue", delayed), self.assertRaises(ContractError):
            self.session.begin(self.rows[:3])
        self.assertEqual(self.store.options(), before)
        with self.assertRaises(ContractError):
            self.session.begin(self.rows[:3])

    def test_recovered_invalid_control_blocks_only_its_descendants(self):
        for change in ("replace", "withdraw", "cancel", "unresolved", "sibling"):
            with self.subTest(change=change):
                self.stream("我取消柠檬。" if change == "unresolved" else "我取消红茶。")
                journal = self.rows[:3]
                previous = self.session.begin(journal)
                if change == "cancel":
                    self.assertTrue(self.session.cancel(previous))
                elif change in ("replace", "withdraw", "sibling"):
                    journal.append(dict(ref(journal[1]), version=2, withdrawn=True)
                                   if change == "withdraw" else
                                   post("a" if change == "sibling" else "b", "我订了花茶。", True, version=2))
                    self.session.begin(journal)
                self.restore(journal)
                start = self.store.writes
                for update in (post("middle", "我买了糖。", True, reply_to=["control", 1]),
                               post("leaf", "我带了糖。", True, reply_to=["middle", 1])):
                    journal.append(update)
                    if change == "sibling":
                        root = self.session.begin(journal)
                        self.assertTrue(self.session.snapshot(root)["authorized"])
                        self.assertEqual(root.expires_at, 2)
                    else:
                        with patch.object(shadow, "analyze_dialogue", side_effect=AssertionError):
                            self.assertIsNone(self.session.begin(journal))
                            self.assertIsNone(self.session.begin(journal))
                    self.restore(journal)
                self.assertEqual(self.store.writes, start + 2)
                journal.append(post("other", "我买了糖。"))
                root = self.session.begin(journal)
                self.assertTrue(self.session.snapshot(root)["authorized"])
                self.assertEqual(root.expires_at, 31)
                kept = read(self.session, root, journal)["pco"]
                for key in ("middle.1", "leaf.1"):
                    self.assertEqual(key in kept, change == "sibling")

    def test_unrelated_expiry_never_suppresses_a_valid_reply_or_extends_ttl(self):
        for cue in ("我没有取消红茶。", "她说：“我取消红茶。”", "如果取消红茶，我会说。"):
            with self.subTest(cue=cue):
                self.stream(cue, ttl=2)
                self.session.begin(self.rows[:3])
                self.restore(self.rows[:3], publish=self.late_commit)
                root = self.session.begin(self.rows)
                self.assertEqual(root.expires_at, 3)
                self.assertEqual(self.session.snapshot(root)["pas"]["current"]["text"],
                                 self.rows[-1]["text"])
                self.assertEqual(json.loads(self.store.latest)["revisions"], [[0, 3]])
                self.assertIs(root, self.session.begin(self.rows))
                self.assertTrue(self.session.cancel(root))
                self.assertEqual(self.store.writes, 5)
