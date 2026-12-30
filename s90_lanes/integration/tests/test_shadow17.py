"""Compare the host journal with the frozen PAS at deterministic interleavings."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import unittest
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.integration import association, shadow
from s90_lanes.integration.tests.test_focus import message, ref


def journal():
    return [message("first", "嗯。", allow_context=True),
            message("old", "我买了咖啡。", allow_context=True, reply_to=["first", 1]),
            message("now", " 🎈我喜欢咖啡。\n", reply_to=["old", 1])]


def build(rows, mode="candidate"):
    return shadow.build_shadow(rows, scope="room", self_speaker="A", mode=mode)


class AssociationPublicationTests(unittest.TestCase):
    def test_single_and_comparison_check_replay_after_consumption(self):
        consume = association._consume
        for entry in (association.compare_association, association.bounded_association):
            for key, change in amendments():
                with self.subTest(entry=entry.__name__, amendment=key):
                    rows = journal()

                    def interleave(window, arm):
                        result = consume(window, arm)
                        if arm == "bounded":
                            change(rows)
                        return result

                    with patch.object(association, "_consume", side_effect=interleave), \
                            self.assertRaises(ContractError):
                        entry(rows, scope="room", self_speaker="A")

    def test_atomic_expiry_clears_every_arm_without_redecoding(self):
        consume = association._consume
        for entry in (association.compare_association, association.bounded_association):
            rows = [message("old", "我买了咖啡。", allow_context=True, expires_at=2),
                    message("now", "我喝了咖啡。")]
            now = 1

            def expire(window, arm):
                nonlocal now
                result = consume(window, arm)
                self.assertTrue(result["sources"])
                now = 2
                return result

            with patch.object(association, "_consume", side_effect=expire), \
                    patch.object(association, "monotonic", side_effect=lambda: now), \
                    patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decode:
                result = entry(rows, scope="room", self_speaker="A")
                decode.assert_called_once()
            self.assertFalse(result["healthy"] or result["authorized"])
            self.assertEqual(result["current"]["text"], rows[-1]["text"])
            for material in result["arms"].values():
                self.assertEqual(material, dict(association=[], context=[], used_utf16=0, sources=[]))
                with self.assertRaises(TypeError):
                    material["sources"].append({})


def amendments():
    for key, value in (("speaker", "B"), ("scope", "other"), ("version", 2), ("text", "我买了苹果。"),
                       ("allow_context", False), ("world", "fiction"), ("allow_context", 1)):
        yield key, lambda rows, k=key, v=value: rows[1].update({k: v})
    yield "withdraw", lambda rows: rows.append(ref("first", 2, withdrawn=True))
    yield "correction", lambda rows: rows.append(message("now", "补一句。", version=2))
    yield "new turn", lambda rows: rows.append(message("next", "嗯。"))
    yield "rebind", lambda rows: rows[-1]["reply_to"].__setitem__(0, "first")
    yield "revoke ancestor", lambda rows: rows[0].update(allow_context=False)
    yield "different current", lambda rows: rows[-1].update(text="我没喝咖啡。")
    yield "remove", lambda rows: rows.pop()


class SnapshotTests(unittest.TestCase):
    def test_updates_during_packing_never_rebind_or_publish_stale_views(self):
        consume = association._consume
        for mode in ("baseline", "candidate"):
            for key, change in amendments():
                with self.subTest(mode=mode, amendment=key):
                    rows = journal()

                    def interleave(window, arm):
                        material = consume(window, arm)
                        change(rows)
                        return material

                    with patch.object(association, "_consume", side_effect=interleave) as pack:
                        with self.assertRaises(ContractError):
                            build(rows, mode)
                        pack.assert_called_once()

    def test_concurrent_edit_cannot_change_evidence_seen_by_packer(self):
        rows = journal()
        start, done = Event(), Event()
        consume = association._consume

        def pack(window, arm):
            start.set()
            self.assertTrue(done.wait(5))
            self.assertEqual(window.active[1]["speaker"], "A")
            self.assertEqual(tuple(window.active[-1]["reply_to"]), ("old", 1))
            self.assertEqual(window.active[-1]["text"], " 🎈我喜欢咖啡。\n")
            return consume(window, arm)

        with patch.object(association, "_consume", side_effect=pack), ThreadPoolExecutor(1) as workers:
            pending = workers.submit(build, rows)
            self.assertTrue(start.wait(5))
            rows[1]["speaker"] = "B"
            rows[-1]["reply_to"][0] = "first"
            rows[-1]["text"] = "改稿。"
            done.set()
            with self.assertRaises(ContractError):
                pending.result(timeout=5)

    def test_idempotent_replay_during_build_keeps_semantics_and_sources(self):
        rows = journal()
        expected = build(rows)
        self.assertTrue(expected["healthy"])
        self.assertEqual(expected["pas"]["context"], [dict(turn=1, text="我买了咖啡。")])
        self.assertEqual(expected["association"][0]["now"], [2, 6, 8])
        analyze = shadow.analyze_dialogue

        def redeliver(*args, **kwargs):
            rows.append(dict(rows[1]))
            return analyze(*args, **kwargs)

        with patch.object(shadow, "analyze_dialogue", side_effect=redeliver) as decode:
            self.assertEqual(build(rows), expected)
            decode.assert_called_once()

    def test_expiry_during_freeze_suppresses_all_decoder_material(self):
        freeze = shadow._freeze
        for index in range(3):
            for mode in ("baseline", "candidate"):
                with self.subTest(mode=mode, index=index):
                    now = 1
                    rows = journal()
                    rows[index]["expires_at"] = 2

                    def tick(value):
                        nonlocal now
                        snapshot = freeze(value)
                        now = 2
                        return snapshot

                    with patch.object(association, "monotonic", side_effect=lambda: now), \
                            patch.object(shadow, "_freeze", side_effect=tick), \
                            patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decode:
                        snapshot = build(rows, mode)
                        decode.assert_called_once()
                    self.assertFalse(snapshot["healthy"])
                    self.assertEqual(snapshot["errors"]["context"], "expired")
                    self.assertFalse(snapshot["pco"]["pending"])
                    self.assertFalse(snapshot["association"])
                    self.assertEqual(snapshot["pas"], dict(current=dict(speaker="A", text=rows[-1]["text"]),
                                                           context=[], budget_utf16=256, used_utf16=0))
                    for view in snapshot["consumer_views"].values():
                        self.assertFalse(any(view.values()))
                    with self.assertRaises(TypeError):
                        snapshot["pas"]["context"].append({})

    def test_previously_excluded_deadline_is_independent(self):
        rows = journal()
        rows.insert(1, message("hidden", "我订了咖啡。", speaker="B", expires_at=2, allow_context=True))
        with patch.object(association, "monotonic", return_value=2):
            out = build(rows)
        self.assertTrue(out["healthy"])
        self.assertEqual(out["pas"]["context"], [dict(turn=2, text="我买了咖啡。")])
        self.assertEqual(out["association"][0]["earlier"], [2, 3, 5])

    def test_replay_validates_capacity_even_if_appended_update_is_a_duplicate(self):
        rows = journal()
        rows += [dict(rows[0]) for _ in range(253)]
        analyze = shadow.analyze_dialogue

        def overflow(*args, **kwargs):
            rows.append(dict(rows[0]))
            return analyze(*args, **kwargs)

        with patch.object(shadow, "analyze_dialogue", side_effect=overflow):
            with self.assertRaises(ContractError):
                build(rows)
