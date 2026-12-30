"""Host-journal interleavings and denied branches through the actual shadow entry points."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.integration import association, focus, shadow
from s90_lanes.integration.tests.test_focus import message, ref


def journal():
    return [message("old", "我买了咖啡。", allow_context=True, long_term_intent=True),
            message("now", " 🎈我喝了咖啡。\n")]


OPTIONS = dict(scope="room", self_speaker="A", mode="candidate")


def session():
    return focus.FocusSession(clock=lambda: 1, **OPTIONS)


def interleave(rows, update):
    decode = shadow.analyze_dialogue

    def change(*args, **kwargs):
        result = decode(*args, **kwargs)
        update(rows)
        return result

    return patch.object(shadow, "analyze_dialogue", side_effect=change)


class PublicationTests(TestCase):
    def test_append_during_build_supersedes_root_and_cannot_be_forked(self):
        for update in (ref("old", 2, withdrawn=True), message("old", "不是咖啡。", version=2),
                       message("now", "我没喝咖啡。", version=2), message("peer", "我喝了茶。", speaker="B"),
                       message("next", "我去跑步了。")):
            with self.subTest(update=update["id"], withdrawn=update.get("withdrawn")):
                s, rows = session(), journal()
                with interleave(rows, lambda data: data.append(update)) as run:
                    stale = s.begin(rows)
                run.assert_called_once()
                self.assertIsNone(stale)
                self.assertFalse(s.claim_recall(stale))
                self.assertIsNone(s.snapshot(stale))
                with self.assertRaises(ContractError):
                    s.begin(rows[:-1] + [message("fork", "我喝了咖啡。")])
                latest = s.begin(rows)
                if update.get("withdrawn") or update["speaker"] != "A":
                    self.assertIsNone(latest)
                else:
                    self.assertEqual((latest.id, latest.version), (update["id"], update["version"]))
                    self.assertEqual(s.snapshot(latest)["pas"]["current"]["text"], update["text"])
                if update["id"] == "old":
                    current = s.begin(rows + [message("fresh", "我喝了咖啡。")])
                    self.assertFalse(s.claim_recall(current))
                    self.assertFalse(s.snapshot(current)["pco"]["intent_turns"])

    def test_concurrent_append_during_build_cannot_publish_after_withdrawal(self):
        s, rows = session(), journal()
        entered, resume = Event(), Event()
        original = shadow.analyze_dialogue

        def pause(*args, **kwargs):
            result = original(*args, **kwargs)
            entered.set()
            self.assertTrue(resume.wait(5))
            return result

        with ThreadPoolExecutor(1) as workers, patch.object(shadow, "analyze_dialogue", side_effect=pause):
            task = workers.submit(s.begin, rows)
            self.assertTrue(entered.wait(5))
            rows.append(ref("old", 2, withdrawn=True))
            resume.set()
            self.assertIsNone(task.result(timeout=5))
        self.assertIsNone(s.begin(rows))

    def test_newer_begin_wins_even_if_old_caller_buffer_changes(self):
        s, rows = session(), journal()
        entered, resume = Event(), Event()
        original = shadow.analyze_dialogue

        def pause(*args, **kwargs):
            result = original(*args, **kwargs)
            if not entered.is_set():
                entered.set()
                self.assertTrue(resume.wait(5))
            return result

        with ThreadPoolExecutor(1) as workers, patch.object(shadow, "analyze_dialogue", side_effect=pause):
            task = workers.submit(s.begin, rows)
            self.assertTrue(entered.wait(5))
            actual = s.begin(rows + [message("new", "我看了电影。")])
            rows.append(ref("old", 2, withdrawn=True))
            resume.set()
            self.assertIsNone(task.result(timeout=5))
        self.assertEqual(s.snapshot(actual)["pas"]["current"]["text"], "我看了电影。")

    def test_changed_prefix_cannot_restart_stale_decode(self):
        for alter in (lambda rows: rows[1].update(allow_context=False),
                      lambda rows: rows[1].update(speaker="B"),
                      lambda rows: rows[1].update(long_term_intent=False),
                      lambda rows: rows[-1].update(text="我不喝咖啡。"),
                      lambda rows: rows[-1]["reply_to"].__setitem__(0, "other"),
                      lambda rows: rows.append(dict(rows[0], version=True)),
                      lambda rows: rows.extend([rows[0]] * 254)):
            s, rows = session(), journal()
            rows.insert(0, message("other", "嗯。", allow_context=True))
            rows[-1]["reply_to"] = ["old", 1]
            original = deepcopy(rows)
            with self.subTest(change=alter), interleave(rows, alter), self.assertRaises(ContractError):
                s.begin(rows)
            self.assertIsNone(s.begin(original))
            fresh = s.begin(original + [message("fresh", "好呀。")])
            self.assertEqual(fresh.id, "fresh")

    def test_identical_replay_does_not_spend_a_second_decode_or_drop_positive(self):
        s, rows = session(), journal()
        with interleave(rows, lambda data: data.extend(deepcopy(data))) as decode:
            current = s.begin(rows)
            self.assertIs(s.begin(rows), current)
        decode.assert_called_once()
        self.assertTrue(s.claim_recall(current))
        self.assertTrue(s.merge(current, [ref("old")]))
        view = s.snapshot(current)
        self.assertEqual(view["pco"]["intent_turns"], [0])
        self.assertEqual(view["pas"]["context"], [dict(turn=0, text=rows[0]["text"])])

    def test_retry_cannot_extend_a_reservation_observed_during_decode(self):
        for when in (30, 31):
            with self.subTest(when=when):
                now, rows = 1, journal()
                s = focus.FocusSession(clock=lambda: now, **OPTIONS)
                update = message("new", "再来一杯。")
                with interleave(rows, lambda data: data.append(update)):
                    self.assertIsNone(s.begin(rows))
                now = when
                with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as run:
                    root = s.begin(rows)
                self.assertEqual(run.call_count, int(when < 31))
                if when < 31:
                    self.assertEqual((root.id, root.expires_at), ("new", 31))
                else:
                    self.assertIsNone(root)

    def test_decoder_error_does_not_lose_a_concurrent_withdrawal(self):
        s, rows = session(), journal()

        def error(*args, **kwargs):
            rows.append(ref("old", 2, withdrawn=True))
            raise RuntimeError("decoder failed")

        with patch.object(shadow, "analyze_dialogue", side_effect=error), self.assertRaises(RuntimeError):
            s.begin(rows)
        with self.assertRaises(ContractError):
            s.begin(rows[:-1])
        with self.assertRaises(ContractError):
            s.begin(rows[:-1] + [message("fork", "问个事。")])
        self.assertIsNone(s.begin(rows))
        root = s.begin(rows + [message("next", "我喝了咖啡。")])
        self.assertFalse(s.claim_recall(root))
        self.assertFalse(s.snapshot(root)["pco"]["intent_turns"])

    def test_history_before_live_window_is_still_checked_at_capacity(self):
        s = session()
        rows = [message(str(i), "好。") for i in range(254)] + journal()
        with interleave(rows, lambda data: data[0].update(text="改。")), self.assertRaises(ContractError):
            s.begin(rows)
        rows[0]["text"] = "好。"
        self.assertIsNone(s.begin(rows))
        fresh = session()
        root = fresh.begin(rows)
        self.assertTrue(fresh.claim_recall(root))
        refs = [ref("old", expires_at=4), ref("old", expires_at=6)] + [ref(str(i)) for i in range(48)]
        pack = association._pack

        def equivalent(*args, **kwargs):
            chosen = pack(*args, **kwargs)
            refs.reverse()
            return chosen

        with patch.object(association, "_pack", side_effect=equivalent):
            self.assertTrue(fresh.merge(root, refs))
        view = fresh.snapshot(root)
        self.assertEqual(view["pco"]["intent_turns"], [48])
        self.assertEqual(view["pas"]["context"], [dict(turn=48, text=rows[-2]["text"])])

    def test_parallel_duplicate_build_claim_and_merge_each_run_once(self):
        s, rows = session(), journal()
        with ThreadPoolExecutor(8) as workers:
            with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as run:
                callbacks = list(workers.map(s.begin, [rows] * 64))
            run.assert_called_once()
            root = s.begin(rows)
            self.assertTrue(any(item is root for item in callbacks))
            self.assertTrue(all(item is root or item is None for item in callbacks))
            self.assertEqual(sum(workers.map(s.claim_recall, [root] * 64)), 1)
            with patch.object(association, "_pack", wraps=association._pack) as pack:
                self.assertEqual(sum(workers.map(s.merge, [root] * 64, [[ref("old")]] * 64)), 1)
                pack.assert_called_once()
        self.assertEqual(s.snapshot(root)["pas"]["context"], [dict(turn=0, text=rows[0]["text"])])

    def test_superseded_merge_ignores_changes_in_losing_callback(self):
        s, rows = session(), journal()
        root = s.begin(rows)
        self.assertTrue(s.claim_recall(root))
        entered, resume = Event(), Event()
        refs, pack = [ref("old")], association._pack

        def pause(*args, **kwargs):
            chosen = pack(*args, **kwargs)
            entered.set()
            self.assertTrue(resume.wait(5))
            return chosen

        with ThreadPoolExecutor(1) as pool, patch.object(association, "_pack", side_effect=pause):
            pending = pool.submit(s.merge, root, refs)
            self.assertTrue(entered.wait(5))
            newer = s.begin(rows + [message("new", "我看了电影。")])
            refs[0]["version"] = True
            resume.set()
            self.assertFalse(pending.result(timeout=5))
        self.assertIsNone(s.snapshot(root))
        self.assertEqual(s.snapshot(newer)["pas"]["current"]["text"], "我看了电影。")
        self.assertEqual(s.snapshot(newer)["recall"], "idle")

    def test_changed_recall_references_are_not_published_or_retried(self):
        for mutate in (lambda a: a.clear(), lambda a: a[0].update(version=2),
                       lambda a: a[0].update(version=True), lambda a: a.extend([a[0]] * 50),
                       lambda a: a[0].update(expires_at=0), lambda a: a[0].update(speaker="B")):
            with self.subTest(change=mutate):
                s, rows = session(), journal()
                current = s.begin(rows)
                self.assertTrue(s.claim_recall(current))
                refs = [ref("old")]
                pack = association._pack

                def change(*args, **kwargs):
                    result = pack(*args, **kwargs)
                    mutate(refs)
                    return result

                with patch.object(association, "_pack", side_effect=change), self.assertRaises(ContractError):
                    s.merge(current, refs)
                self.assertFalse(s.merge(current, [ref("old")]))
                self.assertFalse(s.claim_recall(current))
                out = s.snapshot(current)
                self.assertFalse(out["pas"]["context"])
                self.assertEqual(out["pas"]["used_utf16"], 0)
                self.assertEqual(out["recall"], "done")


class DeniedBranchTests(TestCase):
    def test_no_derived_material_when_current_reply_depends_on_denied_branch(self):
        old, current = journal()
        child = message("child", "我订了咖啡。", reply_to=["old", 1], allow_context=True)
        for denied in (dict(speaker="B"), dict(allow_context=False), dict(world="fiction"),
                       dict(world="unknown"), dict(expires_at=0), dict(text="> 我买了咖啡。")):
            for mode in ("baseline", "candidate"):
                rows = [dict(old, **denied, long_term_intent=False), child,
                        dict(current, reply_to=["child", 1])]
                with self.subTest(denied=denied, mode=mode):
                    with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as run:
                        result = shadow.build_shadow(rows, **dict(OPTIONS, mode=mode))
                    self.assertEqual(run.call_count, 1)
                    self.assertEqual(run.call_args.args[0], [dict(speaker="A", text=current["text"])])
                    self.assertEqual(result["pas"]["current"]["text"], current["text"])
                    self.assertFalse(result["pas"]["context"] or result["pco"]["pending"])
                    self.assertFalse(any(any(view.values()) for view in result["consumer_views"].values()))
                    self.assertFalse(result["authorized"])
                    self.assertTrue(result["healthy"])

    def test_denied_current_and_cancelled_ancestor_do_not_create_factual_focus(self):
        old, current = journal()
        for change in (dict(speaker="B"), dict(world="fiction"), dict(world="unknown"),
                       dict(text="> 我喝了咖啡。"), dict(reply_to=["old", 1])):
            with self.subTest(change=change):
                s = session()
                if "reply_to" in change:
                    self.assertTrue(s.cancel(s.begin([old])))
                rows = [old, dict(current, **change)]
                if "reply_to" not in change:
                    out = shadow.build_shadow(rows, **OPTIONS)
                    self.assertFalse(any(any(view.values()) for view in out["consumer_views"].values()))
                root = s.begin(rows)
                if "speaker" in change:
                    self.assertIsNone(root)
                    continue
                result = s.snapshot(root)
                self.assertEqual(result["pas"]["current"]["text"], rows[-1]["text"])
                self.assertEqual(result["focus"]["events"], [])
                self.assertFalse(result["pco"]["pending"] or result["pco"]["intent_turns"])
                self.assertFalse(result["authorized"])
                self.assertFalse(s.claim_recall(root))

    def test_denied_sibling_does_not_displace_valid_intent_and_personal_source(self):
        old, current = journal()
        rows = [message("peer", "我买了咖啡。", speaker="B", allow_context=True),
                message("blocked", "我带了咖啡。", reply_to=["peer", 1], allow_context=True,
                        long_term_intent=True), old, current]
        result = shadow.build_shadow(rows, **OPTIONS)
        self.assertEqual(result["pas"]["context"], [dict(turn=2, text=old["text"])])
        self.assertTrue(result["consumer_views"]["core"]["events"])
        s = session()
        root = s.begin(rows)
        self.assertTrue(s.claim_recall(root))
        self.assertTrue(s.merge(root, [ref("blocked"), ref("old")]))
        view = s.snapshot(root)
        self.assertEqual(view["sources"][:2], [None, None])
        self.assertTrue(view["focus"]["events"])
        self.assertEqual(view["pco"]["intent_turns"], [2])
        self.assertEqual(view["pas"]["context"], result["pas"]["context"])
