"""Protocol and seal checks only; never invoke the candidate."""
from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import Mock, patch

from scripts import eval_revision7 as previous
from scripts import eval_revision8 as audit


def synthetic_pair():
    first = dict(family="toy/00", arm=0, deny=[],
                 turns=[dict(speaker="user", text="🧶我订了毛线。"),
                        dict(speaker="user", text="我取消了毛线。"),
                        dict(speaker="assistant", text="是吗？")],
                 targets=[dict(turn=0, word="订", kind="cancel", name="毛线", index=1, cue="取消")])
    second = deepcopy(first)
    second.update(arm=1, targets=[dict(turn=0, word="订", kind="self")])
    second["turns"][1]["speaker"] = "assistant"
    return [first, second]


def simulate(turns, owner):
    key = (0, 3, 4)
    event = dict(predicate=list(key), factuality="asserted", memory_eligible=True)
    if len(turns) > 1 and turns[1]["speaker"] == "user":
        trace = dict(type="cancel", confirmed=True, span=[1, 1, 3],
                     target=dict(original=[0, 5, 7], mention=[1, 4, 6]))
        event.update(factuality="not_asserted", memory_eligible=False, cancelled=True,
                     revision_provenance=trace)
    life = {key} if owner == "user" and event["memory_eligible"] else set()
    return {key: event}, dict(life=life), {key}


class FreezeTests(TestCase):
    def test_new_digest_does_not_replace_previous_protocol(self):
        data = audit.DATA.read_bytes()
        self.assertNotEqual(previous.LOCK, audit.LOCK)
        with self.assertRaisesRegex(ValueError, "digest"):
            previous.load_cases(data)
        rows = audit.load_cases(data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
        self.assertEqual((48, 418), (len(rows), sum(len(row["turns"]) for row in rows)))
        with self.assertRaisesRegex(ValueError, "digest"):
            audit.load_cases(data + b"\n")

    def test_missing_or_changed_seal_is_a_hard_stop(self):
        expected = dict(sha256=audit.LOCK, baseline=audit.BASELINE)
        with patch.object(audit, "SEAL") as seal:
            seal.exists.return_value = seal.is_file.return_value = False
            audit.verify_seal(expected, False)
            with self.assertRaisesRegex(ValueError, "seal"):
                audit.verify_seal(expected, True)
            seal.exists.return_value = seal.is_file.return_value = True
            seal.read_bytes.return_value = json.dumps(expected).encode()
            audit.verify_seal(expected, True)
            with self.assertRaisesRegex(ValueError, "seal"):
                audit.verify_seal(dict(expected, sha256=previous.LOCK), True)

    def test_reject_repeated_missing_or_boolean_arm(self):
        rows = audit.load_cases(audit.DATA.read_bytes())
        with self.assertRaisesRegex(ValueError, "incomplete"):
            audit.validate_pairs(rows[:-1])
        with self.assertRaisesRegex(ValueError, "duplicate dialogue"):
            audit.validate_pairs(rows + [rows[-1]])
        rows[-1]["arm"] = True
        with self.assertRaisesRegex(ValueError, "arm"):
            audit.validate_pairs(rows)

    def test_multiple_turn_changes_and_blind_duplicate_labels_fail(self):
        rows = audit.load_cases(audit.DATA.read_bytes())
        rows[1]["turns"][0]["text"] += "。"
        rows[1]["turns"][1]["text"] += "。"
        with self.assertRaisesRegex(ValueError, "single-turn"):
            audit.validate_pairs(rows)
        rows = audit.load_cases(audit.DATA.read_bytes())
        for row in rows[:2]:
            row["targets"] = [dict(turn=0, word=row["turns"][0]["text"], kind="other")]
        with self.assertRaisesRegex(ValueError, "single-turn"):
            audit.validate_pairs(rows)

    def test_original_geometry_and_speaker_rules_apply(self):
        rows = synthetic_pair()
        self.assertEqual([(0, 3, 4)], list(previous.labels(rows[0])))
        rows[0]["turns"][1]["speaker"] = "assistant"
        with self.assertRaisesRegex(ValueError, "invalid control"):
            audit.validate_pairs(rows)

    def test_no_implicit_head_or_short_revision(self):
        with patch.object(audit.subprocess, "check_output") as command:
            for commit in ("HEAD", "843ac2f", "", "-" * 40):
                with self.assertRaisesRegex(ValueError, "full frozen"):
                    audit.run(commit, True)
            command.assert_not_called()


class SummaryTests(TestCase):
    def test_replay_prefix_and_pair_counters_match_previous(self):
        rows = synthetic_pair()
        baseline = previous.evaluate(rows, simulate)
        summary = audit.evaluate(rows, simulate)
        self.assertEqual(baseline["total"], summary["total"])
        self.assertEqual(baseline["groups"], summary["groups"])
        self.assertEqual((2, 1, 1, 1, 1, 1, 12), tuple(summary["total"][metric] for metric in
                         ("strict", "paired_strict", "paired_revision_ok", "exact_link",
                          "persisted", "withdrawn_personal", "calls")))
        self.assertEqual(12, summary["performance"]["calls"])

    def test_no_raw_errors_or_previous_digest_in_summary(self):
        rows = synthetic_pair()
        inference = Mock(return_value=({}, dict(life=set()), set()))
        summary = audit.evaluate(rows, inference)
        self.assertEqual((2, 0), (summary["total"]["no_candidate"], summary["total"]["paired_strict"]))
        for term in ("toy/00", "failures", "turns", "targets\":[", previous.LOCK):
            self.assertNotIn(term, json.dumps(summary, ensure_ascii=False))
        for call in inference.call_args_list:
            turns, owner = call.args
            self.assertIn(owner, {"user", "assistant"})
            self.assertTrue(all(set(turn) == {"speaker", "text"} for turn in turns))

    def test_stale_events_and_wrong_owner_are_not_hidden_by_pairing(self):
        def unsafe(turns, owner):
            return simulate(turns[:1], "user")

        total = audit.evaluate(synthetic_pair(), unsafe)["total"]
        self.assertEqual((1, 1, 2, 2, 0), tuple(total[key] for key in
                         ("life_stale", "eligible_stale", "wrong_owner", "prefix_wrong_owner",
                          "paired_revision_ok")))

    def test_replay_and_input_guards_survive_wrapper(self):
        def mutate(turns, owner):
            turns[0]["text"] = "变更"
            return simulate(turns, owner)

        with self.assertRaisesRegex(RuntimeError, "input mutation"):
            audit.evaluate(synthetic_pair(), mutate)
        turns = synthetic_pair()[0]["turns"]
        same = simulate(turns, "user")
        with self.assertRaisesRegex(RuntimeError, "replay"):
            audit.evaluate(synthetic_pair(), Mock(side_effect=[same, same, simulate(turns[:1], "user")]))

    def test_percentiles_use_nearest_rank(self):
        samples = [value * 1_000_000 for value in range(100, 0, -1)]
        self.assertEqual(dict(p50=50, p95=95, p99=99), audit.latency(samples))
