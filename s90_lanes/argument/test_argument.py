import copy
import json
import random
import unittest
from collections import Counter

from s90_integrated.schema import ContractError, ROLES, utf16_offsets, validate_span

from .api import oracle_coverage, predict_arguments
from .corpus import load
from .evaluate import evaluate, facts
from .rank import select
from .spans import Dialogue


def dialogue(*texts):
    return [{"speaker": str(index % 2), "text": text} for index, text in enumerate(texts)]


def span(turns, word, turn=0):
    text = turns[turn]["text"]
    start = text.rindex(word)
    offsets = utf16_offsets(text)
    return [turn, offsets[start], offsets[start + len(word)]]


class FrameTests(unittest.TestCase):
    def test_fusion_boundary_is_distinct_from_proposal(self):
        turns = dialogue("🎈小园收到蓝色布包。", "她打开了。")
        primary = {"span": span(turns, "收到")}
        alternative = {"span": span(turns, "蓝色"), "evidence": ["fusion:alternative"]}
        followup = {"span": span(turns, "打开", 1)}
        offered = [primary, alternative, followup]
        state = Dialogue(turns, offered)
        self.assertEqual(state.by_turn[0], [(3, 5)])
        self.assertIn(tuple(alternative["span"]), state.predicates)
        self.assertEqual([item for item in predict_arguments(turns, offered) if item["predicate"][0]],
                         [item for item in predict_arguments(turns, [primary, followup]) if item["predicate"][0]])
        promoted = dict(alternative, evidence=["fusion:boundary"])
        for order in ([alternative, promoted], [promoted, alternative]):
            self.assertEqual(Dialogue(turns, order).by_turn[0], [(5, 7)])

    def check_frame(self, text, word, **expected):
        turns = dialogue(text)
        output = predict_arguments(turns, [{"span": span(turns, word)}], mode="selected")
        self.assertEqual({item["role"]: item["span"] for item in output},
                         {role: span(turns, value) for role, value in expected.items()})

    def test_prepositions_and_time(self):
        self.check_frame("我昨天在学校用铅笔给小明写了一封信。", "写", actor="我", time="昨天",
                         location="学校", instrument="铅笔", recipient="小明", theme="一封信")

    def test_disposal(self):
        self.check_frame("我把旧书送给了小王。", "送", actor="我", recipient="小王", theme="旧书")
        self.check_frame("她把信放在抽屉里。", "放", actor="她", theme="信", location="抽屉里")

    def test_passive(self):
        self.check_frame("我的手机被小明拿走了。", "拿走", actor="小明", theme="我的手机")
        self.check_frame("杯子被打破了。", "打破", theme="杯子")

    def test_result(self):
        self.check_frame("小明把纸折成了飞机。", "折", actor="小明", theme="纸", result="飞机")
        self.check_frame("他跑得很快。", "跑", actor="他", result="很快")

    def test_pivot(self):
        self.check_frame("妈妈让我去超市买牛奶。", "买", actor="我", location="超市", theme="牛奶")
        self.check_frame("老师让小明帮我买书。", "买", actor="小明", recipient="我", theme="书")

    def test_double_object(self):
        self.check_frame("她给了我一本书。", "给", actor="她", recipient="我", theme="一本书")
        self.check_frame("李雷送了韩梅梅一本书。", "送", actor="李雷", recipient="韩梅梅", theme="一本书")

    def test_dative_pronoun(self):
        self.check_frame("我送书给他。", "送", actor="我", theme="书", recipient="他")

    def test_existence(self):
        self.check_frame("桌子上放着一本书。", "放", location="桌子上", theme="一本书")
        self.check_frame("门口来了一位客人。", "来", location="门口", theme="一位客人")

    def test_state(self):
        self.check_frame("这个问题我不明白。", "明白", experiencer="我", theme="这个问题")
        self.check_frame("小林身体不舒服。", "不舒服", experiencer="小林", theme="身体")
        self.check_frame("我对噪音很失望。", "失望", experiencer="我", theme="噪音")

    def test_cause(self):
        self.check_frame("因为下雨，我取消了野餐。", "取消", cause="下雨", actor="我", theme="野餐")

    def test_beneficiary_and_recipient_are_split_by_following_marker(self):
        self.check_frame("那我替你跟教练请假。", "请假", actor="我", theme="你", recipient="教练")

    def test_short_relative_time_is_a_local_time_span(self):
        self.check_frame("我刚给它洗了澡。", "洗", actor="我", time="刚", recipient="它", theme="澡")

    def test_resultative_complement_is_kept_as_result(self):
        turns = dialogue("袖口破了个口子。")
        output = predict_arguments(turns, [{"span": span(turns, "破")}], mode="selected")
        self.assertEqual({item["role"]: item["span"] for item in output if item["role"] == "result"},
                         {"result": span(turns, "个口子")})

    def test_adjacent_clause_keeps_subject_time_and_location(self):
        self.check_frame("去年我在河堤跑步，扭伤了脚踝。", "扭伤", actor="我", time="去年",
                         location="河堤", theme="脚踝")

    def test_motion_destination_can_end_before_following_predicate(self):
        self.check_frame("你去北厅取票。", "去", actor="你", location="北厅")

    def test_emoji_clock(self):
        self.check_frame("✈️我在 8:30 到学校。", "到", actor="我", time="8:30", location="学校")
        self.check_frame("🎈小沈买了🐱贴纸！", "买", actor="小沈", theme="🐱贴纸")

    def test_clauses(self):
        self.check_frame("小李写信，姐姐读报。", "读", actor="姐姐", theme="报")
        self.check_frame("她说：“我没有拿钱。”", "拿", actor="我", theme="钱")


class ContractTests(unittest.TestCase):
    def test_api(self):
        turns = dialogue("🪁小朱买了风筝。")
        candidates = [{"span": [0, 4, 5], "score": .6, "kind": "explicit", "evidence": []}]
        inputs = copy.deepcopy((turns, candidates))
        actual = predict_arguments(turns, candidates)
        self.assertEqual((turns, candidates), inputs)
        self.assertEqual(actual, predict_arguments(turns, candidates * 2))
        self.assertEqual(actual, predict_arguments(turns, [{"predicate": [0, 4, 5]}]))
        self.assertEqual(actual, json.loads(json.dumps(actual)))
        self.assertIn([0, 2, 4], [item["span"] for item in actual])
        for item in actual:
            self.assertEqual(set(item), {"predicate", "span", "role", "confidence", "evidence"})
            self.assertEqual(item["predicate"], [0, 4, 5])
            self.assertIn(item["role"], ROLES)
            self.assertIsInstance(item["confidence"], float)
            self.assertTrue(0 <= item["confidence"] <= 1)
            self.assertIsInstance(item["evidence"], list)
            self.assertTrue(item["evidence"])
            self.assertEqual(validate_span(item["span"], turns), item["span"])

    def test_invalid_geometry(self):
        turns = dialogue("😀我走了。")
        for invalid in ([0, 1, 2], [0, 3, 3], [True, 0, 2], [1, 0, 1], [0, 0, 20]):
            with self.subTest(invalid=invalid), self.assertRaises(ContractError):
                predict_arguments(turns, [{"span": invalid}])
        with self.assertRaises(ContractError):
            predict_arguments([{"text": "喂"}], [])
        self.assertEqual(predict_arguments(turns, []), [])

    def test_budgets(self):
        turns = dialogue("小吴买了报纸。", "小白带了小说。", "我读完了。")
        candidates = [{"span": span(turns, "读完", 2)}]
        for kwargs in ({"max_per_role": 0}, {"history_window": 999}, {"threshold": -1}, {"method": "bad"}):
            with self.assertRaises(ValueError):
                predict_arguments(turns, candidates, **kwargs)
        pool = predict_arguments(turns, candidates, max_per_role=1)
        self.assertLessEqual(max(Counter(item["role"] for item in pool).values()), 1)
        self.assertEqual(predict_arguments(turns, candidates, mode="selected", threshold=1), [])

    def test_no_future_or_stale(self):
        turns = dialogue("老韩买了茶叶。", "他把它带走了。")
        candidates = [{"span": span(turns, "带走", 1)}]
        actual = predict_arguments(turns, candidates)
        self.assertIn(span(turns, "茶叶"), [item["span"] for item in actual if item["role"] == "theme"])
        self.assertIn(span(turns, "老韩"), [item["span"] for item in actual if item["role"] == "actor"])
        future = turns + dialogue("大家都在讨论茶叶。")
        self.assertEqual(actual, predict_arguments(future, candidates))
        self.assertFalse(any(item["span"][0] == 0 for item in predict_arguments(turns, candidates, history_window=0)))
        long = turns[:1] + dialogue(*(["嗯。"] * 48)) + turns[1:]
        output = predict_arguments(long, [{"span": span(long, "带走", 49)}])
        self.assertTrue(all(item["span"][0] >= 45 for item in output))

    def test_conflicts(self):
        pool = [{"role": role, "span": location, "confidence": .8} for role, location in
                [("actor", [0, 0, 2]), ("theme", [0, 1, 2]), ("actor", [0, 4, 5]),
                 ("experiencer", [0, 3, 4]), ("theme", [1, 0, 2])]]
        self.assertEqual(select(pool, .5), [pool[0], pool[4]])

    def test_random_geometry(self):
        generator = random.Random(90)
        alphabet = "我你他她猫纸小在买送写了给把有位被昨天用🙂🎒𠮷“”空 \ufe0f，；?!。"
        for _ in range(100):
            turns = dialogue(*["".join(generator.choices(alphabet, k=32)) for index in range(3)])
            candidates = []
            for index, turn in enumerate(turns):
                offsets = utf16_offsets(turn["text"])
                for start in (0, 12, 31):
                    candidates.append({"span": [index, offsets[start], offsets[start + 1]]})
            pool = predict_arguments(turns, candidates)
            seen = set()
            for item in pool:
                predicate = tuple(item["predicate"])
                location = tuple(validate_span(item["span"], turns))
                self.assertTrue(location[0] < predicate[0] or (location[0] == predicate[0] and
                                (location[2] <= predicate[1] or location[1] >= predicate[2])))
                key = predicate, item["role"], location
                self.assertNotIn(key, seen)
                seen.add(key)
            self.assertTrue(all((tuple(arg["predicate"]), arg["role"], tuple(arg["span"])) in seen
                                for arg in predict_arguments(turns, candidates, mode="selected")))


class DiagnosticTests(unittest.TestCase):
    def test_mapping_matches_eval_without_double_counting(self):
        event = dict(predicate=self.actor["predicate"], arguments=[self.actor],
                     roles={"actor": self.actor["span"], "theme": self.theme["span"]})
        for gold in ([event], {"events": [event]}):
            result = oracle_coverage([dict(self.row, gold=gold, argument_candidates=[self.actor])])
            self.assertEqual((result["hit"], result["gold"]), (1, 2))
        for roles in ([], {"bad": self.actor["span"]}, {"actor": [0, 0, 100]}):
            with self.assertRaises(ContractError):
                oracle_coverage([dict(self.row, gold=[dict(event, roles=roles)])])

    def setUp(self):
        self.turns = dialogue("我看书。")
        self.actor = {"predicate": [0, 1, 2], "role": "actor", "span": [0, 0, 1]}
        self.theme = {"predicate": [0, 1, 2], "role": "theme", "span": [0, 2, 3]}
        self.row = {"turns": self.turns, "gold": [self.actor, self.theme, self.actor]}

    def test_conditioning(self):
        result = oracle_coverage([self.row])
        self.assertEqual(result["coverage"], 1.)
        self.assertEqual(result["gold"], 2)
        self.assertEqual(result["conditioned_rows"], 1)
        self.assertEqual(set(result["by_role"]), ROLES)
        self.assertEqual(result["by_role"]["theme"]["hit"], 1)
        self.assertEqual(oracle_coverage([])["coverage"], 0.)

    def test_misses(self):
        missing = oracle_coverage([{**self.row, "candidates": []}])
        self.assertEqual(missing["missing_predicate"], 2)
        output = oracle_coverage([{**self.row, "argument_candidates": [{**self.actor, "role": "recipient"}]}])
        self.assertEqual(output["wrong_role"], 1)
        self.assertEqual(output["missing_span"], 1)
        self.assertEqual(output["hit"], 0)
        with self.assertRaises(ContractError):
            oracle_coverage([{**self.row, "gold": [{**self.actor, "role": "invalid"}]}])

    def test_pruning(self):
        turns = dialogue("小明买了书，小明买了纸，小明买了笔，小明买了墨，小明买了尺。", "我借了。")
        gold = {"role": "theme", "span": span(turns, "尺"), "predicate": span(turns, "借", 1)}
        result = oracle_coverage([{"turns": turns, "triples": [gold]}])
        self.assertEqual(result["history"]["pruned"], 1)

    def test_strict_scoring(self):
        event = {"predicate": [0, 1, 2], "arguments": [self.actor], "negated": True, "quoted": False,
                 "hypothetical": False, "factuality": "not_asserted"}
        row = {"turns": self.turns, "gold": {"events": [event]}}
        predicted = {**event, "quoted": True, "factuality": "asserted"}
        upstream = [([predicted], [predicted], [self.actor, self.theme], [self.actor, self.theme])]
        result = evaluate([row], upstream, use_base=True)
        self.assertEqual(result["roles"]["p"], .5)
        self.assertEqual(result["roles"]["r"], 1.)
        self.assertEqual(result["event_accuracy"], 0.)
        self.assertEqual(result["turn_accuracy"], 0.)
        self.assertEqual(result["wrong_predicate_fp"], 0)
        self.assertEqual(result["chosen_gold_roles"], 1)
        self.assertIsNone(result["pool_brier"])
        flags = facts([row], upstream)
        self.assertEqual(flags["negated"]["positive"]["f1"], 1.)
        self.assertEqual(flags["quoted"]["accuracy"], 0.)
        self.assertEqual(flags["factuality"]["accuracy"], 0.)

    def test_missed_events(self):
        rows = load("dev")
        missed = evaluate(rows, [([], [], [], []) for row in rows], use_base=True)
        self.assertEqual(missed["misses"]["no_predicate"], missed["roles"]["gold"])
        self.assertEqual(missed["complete"], 0)
        self.assertEqual(missed["predicate_pool"]["hit"], 0)
        self.assertEqual(missed["history"]["f1"], 0.)
        self.assertIsNone(missed["wrong_reference"])

    def test_splits(self):
        seen = set()
        for split in ("train", "dev", "cal", "challenge"):
            rows = load(split)
            if split == "challenge":
                self.assertGreaterEqual(len(rows), 60)
            roles = set()
            for row in rows:
                for key in (row["id"], tuple(turn["text"] for turn in row["turns"])):
                    self.assertNotIn(key, seen)
                    seen.add(key)
                self.assertGreaterEqual(len(row["turns"]), 2)
                for event in row["gold"]["events"]:
                    self.assertEqual(validate_span(event["predicate"], row["turns"])[0], len(row["turns"]) - 1)
                    for argument in event["arguments"]:
                        roles.add(argument["role"])
                        validate_span(argument["span"], row["turns"])
            self.assertEqual(roles, ROLES)

    def test_long_budget(self):
        rows = load("long")
        self.assertEqual([len(row["turns"]) for row in rows], [20, 24, 30, 50])
        for row in rows:
            events = row["gold"]["events"]
            self.assertTrue(all(event["predicate"][0] == len(row["turns"]) - 1 for event in events))
            for item in predict_arguments(row["turns"], events):
                self.assertLessEqual(item["predicate"][0] - item["span"][0], 4)


if __name__ == "__main__":
    unittest.main()
