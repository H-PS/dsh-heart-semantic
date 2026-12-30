"""Complement roles should survive different cuts of the same predicate."""
import unittest

from s90_lanes.eval.dataset import surface
from s90_lanes.eval.worker import check_projection, project
from s90_lanes.joint import bind_roles
from s90_lanes.joint.evidence import decode_local
from s90_lanes.predicate.api import predict_engine_candidates

from .test_evidence import dialogue
from .test_role_boundaries import proposal, roles


class ComplementTests(unittest.TestCase):
    def check_cuts(self, text, words, **expected):
        turns = dialogue(text)
        for word in words:
            with self.subTest(text=text, predicate=word):
                seed = proposal(text, word)
                out = bind_roles(turns, [seed])
                check_projection(project(out))
                event, = out["events"]
                self.assertEqual(event["predicate"], seed["span"])
                self.assertEqual({a["role"]: surface(turns, a["span"]) for a in event["arguments"]}, expected)
                self.assertEqual(roles(event), {k: proposal(text, v)["span"] for k, v in expected.items()})
                pool = {(a["role"], tuple(a["span"])) for a in out["argument_candidates"]}
                self.assertTrue(all((role, tuple(span)) in pool for role, span in roles(event).items()))

    def test_calendar_and_clock_ranges_are_one_time(self):
        for when in ("下个月十五号下午三点半", "下周一上午九点左右", "周三下午三点至五点",
                     "明天上午8:30到10:00", "月底之前", "两小时后"):
            self.check_cuts(f"🎈小唐把展览推迟到{when}。", ("推迟", "推迟到"),
                            actor="小唐", theme="展览", time=when)
        self.check_cuts("我把会议定在周五下午3:30到5:00了没？", ("定", "定在"),
                        actor="我", theme="会议", time="周五下午3:30到5:00")

    def test_location_is_not_a_short_result_or_part_of_a_time(self):
        for site in ("窗台上", "书桌的右下角", "成都东站", "明天书店"):
            self.check_cuts(f"我把包裹放在{site}。", ("放", "放在"),
                            actor="我", theme="包裹", location=site)
        self.check_cuts("小周把行李移到储物柜里面。", ("移", "移到"),
                        actor="小周", theme="行李", location="储物柜里面")
        self.check_cuts("我把信投入信箱里。", ("投", "投入"), actor="我", theme="信", location="信箱里")

    def test_change_marker_takes_precedence_over_date_and_place(self):
        for value in ("周六", "下周五下午三点", "成都", "在家办公", "一间大会议室"):
            self.check_cuts(f"小林把计划改成{value}。", ("改", "改成"),
                            actor="小林", theme="计划", result=value)
        self.check_cuts("小林把地点改为成都东站。", ("改", "改为"),
                        actor="小林", theme="地点", result="成都东站")
        self.check_cuts("🎈我把纸折成了漂亮的小船。", ("折", "折成"),
                        actor="我", theme="纸", result="漂亮的小船")

    def test_degree_keeps_its_polarity_and_full_span(self):
        self.check_cuts("小吴把窗户擦得不太干净。", ("擦", "擦得"),
                        actor="小吴", theme="窗户", result="不太干净")
        self.check_cuts("他跑得很快。", ("跑", "跑得"), actor="他", result="很快")

    def test_lexical_endings_and_objects_remain_objects(self):
        for word, obj in [("完成", "作业"), ("达成", "协议"), ("收到", "包裹"),
                          ("得到", "奖牌"), ("买到", "电影票"), ("买", "三天的口粮")]:
            self.check_cuts(f"小王{word}了{obj}。", (word,), actor="小王", theme=obj)

    def test_clock_range_replaces_only_a_time_in_the_previous_frame(self):
        turns = dialogue("你周三去书店。", "不是在周五下午三点到五点吗？")
        out = bind_roles(turns)
        first, reply = out["events"]
        self.assertEqual(roles(reply), {"time": [1, 3, 12]})
        self.assertFalse(reply["memory_eligible"])
        self.assertNotIn("antecedent", reply["arguments"][0])
        link, = [c["alignment"] for c in out["candidates"] if c["predicate"] == reply["predicate"]]
        anchor, = link["anchors"]
        self.assertEqual((anchor["role"], anchor["span"]), ("time", roles(first)["time"]))

    def test_unseeded_complements(self):
        for text, expected in [
                ("我把会议改到下周三下午三点左右。", dict(actor="我", theme="会议", time="下周三下午三点左右")),
                ("我把会议改到下个月十五号下午三点半。", dict(actor="我", theme="会议", time="下个月十五号下午三点半")),
                ("我把会议定在周五下午3:30到5:00。", dict(actor="我", theme="会议", time="周五下午3:30到5:00")),
                ("我把会议改成下周五下午三点。", dict(actor="我", theme="会议", result="下周五下午三点")),
                ("我把包裹放在成都东站。", dict(actor="我", theme="包裹", location="成都东站")),
                ("我把纸折成了漂亮的小船。", dict(actor="我", theme="纸", result="漂亮的小船")),
                ("小吴把窗户擦得不太干净。", dict(actor="小吴", theme="窗户", result="不太干净")),
                ("小林把计划改成在家办公。", dict(actor="小林", theme="计划", result="在家办公")),
                ("小林把地点改为成都东站。", dict(actor="小林", theme="地点", result="成都东站"))]:
            self.check_unseeded(text, expected)

    def check_unseeded(self, text, expected):
        turns = dialogue(text)
        internal = bind_roles(turns)
        self.assertEqual(project(internal)["candidates"], project(decode_local(turns))["candidates"])
        engine = predict_engine_candidates(turns)
        for tag, out in [("own", internal), ("engine", bind_roles(turns, engine))]:
            with self.subTest(text=text, route=tag):
                check_projection(project(out))
                event, = out["events"]
                self.assertEqual(roles(event), {k: proposal(text, v)["span"] for k, v in expected.items()})

    def test_only_matching_stem_and_compound_protect_the_constituents(self):
        text = "🎈我把包裹放在成都东站。"
        turns = dialogue(text)
        stem, compound = (proposal(text, word, .3) for word in ("放", "放在"))
        part = proposal(text, "站", 1.)
        paired = bind_roles(turns, [part, compound, stem])
        event, = paired["events"]
        self.assertIn(event["predicate"], [stem["span"], compound["span"]])
        self.assertEqual(roles(event)["location"], [0, 8, 12])
        probe, = [c for c in paired["candidates"] if c["predicate"] == part["span"]]
        self.assertEqual(probe["complement_boundary"], dict(predicate=stem["span"], span=[0, 8, 12]))
        self.assertEqual(probe["confidence"], part["score"])
        for single in (stem, compound):
            out = bind_roles(turns, [single, part])
            self.assertFalse(any("complement_boundary" in c for c in out["candidates"]))
            self.assertEqual(out["events"][0]["predicate"], part["span"])

    def test_manner_between_other_arguments_is_not_part_of_an_np(self):
        self.check_cuts("🎈小林在教室里用剪刀小心地把纸剪成了三角形。", ("剪成",),
                        actor="小林", location="教室里", instrument="剪刀", theme="纸", result="三角形")
        self.check_cuts("我用毛笔把字工整地写在纸上。", ("写", "写在"),
                        actor="我", instrument="毛笔", theme="字", location="纸上")
        self.check_cuts("小刘慢慢地把花瓶移到窗边。", ("移", "移到"),
                        actor="小刘", theme="花瓶", location="窗边")
        self.check_cuts("小吴在草地上轻轻地放下行李。", ("放下",),
                        actor="小吴", location="草地上", theme="行李")

    def test_explicit_method_with_internal_marker_is_one_instrument(self):
        for cue, method in [("以", "邮寄的方式"), ("通过", "在线投票的形式"),
                            ("用", "打车的方式"), ("以", "每小时六十公里的速度")]:
            self.check_cuts(f"小王{cue}{method}把货送到车站。", ("送", "送到"),
                            actor="小王", instrument=method, theme="货", location="车站")
        self.check_cuts("我把活动改成在线投票的形式。", ("改", "改成"),
                        actor="我", theme="活动", result="在线投票的形式")

    def test_compound_time_before_location_and_method(self):
        for when in ("昨晚七点到九点", "周三上午8:30至10:00", "下个月十五号下午三点半", "今天上午九点左右"):
            self.check_cuts(f"小唐{when}在厨房用搅拌机把苹果打成果泥。", ("打", "打成"),
                            actor="小唐", time=when, location="厨房", instrument="搅拌机",
                            theme="苹果", result="果泥")

    def test_duration_is_not_the_product_of_an_action(self):
        for duration in ("三天", "一个半小时", "半个小时", "二十分钟"):
            self.check_cuts(f"小林跑了{duration}。", ("跑",), actor="小林", time=duration)
        self.check_cuts("小林把时长改成了二十分钟。", ("改", "改成"),
                        actor="小林", theme="时长", result="二十分钟")

    def test_unseeded_method_and_duration(self):
        for text, expected in [
                ("小王以邮寄的方式把货送到车站。", dict(actor="小王", instrument="邮寄的方式", theme="货", location="车站")),
                ("我用毛笔把字工整地写在纸上。", dict(actor="我", instrument="毛笔", theme="字", location="纸上")),
                ("小王通过在线投票的形式把会期定在周三。", dict(actor="小王", instrument="在线投票的形式", theme="会期", time="周三")),
                ("小唐昨晚七点到九点在厨房用搅拌机把苹果打成果泥。",
                 dict(actor="小唐", time="昨晚七点到九点", location="厨房", instrument="搅拌机", theme="苹果", result="果泥")),
                ("小刘慢慢地把花瓶移到窗边。", dict(actor="小刘", theme="花瓶", location="窗边")),
                ("小林跑了一个半小时。", dict(actor="小林", time="一个半小时")),
                ("小林等了二十分钟。", dict(actor="小林", time="二十分钟"))]:
            self.check_unseeded(text, expected)

    def test_method_cue_can_be_an_independent_verb(self):
        self.check_cuts("小林通过了考试。", ("通过",), actor="小林", theme="考试")
        self.check_cuts("小林在草地旁收拾工具。", ("收拾",), actor="小林", location="草地旁", theme="工具")
        text = "🎈小林通过在线投票的方式把会期定在周三。"
        turns = dialogue(text)
        method, action = proposal(text, "通过", 1.), proposal(text, "定")
        only = bind_roles(turns, [method])
        self.assertEqual(only["events"][0]["predicate"], method["span"])
        self.assertNotIn("complement_boundary", only["candidates"][0])
        pair = bind_roles(turns, [method, action])
        self.assertEqual(pair["events"][0]["predicate"], action["span"])
        self.assertEqual(pair["candidates"][0]["complement_boundary"]["span"], [0, 4, 13])
