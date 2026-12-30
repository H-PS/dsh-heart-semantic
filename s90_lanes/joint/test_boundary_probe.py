"""Development-only paired checks for the boundaries of promoted readings."""
import unittest
from collections import Counter

from s90_lanes.eval.dataset import read_rows, surface
from s90_lanes.eval.recompute import cross_check, diagnostics
from s90_lanes.eval.worker import check_projection, project
from s90_lanes.joint import bind_roles
from s90_lanes.joint.evidence import decode_composed
from s90_lanes.predicate.api import predict_engine_candidates

from .test_evidence import dialogue


class BoundaryDiagnosis(unittest.TestCase):
    def test_polar(self):
        for text in ("你给车胎打气了没？", "你给电瓶充电了没有？", "你给桌子刷漆了没？",
                     "你给电脑贴膜了吗？", "我给鱼缸换水了。", "你给文具店送货了没？",
                     "你给小周蛋糕了没？", "你给学校礼物了没有？", "你给小周送花了没？",
                     "🎈你买车票了没？", "你给小周寄了两本书没有？", "小王去公园了没有？",
                     "你洗衣服了没有？", "你洗过衣服没有？", "你看过这本书没有？",
                     "你把手表放在桌上了没？", "你把早餐送给小林了没？",
                     "小许打车花了三十元。", "小林去修车了没？"):
            turns = dialogue(text)
            for tag, pool in (("orig", None), ("engine", predict_engine_candidates(turns))):
                with self.subTest(text=text, pool=tag):
                    result = bind_roles(turns, pool)
                    self.assertTrue(result["candidates"])
                    self.assertTrue(result["events"])
                    for a in result["triples"]:
                        self.assertFalse(surface(turns, a["span"]).endswith(("了没", "了没有", "过没有")))
                    if text.endswith("？"):
                        self.assertFalse(any(e["memory_eligible"] for e in result["events"]))
                    if "送货" in text or "送花" in text:
                        self.assertFalse(any("argument_boundary" in c for c in result["candidates"]))

    def test_examples(self):
        for turns in [dialogue("小王买了衣服吗？", "她回答没有。"), dialogue("小林表示小赵买了茶。"),
                      dialogue("他昨天说小许明早去公园。"), dialogue("小陈说服了小吴。"),
                      dialogue("小林在群里说：“今天停水。”"), dialogue("小叶没说过那件事。")]:
            with self.subTest(text=turns[-1]["text"]):
                result = bind_roles(turns)
                check_projection(project(result))
                self.assertTrue(result["candidates"])
                self.assertTrue(result["events"])
                self.assertFalse(any("argument_boundary" in c for c in result["candidates"]))

    def test_dev(self):
        rows = read_rows("dev")
        for name, arm in (("composed", decode_composed), ("aligned", bind_roles),
                          ("engine-pool", lambda t: bind_roles(t, predict_engine_candidates(t)))):
            outputs = {}
            details = Counter()
            for row in rows:
                decoded = arm(row["turns"])
                outputs[row["id"]] = project(decoded)
                gold = {tuple(e["predicate"]): e["roles"] for e in row["gold"]["events"]}
                for a in decoded["triples"]:
                    key = tuple(a["predicate"])
                    target = gold.get(key, {}).get(a["role"])
                    if target != a["span"]:
                        category = ("predicate" if key not in gold else "slot" if not target
                                    else "history" if target[0] != a["span"][0] else "boundary")
                        details[category, a["role"]] += 1
            with self.subTest(arm=name):
                metrics = cross_check(rows, outputs)
                pool = diagnostics(rows, outputs)["argument_pool"]
                self.assertGreater(metrics["role_hit"], 0)
                self.assertEqual(metrics["role_predicted"] - metrics["role_hit"], sum(details.values()), details)
                self.assertEqual(pool["correct_outside_pool"], 0)
                self.assertEqual(metrics["argument_oracle_hit"] - metrics["role_hit"], pool["in_pool_missed"])
