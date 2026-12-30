"""New, synthetic development probes for standalone clause operators."""
from collections import Counter
from itertools import product
import re
from unittest import TestCase

from s90_integrated.schema import utf16_offsets
from s90_lanes.integration import clause73 as clause, qualifiers
from s90_lanes.joint.scope import _report_before


def probes():
    """Each item supplies the direction and the exact legal parsing window."""
    for time, cue in product(("半年前", "前几周", "上个月底", "前一阵子", "去年冬天", "那天入睡前", "昨天"),
                             ("梦到", "以为")):
        for prefix in (time + "我一直", "我" + time + "还"):
            yield "opening", prefix + cue + "：", cue
            yield "opening", prefix.replace("我", "她") + cue + "：", None
            yield "opening", prefix + cue + "下雪了：", None
    for prefix, cue, tail in (("我有个", "设想", ""), ("让我们做个", "假设", ""),
                              ("咱们先来打一个", "比方", ""), ("不妨先", "假设", "一下"),
                              ("", "试想", "一下"), ("请", "想象", "一下吧"),
                              ("可以", "假定", ""), ("", "假设", "")):
        line = prefix + cue + tail
        yield "opening", line + "：", cue
        yield "opening", "他写了" + line + "：", None
        yield "opening", line + "吗？", None
        yield "opening", line + "山上有雾：", None
    for topic, (intro, cue) in product(("那件事，", "刚说的这段话", "上条消息，", "这件事情吧，"),
                                       (("我可能", "记错"), ("说不定是我", "记混"),
                                        ("老实说，我也", "记不大清"), ("我", "不确定"))):
        yield "evaluation", topic + intro + cue + "了", cue
        yield "evaluation", topic + intro.replace("我", "他") + cue + "了", None
        yield "evaluation", topic + intro + cue + "日期了", None
        yield "evaluation", topic + intro + cue + "了吗？", None


_BARE = re.compile("梦到|以为|设想|假设|比方|试想|想象|假定|记错|记混|记不大清|不确定")
_RELAY = ("同事转告我，昨天，", "邻居说，当时，", "邻居写道，前几天，", "小丁跟我讲，",
          "老师回复，前几天，老实说，", "她告诉我，", "我说，")
_RESET = ("邻居说。当时，", "她写道，今天我出门，", "他跟我讲，\n前几天，", "小说，当时，",
          "邻居说，换我来说了，", "实话说，", "我今天没睡好，", "他告诉我，“昨天”，")


def measure(arm):
    """Ablate lexical search and structurally constrained recovery on the same windows."""
    tally = Counter()
    for name, text, gold in probes():
        if arm == "lexical":
            hit = _BARE.search(text)
        else:
            hit = getattr(qualifiers, name)(text, 0, len(text))
            if not hit and arm == "combined":
                hit = getattr(clause, name)(text, 0, len(text))
        if hit and gold and hit.group() != gold:
            raise AssertionError("misaligned cue")
        tally[("T" if bool(hit) == bool(gold) else "F") + ("P" if hit else "N")] += 1
    return tally


def owner_measure(arm):
    tally = Counter()
    for prefix in (*_RELAY, *_RESET):
        text = prefix + "我以为："
        before = bool(_report_before(text, len(prefix)))
        hit = clause.owner_unknown(text, 0, len(prefix))
        decision = {"before": before, "bounded": hit, "union": before or hit}[arm]
        tally[("T" if decision == (prefix in _RELAY) else "F") + ("P" if decision else "N")] += 1
    return tally


class CurrentWindow(TestCase):
    def test_development_ablation(self):
        self.assertEqual(measure("lexical"), dict(TP=52, FP=128))
        self.assertEqual(measure("combined"), dict(TP=52, TN=128))
        self.assertLess(measure("qualified")["TP"], 52)

    def test_original_span_and_direction(self):
        for name, text, gold in probes():
            with self.subTest(name=name, text=text):
                first = "🧭👨‍👩‍👦❄️  "
                full = first + text + "。她也记错了。"
                left, right = len(first), len(first + text)
                result = (getattr(qualifiers, name)(full, left, right)
                          or getattr(clause, name)(full, left, right))
                other = clause.evaluation if name == "opening" else clause.opening
                self.assertFalse(other(full, left, right))
                if not gold:
                    self.assertIsNone(result)
                    continue
                offsets = utf16_offsets(full)
                self.assertIs(result.string, full)
                a, b = result.span()
                data = full.encode("utf-16-le")
                self.assertEqual(data[offsets[a]*2:offsets[b]*2].decode("utf-16-le"), gold)

    def test_cancelled_operators_and_extra_content(self):
        for text in ("我记错了", "她说的那件事我可能记错了", "那句话我没记错",
                     "这件事不是我记混了", "那件事我记错了：今天才收到", "这段话我记错的是主题",
                     "我们没有做个假设：", "请勿想象一下：", "我把试想当标题：", "设想一下", "假设的前提：",
                     "上个月底我从没梦到：", "上个月底我也可能梦到过朋友：", "“试想一下：”"):
            with self.subTest(text=text):
                self.assertIsNone(clause.evaluation(text, 0, len(text)))
                self.assertIsNone(clause.opening(text, 0, len(text)))

    def test_bounds_and_adversarial_spacing(self):
        for fn, beginning, ending in ((clause.opening, "前几天", "我梦见："),
                                      (clause.evaluation, "这件事，", "可能是我记错了")):
            for spacing in ("\u2028", "\v", "\r", "\n", " " * 100000):
                text = beginning + spacing + ending
                self.assertIsNone(fn(text, 0, len(text)))
            text = beginning + " " * (64 - len(beginning + ending)) + ending
            self.assertTrue(fn(text, 0, 64))
            self.assertFalse(fn(text + " ", 0, 65))
            for left, right in ((-1, 64), (0, 65), (1, 0), (0, 0)):
                self.assertFalse(fn(text, left, right))

    def test_owner_guard_and_closure(self):
        self.assertEqual(owner_measure("bounded"), dict(TP=7, TN=8))
        for prefix in (*_RELAY, *_RESET):
            with self.subTest(prefix=prefix):
                text = prefix + "我以为："
                self.assertEqual(clause.owner_unknown(text, 0, len(prefix)), prefix in _RELAY)
                self.assertFalse(clause.owner_unknown(text, len(prefix), len(prefix)))
        text = "她告诉我，当时，"
        self.assertFalse(clause.owner_unknown(text, 5, len(text)))
        for text in ("她告诉我，" + " " * 80 + "昨天，", "她告诉我，昨天，当时，老实说，"):
            self.assertFalse(clause.owner_unknown(text, 0, len(text)))
