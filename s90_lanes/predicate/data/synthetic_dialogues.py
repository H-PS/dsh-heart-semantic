"""Synthetic Chinese multi-turn predicate data used only for local development."""
from __future__ import annotations

from typing import Any


def _case(case_id: str, turns: list[dict[str, str]], gold: list[tuple[int, str]], family: str, split: str = "train") -> dict[str, Any]:
    return {
        "id": case_id,
        "split": split,
        "family": family,
        "turns": turns,
        "gold": [{"turn": turn, "surface": surface, "occurrence": 0} for turn, surface in gold],
    }


def _t(text: str, speaker: str = "A") -> dict[str, str]:
    return {"speaker": speaker, "text": text}


_ROWS = [
    ("act01", [_t("我想去吃饭，然后整理房间。")], [(0, "想"), (0, "去"), (0, "吃"), (0, "整理")], "action"),
    ("act02", [_t("请帮我收拾桌面并签收快递。")], [(0, "帮"), (0, "收拾"), (0, "签收")], "action"),
    ("act03", [_t("下午我会发送通知，再联系小陈。")], [(0, "发送"), (0, "通知"), (0, "联系")], "action"),
    ("act04", [_t("他拿钥匙打开抽屉，取出文件。")], [(0, "拿"), (0, "打开"), (0, "取"), (0, "出")], "action"),
    ("cmp01", [_t("会议后我想留下来继续整理。")], [(0, "想"), (0, "留下来"), (0, "整理")], "compound"),
    ("cmp02", [_t("请把旧票取回来，别放在门外。")], [(0, "取回来"), (0, "放")], "compound"),
    ("cmp03", [_t("这个答案我终于做出来了。")], [(0, "做出来")], "compound"),
    ("cmp04", [_t("昨晚太吵，我一直睡不着。")], [(0, "睡不着")], "compound_state"),
    ("cmp05", [_t("我看不懂这段生僻字，只好重读。")], [(0, "看不懂"), (0, "重读")], "compound_state"),
    ("cmp06", [_t("他听得到门外的声音，也走进去查看。")], [(0, "听得到"), (0, "走进去"), (0, "查看")], "compound"),
    ("state01", [_t("我很担心明天的天气。")], [(0, "担心")], "state"),
    ("state02", [_t("她喜欢收集旧明信片。")], [(0, "喜欢"), (0, "收集")], "state"),
    ("state03", [_t("我相信你能完成这件事。")], [(0, "相信"), (0, "完成")], "state"),
    ("state04", [_t("他希望周末去看展。")], [(0, "希望"), (0, "去"), (0, "看")], "state"),
    ("state05", [_t("我不知道她是否记得这件事。")], [(0, "知道"), (0, "记得")], "state"),
    ("single01", [_t("请拉一下窗帘。")], [(0, "拉")], "single"),
    ("single02", [_t("我想把这件事说明白。")], [(0, "想"), (0, "说明")], "single"),
    ("single03", [_t("水开了，先烧一壶茶。")], [(0, "烧")], "single"),
    ("single04", [_t("杯子从桌边摔了下来。")], [(0, "摔")], "implicit"),
    ("single05", [_t("请推门进去，不要站在外面。")], [(0, "推"), (0, "进去"), (0, "站")], "single"),
    ("multi01", [_t("我先洗手，再做饭，最后出门。")], [(0, "洗"), (0, "做饭"), (0, "出门")], "multi_event"),
    ("multi02", [_t("先检查数据，接着修改表格并保存。")], [(0, "检查"), (0, "修改"), (0, "保存")], "multi_event"),
    ("multi03", [_t("她打开灯、拿书、坐下阅读。")], [(0, "打开"), (0, "拿"), (0, "坐下"), (0, "阅读")], "multi_event"),
    ("multi04", [_t("我们买菜、切菜，然后煮汤。")], [(0, "买"), (0, "切"), (0, "煮")], "multi_event"),
    ("ba01", [_t("请把门打开。")], [(0, "打开")], "implicit"),
    ("ba02", [_t("她把杯子放回架子上。")], [(0, "放回")], "implicit_compound"),
    ("ba03", [_t("我将花盆搬进阳台，再浇水。")], [(0, "搬"), (0, "浇")], "implicit"),
    ("ba04", [_t("他把电脑关上了。")], [(0, "关上")], "implicit"),
    ("obj01", [_t("我买了书和笔。")], [(0, "买")], "multi_object"),
    ("obj02", [_t("她给小李和小周发了邀请。")], [(0, "给"), (0, "发")], "multi_object"),
    ("obj03", [_t("把文件、照片和录音都保存好。")], [(0, "保存好")], "multi_object"),
    ("obj04", [_t("他同时通知客户和同事。")], [(0, "通知")], "multi_object"),
    ("ellipsis01", [_t("谁来收拾桌面？"), _t("我来。", "B")], [(0, "收拾"), (1, "来")], "ellipsis"),
    ("ellipsis02", [_t("明天还去吗？"), _t("去。", "B")], [(0, "去"), (1, "去")], "ellipsis"),
    ("ellipsis03", [_t("谁负责取回来？"), _t("我做。", "B")], [(0, "负责"), (0, "取回来"), (1, "做")], "ellipsis"),
    ("ellipsis04", [_t("要不要先检查？"), _t("好，我来。", "B")], [(0, "检查"), (1, "来")], "ellipsis"),
    ("ellipsis05", [_t("你能把灯打开吗？"), _t("可以。", "B")], [(0, "打开"), (1, "可以")], "ellipsis"),
    ("neg01", [_t("我没有取回来那本书。")], [(0, "取回来")], "negation"),
    ("neg02", [_t("她不喜欢等待，也不想留下来。")], [(0, "喜欢"), (0, "等待"), (0, "想"), (0, "留下来")], "negation"),
    ("neg03", [_t("别把文件删掉，先保存。")], [(0, "删"), (0, "保存")], "negation"),
    ("hyp01", [_t("如果下雨，我就把花盆搬进屋。")], [(0, "下雨"), (0, "搬")], "hypothesis"),
    ("hyp02", [_t("要是他来，我们再讨论方案。")], [(0, "来"), (0, "讨论")], "hypothesis"),
    ("hyp03", [_t("假如能做出来，就发给大家看。")], [(0, "做出来"), (0, "发"), (0, "看")], "hypothesis"),
    ("quote01", [_t("小陶说：“我已经签收快递了。”")], [(0, "说"), (0, "签收")], "reported"),
    ("quote02", [_t("他说自己喜欢读书。")], [(0, "说"), (0, "喜欢"), (0, "读")], "reported"),
    ("quote03", [_t("新闻提到火车晚点并改变路线。")], [(0, "提到"), (0, "晚点"), (0, "改变")], "reported"),
    ("aspect01", [_t("我已经整理好了资料。")], [(0, "整理好")], "aspect"),
    ("aspect02", [_t("他正在等待回信。")], [(0, "等待")], "aspect"),
    ("aspect03", [_t("她去过那家店，也买过茶。")], [(0, "去过"), (0, "买过")], "aspect"),
    ("aspect04", [_t("灯亮着，门开着。")], [(0, "亮"), (0, "开")], "aspect"),
    ("rare01", [_t("请拧紧瓶盖，再灌水。")], [(0, "拧"), (0, "灌")], "open_class"),
    ("rare02", [_t("他摘下耳机，擦干桌面。")], [(0, "摘"), (0, "擦")], "open_class"),
    ("rare03", [_t("把米蒸熟，盛到碗里。")], [(0, "蒸熟"), (0, "盛到")], "open_class"),
    ("rare04", [_t("她扔掉旧盒子，换上新的。")], [(0, "扔掉"), (0, "换上")], "open_class"),
    ("rare05", [_t("请按下按钮并推开挡板。")], [(0, "按下"), (0, "推开")], "open_class"),
    ("history01", [_t("上周我借给他一本书。"), _t("后来他还回来了。", "B")], [(0, "借"), (1, "还回来")], "cross_turn"),
    ("history02", [_t("昨天谁拿走了钥匙？"), _t("小林拿的。", "B")], [(0, "拿走"), (1, "拿")], "cross_turn"),
    ("history03", [_t("我把报告发给小周。"), _t("她收到了。", "B")], [(0, "发"), (1, "收到")], "cross_turn"),
    ("history04", [_t("那盏灯怎么关？"), _t("按这里就好。", "B")], [(0, "关"), (1, "按")], "cross_turn"),
    ("history05", [_t("谁把窗户打开了？"), _t("风吹开的。", "B")], [(0, "打开"), (1, "吹开")], "cross_turn"),
    ("mixed01", [_t("我喜欢先读说明，再安装软件。")], [(0, "喜欢"), (0, "读"), (0, "安装")], "mixed"),
    ("mixed02", [_t("他担心忘记，所以记录下来。")], [(0, "担心"), (0, "忘记"), (0, "记录下来")], "mixed"),
    ("mixed03", [_t("我希望把问题问清楚并回答。")], [(0, "希望"), (0, "问清楚"), (0, "回答")], "mixed"),
    ("mixed04", [_t("她觉得这件事很重要，决定留下来。")], [(0, "觉得"), (0, "决定"), (0, "留下来")], "mixed"),
    ("mixed05", [_t("我需要把照片传出去，给大家看。")], [(0, "需要"), (0, "传出去"), (0, "给"), (0, "看")], "mixed"),
    ("mixed06", [_t("他醒来后喝水、洗脸、出门。")], [(0, "醒来"), (0, "喝"), (0, "洗"), (0, "出门")], "mixed"),
    ("mixed07", [_t("请把蓝色雨伞靠在门口。")], [(0, "靠")], "open_class"),
    ("mixed08", [_t("她把照片贴到墙上，再拍下来。")], [(0, "贴到"), (0, "拍下来")], "implicit_compound"),
    ("mixed09", [_t("这个消息让我很高兴。")], [(0, "让"), (0, "高兴")], "causative"),
    ("mixed10", [_t("他把盘子洗干净了。")], [(0, "洗干净")], "resultative"),
    ("mixed11", [_t("小孩哭着跑出去。")], [(0, "哭"), (0, "跑出去")], "continuous"),
    ("mixed12", [_t("我先想一想，再决定要不要去。")], [(0, "想"), (0, "决定"), (0, "去")], "continuous"),
]


SCENARIOS: list[dict[str, Any]] = []
for index, (case_id, turns, gold, family) in enumerate(_ROWS):
    split = "dev" if index >= 52 else "train"
    SCENARIOS.append(_case(case_id, turns, gold, family, split))


def _find_occurrence(text: str, surface: str, occurrence: int) -> tuple[int, int]:
    cursor = 0
    for _ in range(occurrence + 1):
        start = text.find(surface, cursor)
        if start < 0:
            raise ValueError(f"surface {surface!r} not found in {text!r}")
        cursor = start + len(surface)
    return start, start + len(surface)


def gold_spans(row: dict[str, Any]) -> list[tuple[int, int, int]]:
    result = []
    for item in row["gold"]:
        text = row["turns"][item["turn"]]["text"]
        start, end = _find_occurrence(text, item["surface"], int(item.get("occurrence", 0)))
        result.append((int(item["turn"]), start, end))
    return result


def load_split(split: str = "train") -> list[dict[str, Any]]:
    if split not in {"train", "dev", "all"}:
        raise ValueError(f"unknown split: {split}")
    return [row for row in SCENARIOS if split == "all" or row["split"] == split]
