"""Deterministic sidecar judgments for polarity, quotation/reporting and modality.

These cues are language-general structural signals. They never alter the
standard triple output and never read evaluation labels.
"""
from __future__ import annotations

import re

NEG_CUES = ("没有", "没", "未", "不", "别", "勿", "莫", "非", "无",
            "否认", "并非", "从未", "毫不")
HYP_CUES = ("如果", "假如", "要是", "若", "万一", "假设", "倘若",
            "希望", "打算", "准备", "计划", "想要", "可能", "也许", "应该", "估计")
REPORT_CUES = ("说", "告诉", "宣布", "通知", "转述", "表示", "称", "提醒",
               "提到", "写道", "问", "回答", "据说", "听说")
QUOTE_RE = re.compile(r"“([^”]*)”|「([^」]*)」|『([^』]*)』|\"([^\"]*)\"")


def u16_offsets(text: str) -> list[int]:
    out = [0]
    for ch in text:
        out.append(out[-1] + (2 if ord(ch) > 0xFFFF else 1))
    return out


def _cues(text: str, cues) -> list[str]:
    return [c for c in cues if c in text]


def quote_spans_u16(text: str) -> list[tuple[int, int]]:
    offs = u16_offsets(text)
    spans = []
    for m in QUOTE_RE.finditer(text):
        spans.append((offs[m.start()], offs[m.end()]))
    return spans


def judge_turn(text: str) -> dict:
    neg = _cues(text, NEG_CUES)
    hyp = _cues(text, HYP_CUES)
    rep = _cues(text, REPORT_CUES)
    quotes = quote_spans_u16(text)
    quotation = bool(quotes)
    reported = bool(rep) or quotation
    if hyp:
        modality = "hypothetical"
    elif reported:
        modality = "reported"
    else:
        modality = "factual"
    return {
        "polarity": "negated" if neg else "affirmed",
        "modality": modality,
        "negation": bool(neg), "hypothetical": bool(hyp),
        "quotation": quotation, "reported_speech": reported,
        "source": "reported" if reported else "speaker",
        "cues": {"negation": neg, "hypothetical": hyp, "reporting": rep},
        "quote_spans_u16": [list(s) for s in quotes],
    }


def analyze_dialogue(turns: list[dict], triples: list[dict]) -> dict:
    turn_info = [judge_turn(t["text"]) for t in turns]
    frames = {}
    for tri in triples:
        p = tuple(tri["predicate"])
        if p in frames:
            continue
        t, start, end = p
        info = turn_info[t]
        in_quote = any(qa <= start and end <= qb for qa, qb in info["quote_spans_u16"])
        if in_quote and info["quotation"]:
            source = "quoted_other"
        elif info["reported_speech"]:
            source = "reported"
        else:
            source = "speaker"
        frames[p] = {
            "predicate": list(p), "polarity": info["polarity"],
            "modality": info["modality"],
            "in_quotation": bool(in_quote), "source": source,
            "negation_cue": info["negation"], "hypothetical": info["hypothetical"],
            "reported_speech": info["reported_speech"],
        }
    public_turns = [{k: v for k, v in info.items() if k != "quote_spans_u16"}
                    for info in turn_info]
    return {"turns": public_turns, "frames": [frames[k] for k in sorted(frames)]}
