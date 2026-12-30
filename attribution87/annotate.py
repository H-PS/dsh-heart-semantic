#!/usr/bin/env python3
"""High-precision, predicate-scoped factuality and source sidecar.

This module reads dialogue text and *final* standard prediction triples.  It
never emits or changes roles, spans, confidences, or prediction files.  When a
linguistic scope cannot be established reliably it abstains with ``unknown``.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

SCHEMA = "heart.attribution87.v1"


class AttributionError(ValueError):
    """Invalid input, invalid prediction geometry, or unsafe output path."""


@dataclasses.dataclass(frozen=True)
class Cue:
    kind: str
    subtype: str
    start: int
    end: int
    text: str


@dataclasses.dataclass
class Quote:
    qid: int
    opener: str
    closer: str
    open: int
    close: int | None
    content_start: int
    content_end: int

    @property
    def closed(self) -> bool:
        return self.close is not None

    def bounds(self, n: int) -> tuple[int, int]:
        return self.content_start, (self.content_end if self.closed else n)


OPEN_TO_CLOSE = {"“": "”", "「": "」", "『": "』", "‘": "’", '"': '"'}
CLOSE_TO_OPEN = {v: k for k, v in OPEN_TO_CLOSE.items()}

NEG_RE = re.compile(r"并未|并非|绝非|从未|毫不|尚未|未曾|不曾|没有|没|未|不|勿|别|莫")
NEG_PROTECT_RE = re.compile(
    r"非常|未来|未免|未然|未知|未必|不错|不少|不同|不仅|不但|不只|不光|不过|不断|不时|"
    r"不管|不论|无论|不料|不妨|不禁|不由得|不由|差不多|了不起|对不起|不安|不满|不可思议|"
    r"没问题|没关系|没错|没事|不要紧|不久|没想到|特别|区别|类别|告别|别人|别的|别处|别样|"
    r"分别|识别|性别|个别|级别|差别|离别|别墅|别名|别致|莫名|莫名其妙|莫过于"
)
AMB_NEG_RE = re.compile(r"无法|难以|很难|未必|谈不上|谈不上|不屑")

HYP_RE = re.compile(
    r"如果|假如|要是|倘若|假使|如若|若是|万一|一旦|只要|"
    r"可能|也许|或许|未必|应该|应当|打算|计划|准备|想要|希望|试图|争取"
)
CONDITIONAL = {"如果", "假如", "要是", "倘若", "假使", "如若", "若是", "万一", "一旦", "只要"}

REPORT_RE = re.compile(
    r"据报道|报道称|有消息称|据说|据称|听说|传言|声称|宣称|宣布|通知|转述|告诉|"
    r"提醒|警告|表示|指出|强调|提到|写道|回答|答复|询问|问道|问起|追问|反问|解释说|解释|说|问"
)
REPORT_PROTECT_RE = re.compile(
    r"小说|学说|说明|传说|问题|学问|访问|顾问|疑问|问候|问卷|问号|问路|过问"
)
HEARSAY = {"据报道", "报道称", "有消息称", "据说", "据称", "听说", "传言"}

CONTRAST_RE = re.compile(r"但是|可是|不过|然而|而是|但|却")
SEQUENTIAL_RE = re.compile(r"然后|接着|随后|于是|后来|反而|就|便")
ADDITIVE_RE = re.compile(r"而且|并且|也|还|又|并")
COMPLETION_RE = re.compile(
    r"\s*(?:完(?:了)?(?:这|那)?(?:一|两|几)?(?:句|声|次)?(?:话|事情)?|"
    r"了(?:一|两|几)?(?:句|声|次)(?:话)?|了(?:这|那|些)?(?:件)?事|了什么|了谎)"
)
LEAD_ONLY_RE = re.compile(
    r"(?:给|对|向|跟)?(?:他|她|我|你|我们|你们|他们|她们|大家|众人|所有人|对方|"
    r"小明|小王|小李|老师|朋友|妈妈|爸爸|母亲|父亲|医生|记者)(?:们)?"
    r"(?:说|称|问|回答|表示|道)?"
)

_SENT_PUNCT = set("。！？!?；;\n")
_CLAUSE_PUNCT = _SENT_PUNCT | set("，,：:")


def _spans_of(regex: re.Pattern[str], text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in regex.finditer(text)]


def _overlaps(a0: int, a1: int, spans: list[tuple[int, int]]) -> bool:
    return any(a0 < b and a < a1 for a, b in spans)


class Analyzer:
    def __init__(self, text: str) -> None:
        self.text = text
        self.n = len(text)
        try:
            raw = text.encode("utf-16-le")
        except UnicodeEncodeError as exc:
            raise AttributionError("text contains a non-encodable UTF-16 surrogate") from exc
        if len(raw) % 2:
            raise AttributionError("internal UTF-16 length error")
        self.u16_total = len(raw) // 2
        self.py_to_u16 = [0]
        self.u16_to_py: dict[int, int] = {0: 0}
        unit = 0
        for i, ch in enumerate(text):
            unit += 2 if ord(ch) > 0xFFFF else 1
            self.py_to_u16.append(unit)
            self.u16_to_py[unit] = i + 1
        if unit != self.u16_total:
            raise AttributionError("inconsistent UTF-16 coordinate map")
        self._find_quotes()
        self.neg_cues = self._scan_negation()
        self.amb_neg_cues = self._scan_simple(AMB_NEG_RE, "negation_ambiguous", re.compile(r"未来|非常"))
        self.hyp_cues = self._scan_hypothesis()
        self.report_cues = self._scan_reporting()
        self._mark_speech_quotes()

    def to_py(self, u16: Any, label: str) -> int:
        if type(u16) is not int:
            raise AttributionError(f"{label} must be an integer")
        if u16 < 0 or u16 > self.u16_total:
            raise AttributionError(f"{label}={u16} outside UTF-16 bounds 0..{self.u16_total}")
        if u16 not in self.u16_to_py:
            raise AttributionError(f"{label}={u16} splits a UTF-16 surrogate pair")
        return self.u16_to_py[u16]

    def evidence(self, kind: str, a: int, b: int) -> dict[str, Any]:
        return {"kind": kind, "span": [self.py_to_u16[a], self.py_to_u16[b]], "text": self.text[a:b]}

    def _find_quotes(self) -> None:
        stack: list[tuple[str, int]] = []
        found: list[tuple[str, str, int, int]] = []
        for i, ch in enumerate(self.text):
            if ch in OPEN_TO_CLOSE:
                stack.append((ch, i))
            elif ch in CLOSE_TO_OPEN and stack:
                opener = CLOSE_TO_OPEN[ch]
                matches = [k for k, (op, _) in enumerate(stack) if op == opener]
                if not matches:
                    continue
                k = matches[-1]
                op, start = stack[k]
                del stack[k:]
                found.append((op, ch, start, i))
        for op, start in stack:
            found.append((op, OPEN_TO_CLOSE[op], start, -1))
        found.sort(key=lambda x: (x[2], -x[3]))
        self.quotes: list[Quote] = []
        for qid, (op, cl, start, close) in enumerate(found):
            if close < 0:
                self.quotes.append(Quote(qid, op, cl, start, None, start + 1, len(self.text)))
            else:
                self.quotes.append(Quote(qid, op, cl, start, close, start + 1, close))
        self.quotes_by_id = {q.qid: q for q in self.quotes}

    def context_at(self, pos: int) -> int | None:
        if pos < 0 or pos >= self.n:
            return None
        hits = [q for q in self.quotes if q.content_start <= pos < q.content_end]
        if not hits:
            return None
        return min(hits, key=lambda q: q.content_end - q.content_start).qid

    def _scan_simple(self, regex: re.Pattern[str], kind: str, protect: re.Pattern[str]) -> list[Cue]:
        protected = _spans_of(protect, self.text)
        return [Cue(kind, m.group(0), m.start(), m.end(), m.group(0))
                for m in regex.finditer(self.text) if not _overlaps(m.start(), m.end(), protected)]

    def _scan_negation(self) -> list[Cue]:
        return self._scan_simple(NEG_RE, "negation", NEG_PROTECT_RE)

    def _hyp_active(self, m: re.Match[str]) -> bool:
        word = m.group(0)
        prev = self.text[max(0, m.start() - 2):m.start()]
        tail = self.text[m.end():min(self.n, m.end() + 4)]
        if word in CONDITIONAL:
            if word == "万一" and tail.startswith("分"):
                return False
            return True
        if word == "计划":
            if prev.endswith(("的", "个", "项", "份", "种", "此", "该", "那")):
                return False
            if tail.startswith(("很", "已经", "是", "被", "取消", "失败", "成功", "完成", "进展", "书", "表")):
                return False
        elif word == "准备":
            if tail.startswith(("好", "了", "完毕", "就绪", "充分", "工作", "考试", "会议", "晚餐")):
                return False
            if prev.endswith(("的", "个", "项", "份")):
                return False
        elif word == "希望":
            if tail.startswith(("是", "很", "破灭", "渺茫", "工程", "学院")) or prev.endswith(("的", "个", "份")):
                return False
        elif word == "应该" and tail.startswith("的"):
            return False
        elif word == "可能" and tail.startswith("性"):
            return False
        return True

    def _scan_hypothesis(self) -> list[Cue]:
        out = []
        for m in HYP_RE.finditer(self.text):
            if not self._hyp_active(m):
                continue
            subtype = "conditional" if m.group(0) in CONDITIONAL else "control"
            out.append(Cue("hypothetical", subtype, m.start(), m.end(), m.group(0)))
        return out

    def _report_active(self, m: re.Match[str]) -> bool:
        word = m.group(0)
        tail = self.text[m.end():min(self.n, m.end() + 4)]
        if word == "回答" and tail.startswith(("很", "得", "是", "错误", "正确", "内容")):
            return False
        if word == "说" and tail.startswith("话"):
            return False
        return True

    def _scan_reporting(self) -> list[Cue]:
        protected = _spans_of(REPORT_PROTECT_RE, self.text)
        out = []
        for m in REPORT_RE.finditer(self.text):
            if _overlaps(m.start(), m.end(), protected) or not self._report_active(m):
                continue
            subtype = "hearsay" if m.group(0) in HEARSAY else "report"
            out.append(Cue("reporting", subtype, m.start(), m.end(), m.group(0)))
        return out

    def _mark_speech_quotes(self) -> None:
        self.speech_quotes: set[int] = set()
        sep = set(" \t\r\n：:，,、—-…")
        for q in self.quotes:
            for cue in self.report_cues:
                if cue.end <= q.open and q.open - cue.end <= 12:
                    middle = self.text[cue.end:q.open]
                    if all(ch in sep for ch in middle) and self.context_at(cue.start) != q.qid:
                        self.speech_quotes.add(q.qid)
                        break
                if q.closed and q.close is not None and cue.start >= q.close + 1 and cue.start - q.close <= 12:
                    middle = self.text[q.close + 1:cue.start]
                    if len(re.sub(r"[\s，,：:。;；—-]", "", middle)) <= 4 and self.context_at(cue.start) != q.qid:
                        self.speech_quotes.add(q.qid)
                        break

    def _is_boundary(self, i: int, chars: set[str]) -> bool:
        ch = self.text[i]
        if ch in chars:
            return True
        if ch == "." and (i + 1 == self.n or self.text[i + 1].isspace() or self.text[i + 1] in "”」』’"):
            return True
        return False

    def bounds(self, pos: int, ctx: int | None, chars: set[str]) -> tuple[int, int]:
        if ctx is None:
            lo, hi = 0, self.n
        else:
            lo, hi = self.quotes_by_id[ctx].bounds(self.n)
        left = pos
        while left > lo:
            i = left - 1
            if self.context_at(i) != ctx or (left < self.n and self.context_at(left) != ctx):
                left -= 1
                continue
            if self._is_boundary(i, chars):
                break
            left -= 1
        right = pos
        while right < hi:
            if self.context_at(right) != ctx:
                right += 1
                continue
            if self._is_boundary(right, chars):
                break
            right += 1
        return left, right

    def _same_ctx_cues(self, cues: list[Cue], ctx: int | None, lo: int, hi: int) -> list[Cue]:
        return [c for c in cues if lo <= c.start < hi and self.context_at(c.start) == ctx]

    def _report_completion(self, cue: Cue) -> bool:
        after = self.text[cue.end:]
        m = COMPLETION_RE.match(after)
        if not m:
            return False
        rest = after[m.end():]
        return rest == "" or rest[0] in "，,。.!！?？；;就便然接随于又, "

    def _find_controller(self, ps: int, pe: int, ctx: int | None) -> tuple[Cue | None, bool, int | None]:
        slo, shi = self.bounds(ps, ctx, _SENT_PUNCT)
        candidates = [c for c in self.report_cues
                      if c.end <= ps and slo <= c.start < shi and self.context_at(c.start) == ctx]
        for cue in reversed(candidates):
            if self._report_completion(cue):
                return None, False, None
            segment = self.text[cue.end:ps]
            if cue.subtype != "hearsay":
                contrast = list(CONTRAST_RE.finditer(segment))
                if contrast:
                    pos = cue.end + contrast[0].start()
                    return cue, False, pos
                seq = list(SEQUENTIAL_RE.finditer(segment))
                if seq:
                    pos = cue.end + seq[0].start()
                    return cue, False, pos
                commas = [i for i, ch in enumerate(segment) if ch in "，,"]
                if commas:
                    first = segment[:commas[0]].strip()
                    lead = not first or bool(LEAD_ONLY_RE.fullmatch(first.replace(" ", "")))
                    if len(commas) >= 2 or not lead:
                        return cue, False, cue.end + commas[0]
            return cue, True, None
        return None, False, None

    def _negation(self, ps: int, pe: int, ctx: int | None, reset_after: int | None) -> tuple[str, list[dict[str, Any]], bool]:
        clo, _ = self.bounds(ps, ctx, _CLAUSE_PUNCT)
        start = max(clo, reset_after if reset_after is not None else clo)
        relevant = []
        for c in self.neg_cues:
            if self.context_at(c.start) != ctx:
                continue
            before = c.end <= ps
            inside_pred = c.start < pe and c.end > ps
            if (before or inside_pred) and c.start >= start:
                relevant.append(c)
        between = self.text[start:ps]
        additives = list(ADDITIVE_RE.finditer(between))
        if additives:
            cut_add = start + additives[-1].start()
            after_add = [c for c in relevant if c.start >= cut_add]
            if after_add:
                relevant = after_add
        resets = list(CONTRAST_RE.finditer(between))
        if resets:
            cut = start + resets[-1].end()
            relevant = [c for c in relevant if c.start >= cut]
        seqs = list(SEQUENTIAL_RE.finditer(between))
        if seqs and relevant:
            first_seq = start + seqs[0].start()
            if any(c.end <= first_seq for c in relevant):
                ev = [self.evidence("negation", c.start, c.end) for c in relevant]
                ev.append(self.evidence("negation_uncertain", first_seq, start + seqs[0].end()))
                return "unknown", ev, True
        if len(relevant) > 1:
            return "unknown", [self.evidence("negation", c.start, c.end) for c in relevant], False
        if len(relevant) == 1:
            return "negated", [self.evidence("negation", relevant[0].start, relevant[0].end)], False
        amb = [c for c in self.amb_neg_cues
               if start <= c.start < ps and self.context_at(c.start) == ctx]
        if resets:
            cut = start + resets[-1].end()
            amb = [c for c in amb if c.start >= cut]
        if amb:
            return "unknown", [self.evidence("negation_uncertain", c.start, c.end) for c in amb], False
        return "affirmed", [], False

    def _hypothesis(self, ps: int, pe: int, ctx: int | None) -> tuple[bool, bool, list[dict[str, Any]]]:
        slo, shi = self.bounds(ps, ctx, _SENT_PUNCT)
        clo, _ = self.bounds(ps, ctx, _CLAUSE_PUNCT)
        cues = [c for c in self.hyp_cues if c.end <= ps and slo <= c.start < shi and self.context_at(c.start) == ctx
                and not (c.start < pe and c.end > ps)]
        definite: list[Cue] = []
        uncertain: list[tuple[Cue, int, int]] = []
        for c in cues:
            if c.subtype == "conditional":
                definite.append(c)
                continue
            between = self.text[c.end:ps]
            contrast = CONTRAST_RE.search(between)
            if contrast:
                continue
            if c.start >= clo:
                definite.append(c)
            else:
                commas = [i for i in range(c.end, ps) if self.text[i] in "，," and self.context_at(i) == ctx]
                if commas:
                    uncertain.append((c, commas[0], commas[0] + 1))
        ev = [self.evidence("hypothetical", c.start, c.end) for c in definite]
        if uncertain:
            ev.extend(self.evidence("hypothetical_uncertain", a, b) for _, a, b in uncertain)
            return False, True, ev
        return bool(definite), False, ev

    def _analyze_span(self, ps: int, pe: int, ctx: int | None, depth: int = 0) -> dict[str, Any]:
        if depth > 8:
            return {"polarity": "unknown", "modality": "unknown", "source": "unknown",
                    "factual_commitment": "unknown", "evidence": [self.evidence("uncertainty", ps, max(ps + 1, pe))]}
        controller, control_certain, control_boundary = self._find_controller(ps, pe, ctx)
        reset = controller.end if controller is not None and controller.end <= ps else None
        polarity, neg_ev, neg_uncertain = self._negation(ps, pe, ctx, reset)
        hyp, hyp_uncertain, hyp_ev = self._hypothesis(ps, pe, ctx)
        evidence = neg_ev + hyp_ev
        quoted = False
        if ctx is not None:
            q = self.quotes_by_id[ctx]
            if not q.closed:
                evidence.append(self.evidence("uncertainty", q.open, q.open + 1))
                return {"polarity": "unknown", "modality": "unknown", "source": "unknown",
                        "factual_commitment": "unknown", "evidence": evidence}
            quoted = q.qid in self.speech_quotes
            if quoted:
                evidence.append(self.evidence("quotation", q.open, q.open + 1))
        reported = False
        source = "speaker"
        mode_unknown = False
        if controller is not None:
            evidence.append(self.evidence("reporting", controller.start, controller.end))
            if not control_certain:
                mode_unknown = True
                if control_boundary is not None:
                    evidence.append(self.evidence("uncertainty", control_boundary, min(self.n, control_boundary + 1)))
            else:
                ctrl = self._analyze_span(controller.start, controller.end, ctx, depth + 1)
                if ctrl["polarity"] == "negated" or ctrl["modality"] == "unknown" or ctrl["source"] == "unknown":
                    mode_unknown = True
                    evidence.append(self.evidence("uncertainty", controller.start, controller.end))
                else:
                    reported = True
                    source = "reported_other"
                    if ctrl["modality"].startswith("hypothetical"):
                        hyp = True
        elif quoted:
            reported = True
            source = "quoted_other"
        if hyp_uncertain:
            mode_unknown = True
        if neg_uncertain:
            pass
        if mode_unknown:
            modality = "unknown"
            source = "unknown"
        elif hyp and reported:
            modality = "hypothetical_reported"
        elif reported:
            modality = "reported"
        elif hyp:
            modality = "hypothetical"
        else:
            modality = "factual"
        if modality == "unknown" or source == "unknown" or polarity == "unknown":
            commitment = "unknown"
        elif modality == "factual" and source == "speaker" and polarity in {"affirmed", "negated"}:
            commitment = "asserted"
        else:
            commitment = "not_asserted"
        return {"polarity": polarity, "modality": modality, "source": source,
                "factual_commitment": commitment, "evidence": evidence}

    def analyze(self, predicates: list[list[int]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen: set[tuple[int, int, int]] = set()
        for pred in predicates:
            if not isinstance(pred, list) or len(pred) != 3:
                raise AttributionError("predicate must be [turn, start, end]")
            turn, a, b = pred
            if type(turn) is not int or turn < 0:
                raise AttributionError("predicate turn must be a non-negative integer")
            key = (turn, a, b)
            if key in seen:
                continue
            seen.add(key)
            ps = self.to_py(a, "predicate start")
            pe = self.to_py(b, "predicate end")
            if ps >= pe:
                raise AttributionError(f"predicate span must satisfy start < end, got {a}..{b}")
            cs = self.context_at(ps)
            ce = self.context_at(pe - 1)
            if cs != ce or any(self.context_at(i) != cs for i in range(ps, pe)):
                result = {"polarity": "unknown", "modality": "unknown", "source": "unknown",
                          "factual_commitment": "unknown", "evidence": [self.evidence("uncertainty", ps, pe)]}
            else:
                result = self._analyze_span(ps, pe, cs)
            out.append({"predicate": [turn, a, b], **result})
        return out


def analyze_text(text: str, predicates: list[list[int]]) -> list[dict[str, Any]]:
    """Analyze one turn; predicates carry [turn, utf16_start, utf16_end]."""
    if not isinstance(text, str):
        raise AttributionError("turn text must be a string")
    return Analyzer(text).analyze(predicates)


def _read_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise AttributionError(f"cannot read {label} as UTF-8: {exc}") from exc
    rows: list[dict[str, Any]] = []
    for no, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            raise AttributionError(f"{label} line {no} is blank")
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AttributionError(f"{label} line {no} is invalid JSON: {exc.msg}") from exc
        if not isinstance(obj, dict):
            raise AttributionError(f"{label} line {no} must be a JSON object")
        rows.append(obj)
    return rows


def annotate_row(input_row: dict[str, Any], prediction_row: dict[str, Any], line: int) -> dict[str, Any]:
    turns = input_row.get("turns")
    if not isinstance(turns, list):
        raise AttributionError(f"line {line}: input.turns must be a list")
    for ti, turn in enumerate(turns):
        if not isinstance(turn, dict) or not isinstance(turn.get("speaker"), str) or not isinstance(turn.get("text"), str):
            raise AttributionError(f"line {line} turn {ti}: speaker and text must be strings")
    triples = prediction_row.get("triples")
    if not isinstance(triples, list):
        raise AttributionError(f"line {line}: predictions.triples must be a list")
    analyzers: dict[int, Analyzer] = {}
    by_turn: dict[int, list[list[int]]] = {}
    order: list[tuple[int, int, int, int]] = []
    for idx, tri in enumerate(triples):
        if not isinstance(tri, dict) or "predicate" not in tri:
            raise AttributionError(f"line {line} triple {idx}: missing predicate")
        pred = tri["predicate"]
        if not isinstance(pred, list) or len(pred) != 3:
            raise AttributionError(f"line {line} triple {idx}: predicate must be [turn,start,end]")
        t, a, b = pred
        if type(t) is not int or t < 0 or t >= len(turns):
            raise AttributionError(f"line {line} triple {idx}: predicate turn {t!r} outside 0..{len(turns)-1}")
        if t not in analyzers:
            analyzers[t] = Analyzer(turns[t]["text"])
        ps = analyzers[t].to_py(a, f"line {line} triple {idx} predicate start")
        pe = analyzers[t].to_py(b, f"line {line} triple {idx} predicate end")
        if ps >= pe:
            raise AttributionError(f"line {line} triple {idx}: predicate start must precede end")
        order.append((idx, t, a, b))
        by_turn.setdefault(t, []).append([idx, t, a, b])
    annotations: list[dict[str, Any]] = []
    seen: set[tuple[int, int, int]] = set()
    for idx, t, a, b in order:
        if (t, a, b) in seen:
            continue
        seen.add((t, a, b))
        one = analyzers[t].analyze([[t, a, b]])[0]
        annotations.append(one)
    return {"schema": SCHEMA, "line": line, "annotations": annotations}


def _norm_path(path: str | os.PathLike[str]) -> str:
    return os.path.normcase(os.path.realpath(os.path.abspath(os.fspath(path))))


def run(input_path: Path, predictions_path: Path, output_path: Path) -> tuple[int, int]:
    norm_out = _norm_path(output_path)
    for label, p in (("input", input_path), ("predictions", predictions_path)):
        if norm_out == _norm_path(p):
            raise AttributionError(f"output path aliases --{label}; refusing same-path overwrite")
    if os.path.lexists(output_path):
        raise AttributionError("output must be a brand-new path; target already exists")
    parent = output_path.parent if str(output_path.parent) else Path(".")
    if not parent.is_dir():
        raise AttributionError("output parent directory does not exist")
    inputs = _read_jsonl(input_path, "input")
    preds = _read_jsonl(predictions_path, "predictions")
    if len(inputs) != len(preds):
        raise AttributionError(f"row count mismatch: input={len(inputs)} predictions={len(preds)}")
    results = [annotate_row(a, p, i) for i, (a, p) in enumerate(zip(inputs, preds))]
    payload = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in results)
    created = False
    try:
        with output_path.open("x", encoding="utf-8", newline="\n") as fh:
            created = True
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
    except FileExistsError as exc:
        raise AttributionError("output appeared concurrently; refused overwrite") from exc
    except OSError as exc:
        if created:
            try:
                output_path.unlink()
            except OSError:
                pass
        raise AttributionError(f"cannot write output: {exc}") from exc
    return len(results), sum(len(x["annotations"]) for x in results)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S87 predicate-level source/factuality sidecar")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        rows, anns = run(args.input, args.predictions, args.output)
    except AttributionError as exc:
        print(f"attribution87: {exc}", file=sys.stderr)
        return 2
    print(f"attribution87: rows={rows} annotations={anns}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
