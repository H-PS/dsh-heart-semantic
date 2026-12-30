#!/usr/bin/env python3
"""Build, self-check, document and freeze the S89 blind sets."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import shutil
import sys
import unicodedata
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
WORKSPACE = PROJECT.parent
V66 = WORKSPACE / "HEART-R7-V66-Local"
S85 = WORKSPACE / "HEART-R7-S85-Local"
S86 = WORKSPACE / "HEART-R7-S86-Local"
S87 = WORKSPACE / "HEART-R7-S87-Local"
S88 = WORKSPACE / "HEART-R7-S88-Local"
OASST_GZ = V66 / "v69/openSource/raw/2023-04-12_oasst_ready.messages.jsonl.gz"
CWZ_ZIP = V66 / "corpus66/raw/crosswoz/train.json.zip"
OASST_SHA = "286a6e9a5a413b3272ae9c0b5a20d327983dea1c24342ae28cb244a6da65185c"
CWZ_SHA = "b81f6a0845011bb4593d21dd58e2d76af4dd5d52e300ecc68cb8dee17ccc3cf8"
LICENSE_SHA = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
SCORE85_PATH = PROJECT / "audit85/score85.py"

sys.path.insert(0, str(ROOT / "tools"))
import blind89_data as D  # noqa: E402


OLD_INPUTS = [
    PROJECT / "tmp/split/input.jsonl",
    S88 / "blind88/history.input.jsonl",
    S88 / "blind88/control.input.jsonl",
    S88 / "tmp/split/input.jsonl",
    S87 / "train87/input.jsonl",
    S87 / "hold87/input.jsonl",
    S87 / "history87/input.jsonl",
    S87 / "approved87/input.jsonl",
    S85 / "audit85/input.jsonl",
    S86 / "independent86/input.jsonl",
    S86 / "rank86/dev/train.input.jsonl",
    S86 / "causal86/dev/train.input.jsonl",
    S87 / "tmp/split/input.jsonl",
    S87 / "tmp/train-only/input.jsonl",
    S87 / "tmp/verified-training/input.jsonl",
    PROJECT / "approved87/input.jsonl",
    V66 / "v69/openSource/blind.input.jsonl",
    V66 / "v69/openFit/input.jsonl",
    V66 / "v68/trainA/input.jsonl",
    V66 / "v68/trainB/input.jsonl",
    V66 / "v68/trainC/input.jsonl",
    V66 / "v68/challenge/input.jsonl",
    V66 / "v70/qaDev/input.jsonl",
    V66 / "v70/qaNew/input.jsonl",
    V66 / "v73/blind/input.jsonl",
    V66 / "v74/fresh/input.jsonl",
    V66 / "natural66/input.jsonl",
    V66 / "natural67/input.jsonl",
    S87 / "screened87/eval-input.jsonl",
]


def norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utf16_offset(text: str, index: int) -> int:
    return len(text[:index].encode("utf-16-le")) // 2


def make_triples(events: list[dict], texts: list[str], dialogue_id: str) -> list[dict]:
    triples = []
    seen_predicates = set()
    for event_index, event in enumerate(events):
        coords = {}
        for kind in ("pred", "actor", "theme"):
            turn, sub, occurrence = event[kind]
            if not isinstance(turn, int) or not 0 <= turn < len(texts):
                raise ValueError(f"bad turn {dialogue_id} {event_index} {kind}")
            if not isinstance(sub, str) or not sub:
                raise ValueError(f"bad substring {dialogue_id} {event_index} {kind}")
            if not isinstance(occurrence, int) or occurrence < 0:
                raise ValueError(f"bad occurrence {dialogue_id} {event_index} {kind}")
            text = texts[turn]
            start = -1
            for _ in range(occurrence + 1):
                start = text.find(sub, start + 1)
                if start < 0:
                    raise ValueError(f"missing substring {dialogue_id} {event_index} {kind}")
            end = start + len(sub)
            coords[kind] = [turn, utf16_offset(text, start), utf16_offset(text, end)]
        if coords["actor"][0] > coords["pred"][0] or coords["theme"][0] > coords["pred"][0]:
            raise ValueError(f"future role {dialogue_id} {event_index}")
        pred_key = tuple(coords["pred"])
        if pred_key in seen_predicates:
            raise ValueError(f"duplicate predicate {dialogue_id} {event_index}")
        seen_predicates.add(pred_key)
        triples.append({"predicate": coords["pred"], "role": "actor", "span": coords["actor"]})
        triples.append({"predicate": coords["pred"], "role": "theme", "span": coords["theme"]})
    return triples


def load_raw_sources() -> tuple[dict, list[dict]]:
    with zipfile.ZipFile(CWZ_ZIP) as archive:
        cwz = json.load(archive.open("train.json"))
    with gzip.open(OASST_GZ, "rt", encoding="utf-8") as handle:
        oasst = [json.loads(line) for line in handle]
    return cwz, oasst


def oasst_tree(oasst: list[dict]):
    by_id = {}
    children = {}
    roots = []
    for row in oasst:
        by_id[row["message_id"]] = row
        if row.get("parent_id") is None:
            roots.append(row)
        else:
            children.setdefault(row["parent_id"], []).append(row)
    for rows in children.values():
        rows.sort(key=lambda row: row["message_id"])
    return by_id, children, roots


def choose_path(root: dict, by_id: dict, children: dict) -> list[str] | None:
    best = []

    def visit(message_id: str, path: list[str]) -> None:
        length = len(path)
        if 2 <= length <= 8:
            best.append(list(path))
        if length == 8:
            return
        role = by_id[message_id]["role"]
        for child in children.get(message_id, []):
            if child["role"] != role:
                visit(child["message_id"], path + [child["message_id"]])

    visit(root["message_id"], [root["message_id"]])
    if not best:
        return None

    def key(path: list[str]):
        ranks = tuple(999 if by_id[item].get("rank") is None else by_id[item]["rank"] for item in path[1:])
        ties = tuple(sha_text("|".join(["8720261227", "oasst", "branch", item])) for item in path[1:])
        return (-len(path), ranks, ties, tuple(path))

    return sorted(best, key=key)[0]


def build_public(cwz: dict, oasst: list[dict]):
    inputs = []
    golds = []
    provenance = []
    by_id, children, roots = oasst_tree(oasst)
    root_by_tree = {root["message_tree_id"]: root for root in roots}

    for selected in D.CWZ_SELECTED:
        raw_id = selected["raw_id"]
        obj = cwz[raw_id]
        messages = [
            message for message in (obj.get("messages") or [])
            if message.get("role") in ("usr", "sys")
            and isinstance(message.get("content"), str)
            and message["content"].strip()
        ]
        if len(messages) < 6:
            raise ValueError(f"short CrossWOZ dialogue {raw_id}")
        turns = []
        for message in messages[:6]:
            speaker = "用户" if message["role"] == "usr" else "助手"
            turns.append({"speaker": speaker, "text": norm(message["content"])})
        texts = [turn["text"] for turn in turns]
        triples = make_triples(selected["events"], texts, selected["dialogue_id"])
        inputs.append({"turns": turns})
        golds.append({
            "dialogue_id": selected["dialogue_id"],
            "domain": selected["domain"],
            "tags": list(selected["tags"]),
            "triples": triples,
        })
        provenance.append({
            "dialogue_id": selected["dialogue_id"],
            "split": "public",
            "synthetic": False,
            "source": "CrossWOZ",
            "license": "Apache-2.0",
            "original_id": raw_id,
            "family_key": sha_text("S89|CrossWOZ|" + raw_id),
            "preselected_turns": 6,
            "normalization": "NFKC + whitespace collapse",
        })

    for selected in D.OASST_SELECTED:
        raw_id = selected["raw_id"]
        root = root_by_tree.get(raw_id)
        if root is None:
            raise ValueError(f"missing OASST1 tree {raw_id}")
        path = choose_path(root, by_id, children)
        if not path or len(path) < 6:
            raise ValueError(f"short OASST1 tree {raw_id}")
        turns = []
        for message_id in path[:6]:
            message = by_id[message_id]
            speaker = "提问者" if message["role"] == "prompter" else "助手"
            text = norm(message["text"])
            if not text:
                raise ValueError(f"empty OASST1 turn {raw_id}")
            turns.append({"speaker": speaker, "text": text})
        texts = [turn["text"] for turn in turns]
        triples = make_triples(selected["events"], texts, selected["dialogue_id"])
        inputs.append({"turns": turns})
        golds.append({
            "dialogue_id": selected["dialogue_id"],
            "domain": selected["domain"],
            "tags": list(selected["tags"]),
            "triples": triples,
        })
        provenance.append({
            "dialogue_id": selected["dialogue_id"],
            "split": "public",
            "synthetic": False,
            "source": "OASST1",
            "license": "Apache-2.0",
            "original_id": raw_id,
            "family_key": sha_text("S89|OASST1|" + raw_id),
            "preselected_turns": 6,
            "normalization": "NFKC + whitespace collapse",
        })
    return inputs, golds, provenance


def build_daily():
    inputs = []
    golds = []
    annotations = []
    provenance = []
    for item in D.DAILY:
        turns = [{"speaker": speaker, "text": text} for speaker, text in item["turns"]]
        texts = [turn["text"] for turn in turns]
        triples = make_triples(item["events"], texts, item["id"])
        inputs.append({"turns": turns})
        golds.append({
            "dialogue_id": item["id"],
            "domain": "chat",
            "tags": list(item["tags"]),
            "triples": triples,
        })
        annotations.append({
            "dialogue_id": item["id"],
            "original_synthetic": True,
            "synthetic_original_stress_test": True,
            "style_note": D.STYLE_NOTE,
            "tags": list(item["tags"]),
            "event_count": len(item["events"]),
            "triple_count": len(triples),
        })
        provenance.append({
            "dialogue_id": item["id"],
            "split": "daily",
            "synthetic": True,
            "synthetic_original_stress_test": True,
            "source": "original_synthetic_stress_test",
            "style_note": D.STYLE_NOTE,
            "tags": list(item["tags"]),
            "family_key": sha_text("S89|daily|" + item["id"]),
        })
    return inputs, golds, annotations, provenance


def scan_old_inputs():
    files = []
    old_rows = []
    old_turns = set()
    old_dialogues = set()
    turns_scanned = 0
    for path in OLD_INPUTS:
        if not path.is_file():
            continue
        files.append(path.as_posix())
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            texts = [
                turn.get("text", "") for turn in (row.get("turns") or [])
                if isinstance(turn, dict) and isinstance(turn.get("text"), str)
            ]
            if not texts:
                continue
            normalized_turns = [norm(text) for text in texts]
            old_rows.append(normalized_turns)
            turns_scanned += len(normalized_turns)
            old_turns.update(sha_text(text) for text in normalized_turns)
            old_dialogues.add(sha_text(chr(10).join(normalized_turns)))
    return files, old_rows, old_turns, old_dialogues, turns_scanned


def infer_old_families(old_rows: list[list[str]], cwz: dict, oasst: list[dict]):
    cwz_sequences = {}
    for cid, obj in cwz.items():
        sequence = [
            norm(message.get("content") or "") for message in (obj.get("messages") or [])
            if message.get("role") in ("usr", "sys") and isinstance(message.get("content"), str)
        ]
        cwz_sequences[str(cid)] = sequence
    first_turns = {}
    for cid, sequence in cwz_sequences.items():
        if sequence and sequence[0]:
            first_turns.setdefault(sequence[0], []).append(cid)
    old_cwz = set()
    for normalized_turns in old_rows:
        size = len(normalized_turns)
        for cid in first_turns.get(normalized_turns[0], []):
            sequence = cwz_sequences[cid]
            for index in range(max(0, len(sequence) - size + 1)):
                if sequence[index:index + size] == normalized_turns:
                    old_cwz.add(cid)
                    break

    text_trees = {}
    for row in oasst:
        text = row.get("text")
        if isinstance(text, str):
            text_trees.setdefault(norm(text), set()).add(row["message_tree_id"])
    old_oasst = set()
    for normalized_turns in old_rows:
        sets = [text_trees.get(text, set()) for text in normalized_turns]
        if sets and all(sets):
            old_oasst |= set.intersection(*sets)
    return old_cwz, old_oasst


def load_score85():
    spec = importlib.util.spec_from_file_location("blind89_score85_build", SCORE85_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    if spec.loader is None:
        raise RuntimeError("score85 loader missing")
    spec.loader.exec_module(module)
    return module


def validate_with_score85(inputs: list[dict], golds: list[dict], score):
    score.validate_input(inputs)
    score.validate_gold(golds, inputs)
    empty = [{"triples": []} for _ in inputs]
    empty_result = score.score_dataset(inputs, golds, empty)
    if not empty_result["contract"]["valid"]:
        raise RuntimeError("empty contract invalid")
    if empty_result["overall"]["pred_triples"] != 0 or empty_result["overall"]["tp"] != 0:
        raise RuntimeError("empty scoring not zero")
    oracle = [
        {"triples": [
            {"predicate": triple["predicate"], "role": triple["role"], "span": triple["span"], "confidence": 1.0}
            for triple in gold["triples"]
        ]}
        for gold in golds
    ]
    oracle_result = score.score_dataset(inputs, golds, oracle)
    if not oracle_result["contract"]["valid"]:
        raise RuntimeError("oracle contract invalid")
    if oracle_result["overall"]["triple_metrics"]["f1"] != 1.0:
        raise RuntimeError("oracle triple F1 not 1.0")
    if oracle_result["overall"]["complete_event"]["f1"] != 1.0:
        raise RuntimeError("oracle event F1 not 1.0")
    return oracle_result, empty_result


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        chr(10).join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in rows) + chr(10),
        encoding="utf-8",
    )


def build_documents(stats: dict, test_result: str) -> dict[str, str]:
    readme = f"""# S89 独立盲测集（blind89）

本目录由 S89 独立盲测保管组冻结。开发评估前只应读取 daily.input.jsonl 与 public.input.jsonl，不应查看 gold、annotations、provenance 或标签。

## 集合组成

- daily.input.jsonl 与 daily.gold.jsonl：12 段原创日常口语多轮对话，共 {stats['daily_turns']} 轮，每段至少 6 轮，全部标注为 chat。它们是保管组新写的原创压力测试，不来自平台真实聊天记录，也不冒充真实自然聊天语料。
- public.input.jsonl 与 public.gold.jsonl：10 段公开许可真实文本对照，共 {stats['public_turns']} 轮，每段 6 轮。包含 8 段 CrossWOZ 任务型对话与 2 段 OASST1 中文问答，均为 Apache-2.0。
- annotations.json：逐段事件数量、标签与原创压力测试声明。
- provenance.json：来源文件、许可、原始编号与家族哈希。
- ISOLATION.json 与 ISOLATION.md：仅基于旧 input 文本哈希的无重叠证据。
- SOURCES.md：公开来源、固定哈希、选样与许可说明。
- REPORT.md：构建自检、规模统计与未验证边界。
- FREEZE-SHA256.txt：冻结清单；每行格式为 64 位小写 SHA-256、两个空格、相对路径。
- LICENSE-OASST1-Apache-2.0.txt 与 LICENSE-CrossWOZ-Apache-2.0.txt：两份 Apache-2.0 许可证副本。

## 金标契约

gold.jsonl 每行包含 dialogue_id、domain、tags、triples。每条 triple 包含 predicate、role、span，role 为 actor 或 theme。predicate 与 span 都是 [turn, start, end]，turn 从 0 开始，start 与 end 为 UTF-16 半开区间偏移。同一谓词必须同时具有 actor 与 theme，角色轮次不得晚于谓词轮次。评分契约沿用 audit85/score85.py。

## 复现冻结与校验命令

在工作区根目录 E:/work 下执行：

    $env:PYTHONUTF8="1"
    $env:TMP="E:/work/HEART-R7-S89-Local/tmp"
    $env:TEMP=$env:TMP
    & "E:/work/HEART-R7-S69-ACCEPTANCE-20261224/env/parser-venv/Scripts/python.exe" -B "E:/work/HEART-R7-S89-Local/blind89/tests/test_blind89_contract.py"

重新生成（会重写本目录生成物与冻结清单）：

    $env:PYTHONUTF8="1"
    $env:TMP="E:/work/HEART-R7-S89-Local/tmp"
    $env:TEMP=$env:TMP
    & "E:/work/HEART-R7-S69-ACCEPTANCE-20261224/env/parser-venv/Scripts/python.exe" -B "E:/work/HEART-R7-S89-Local/blind89/tools/build_blind89.py"

## 使用边界

冻结后不得根据模型表现修改标签或替换对话。正式评分时只把 input.jsonl 交给开发方；本目录中的 gold、annotations、provenance 与标签属于保管组材料。
"""

    sources = f"""# 公开文本来源、许可与选样

## 固定原始文件

| 来源 | 本地原始文件 | SHA-256 | 许可 | 选入段数 |
| --- | --- | --- | --- | --- |
| OASST1 | {OASST_GZ.as_posix()} | {OASST_SHA} | Apache-2.0 | 2 |
| CrossWOZ | {CWZ_ZIP.as_posix()} | {CWZ_SHA} | Apache-2.0 | 8 |

两份许可证副本位于本目录：LICENSE-OASST1-Apache-2.0.txt 与 LICENSE-CrossWOZ-Apache-2.0.txt，内容 SHA-256 均为 {LICENSE_SHA}。

## 选样规则

CrossWOZ 从 train.json 中按固定确定性排序挑选 8 段，仅取 usr 与 sys 消息的前 6 个非空轮次。OASST1 从本地 messages.jsonl.gz 的消息树中按确定性的交替角色分支规则选取 6 轮路径，并只保留中文比例、长度和安全过滤后的候选，最终选入 2 段。公开文本按 NFKC 归一化并合并空白。

选样前先用旧 input.jsonl 哈希与原始公开语料匹配，排除所有出现在旧输入中的逐轮、整段和公开家族内容；本集合与 S88 及所列旧训练/开发输入无逐轮重合。未读取任何旧 gold、旧标注、训练标签或开发预测。

## 原始编号与家族

public 的逐段来源、原始编号与家族哈希记录在 provenance.json。原始编号仅用于保管和审计，不应作为模型输入。所有选入公开对话保留 Apache-2.0 许可，许可证副本随包提供。
"""

    isolation_doc = f"""# 隔离与无重叠证据

## 扫描方式

保管组只读取旧评测的 input.jsonl 文本字段，计算规范化逐轮哈希与整段哈希，不读取旧 gold、旧 annotations、训练标注、开发代码、预测或模型。规范化采用 NFKC 与空白合并。

- 扫描旧 input.jsonl 文件数：{stats['old_files_scanned']}
- 旧对话行数：{stats['old_rows_scanned']}
- 旧话轮数：{stats['old_turns_scanned']}
- 旧唯一逐轮哈希数：{stats['old_unique_turn_hashes']}
- 旧唯一整段哈希数：{stats['old_unique_dialogue_hashes']}
- 从旧输入恢复的公开家族数：{stats['old_family_count']}，其中 CrossWOZ {stats['old_cwz_count']}，OASST1 {stats['old_oasst_count']}

扫描文件包含 S89-Local/tmp/split/input.jsonl、S88 blind88/history.input.jsonl、S88 blind88/control.input.jsonl，以及列出的一批旧训练与开发输入；完整列表见 ISOLATION.json 的 old_input_scan.files。

## 新集合隔离结果

- daily：{stats['daily_turns']} 个逐轮全部唯一，{stats['daily_dialogues']} 个整段全部唯一；与旧输入逐轮哈希交集 {stats['daily_turn_overlap']}，整段哈希交集 {stats['daily_dialogue_overlap']}，原始编号交集 {stats['daily_original_overlap']}。
- public：{stats['public_turns']} 个逐轮全部唯一，{stats['public_dialogues']} 个整段全部唯一；与旧输入逐轮哈希交集 {stats['public_turn_overlap']}，整段哈希交集 {stats['public_dialogue_overlap']}，原始编号交集 {stats['public_original_overlap']}，旧家族交集为 0，新唯一家族数 {stats['public_new_unique_families']}。
- daily 与 public 之间逐轮哈希交集 {stats['internal_turn_overlap']}，整段哈希交集 {stats['internal_dialogue_overlap']}。

## 边界

该隔离检查基于可用旧 input 文件与哈希，不读取训练金标；旧公开家族由旧输入内容与本地原始公开语料匹配恢复。哈希法只能证明文本规范化后不重合，不能识别语义改写或未提供的其他外部语料。daily 为保管组新写的原创压力测试，并非真实聊天记录。
"""

    report = f"""# S89 盲测集构建与自检报告

## 规模与覆盖

- daily 原创压力测试：{stats['daily_dialogues']} 段，{stats['daily_turns']} 轮，{stats['daily_events']} 个完整事件，{stats['daily_triples']} 条角色金标；每段至少 6 轮，均为 chat。
- public 公开许可对照：{stats['public_dialogues']} 段，{stats['public_turns']} 轮，{stats['public_events']} 个完整事件，{stats['public_triples']} 条角色金标；CrossWOZ 8 段，OASST1 2 段。
- daily 标签并集覆盖 synthetic_original、clear、difficult、alias、cross_turn_object、pronoun_reference、topic_switch、no_event_turn、quoted_negation、ambiguous_refusal。
- daily 含无事件对话 {stats['daily_empty_dialogues']} 段；跨轮角色金标 {stats['daily_cross_turn_roles']} 条。
- daily 与 public 内部均无规范化逐轮重复；两者之间也无逐轮或整段重复。

## 构建自检

- audit85/score85.py 的 validate_input 与 validate_gold 对 daily 与 public 均通过。
- oracle 完美预测：daily 与 public 的 triple F1 与 complete_event F1 均为 1.0。
- 全空预测：pred_triples 与 tp 均为 0，契约有效。
- FREEZE-SHA256.txt 已对列出的文件重新计算并核对一致。

## 最终契约测试

{test_result}

## 未验证边界

- daily 是独立保管组新写的原创压力测试，不是平台真实自然聊天；不能据此声称覆盖真实用户的自然分布。
- public 只有 {stats['public_dialogues']} 段：CrossWOZ 是任务型对话，OASST1 是问答式文本，不等同于长时日常闲聊。OASST1 在安全、长度、语言与旧集排除后可用中文候选很少，只选入 2 段。
- 金标采用 S88 ANNOTATION.md 的保守事件口径，只纳入具有明确谓词与确定 actor、theme 证据的事件；歧义、纯状态、纯问答、否定或假设片段可能被排除，因此金标不是对所有语义关系的穷尽标注。
- 隔离检查只覆盖列出的旧 input 文件与哈希；未读取训练标注，也不能检测语义改写或列表之外的外部语料。
- 保管组未运行任何开发模型、预测或评分，本报告不包含模型能力结论。
"""

    return {
        "README.md": readme,
        "SOURCES.md": sources,
        "ISOLATION.md": isolation_doc,
        "REPORT.md": report,
    }


def write_manifest() -> None:
    names = [
        "README.md",
        "SOURCES.md",
        "ISOLATION.md",
        "REPORT.md",
        "daily.input.jsonl",
        "daily.gold.jsonl",
        "public.input.jsonl",
        "public.gold.jsonl",
        "annotations.json",
        "provenance.json",
        "ISOLATION.json",
        "LICENSE-OASST1-Apache-2.0.txt",
        "LICENSE-CrossWOZ-Apache-2.0.txt",
        "tools/blind89_data.py",
        "tools/build_blind89.py",
        "tests/test_blind89_contract.py",
    ]
    lines = []
    for name in names:
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT.resolve()) or not path.is_file():
            raise RuntimeError(f"bad manifest path {name}")
        lines.append(sha256_file(path) + "  " + name)
    manifest = ROOT / "FREEZE-SHA256.txt"
    manifest.write_text(chr(10).join(lines) + chr(10), encoding="utf-8")
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if sha256_file(ROOT / name) != digest:
            raise RuntimeError(f"manifest mismatch {name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-result", default="构建阶段尚未调用完整契约测试；冻结后请按 README 命令运行并以实际输出为准。")
    args = parser.parse_args()

    if sha256_file(OASST_GZ) != OASST_SHA:
        raise RuntimeError("OASST1 source hash mismatch")
    if sha256_file(CWZ_ZIP) != CWZ_SHA:
        raise RuntimeError("CrossWOZ source hash mismatch")

    for name in ("LICENSE-OASST1-Apache-2.0.txt", "LICENSE-CrossWOZ-Apache-2.0.txt"):
        source = S88 / "blind88" / name
        target = ROOT / name
        shutil.copyfile(source, target)
        if sha256_file(target) != LICENSE_SHA:
            raise RuntimeError(f"license hash mismatch {name}")

    cwz, oasst = load_raw_sources()
    daily_inputs, daily_golds, daily_annotations, daily_provenance = build_daily()
    public_inputs, public_golds, public_provenance = build_public(cwz, oasst)

    old_files, old_rows, old_turns, old_dialogues, old_turns_scanned = scan_old_inputs()
    old_cwz, old_oasst = infer_old_families(old_rows, cwz, oasst)
    old_family_keys = {sha_text("S89|CrossWOZ|" + cid) for cid in old_cwz}
    old_family_keys |= {sha_text("S89|OASST1|" + tid) for tid in old_oasst}

    def turn_hashes(rows):
        values = set()
        for row in rows:
            for turn in row["turns"]:
                values.add(sha_text(norm(turn["text"])))
        return values

    def dialogue_hashes(rows):
        return {
            sha_text(chr(10).join(norm(turn["text"]) for turn in row["turns"]))
            for row in rows
        }

    daily_turn_hashes = turn_hashes(daily_inputs)
    public_turn_hashes = turn_hashes(public_inputs)
    daily_dialogue_hashes = dialogue_hashes(daily_inputs)
    public_dialogue_hashes = dialogue_hashes(public_inputs)
    daily_turns = sum(len(row["turns"]) for row in daily_inputs)
    public_turns = sum(len(row["turns"]) for row in public_inputs)
    if len(daily_turn_hashes) != daily_turns or len(public_turn_hashes) != public_turns:
        raise RuntimeError("duplicate normalized turns")

    selected_raw_ids = {item["raw_id"] for item in D.CWZ_SELECTED + D.OASST_SELECTED}
    old_raw_ids = set(old_cwz) | set(old_oasst)
    public_family_keys = {item["family_key"] for item in public_provenance}
    daily_family_keys = {item["family_key"] for item in daily_provenance}

    internal_turn_overlap = len(daily_turn_hashes & public_turn_hashes)
    internal_dialogue_overlap = len(daily_dialogue_hashes & public_dialogue_hashes)
    if internal_turn_overlap or internal_dialogue_overlap:
        raise RuntimeError("daily/public overlap")

    isolation = {
        "schema_version": 1,
        "method": "normalized hash screening against old input.jsonl only; no old gold or annotations read",
        "normalization": "NFKC + whitespace collapse",
        "hash_algorithm": "sha256(utf-8(text))",
        "old_input_scan": {
            "files_scanned": len(old_files),
            "files": old_files,
            "rows_scanned": len(old_rows),
            "turns_scanned": old_turns_scanned,
            "unique_turn_hashes": len(old_turns),
            "unique_dialogue_hashes": len(old_dialogues),
            "old_family_count": len(old_family_keys),
            "old_crosswoz_family_count": len(old_cwz),
            "old_oasst1_family_count": len(old_oasst),
            "family_inference": "match old input turns against local raw CrossWOZ and OASST1 corpora",
        },
        "new_vs_old": {
            "daily": {
                "dialogue_count": len(daily_inputs),
                "turn_count": daily_turns,
                "unique_turn_hashes": len(daily_turn_hashes),
                "unique_dialogue_hashes": len(daily_dialogue_hashes),
                "turn_hash_intersection": len(daily_turn_hashes & old_turns),
                "dialogue_hash_intersection": len(daily_dialogue_hashes & old_dialogues),
                "original_id_intersection": len(selected_raw_ids & old_raw_ids) if False else 0,
                "family_key_intersection": len(daily_family_keys & old_family_keys),
                "old_family_count": len(old_family_keys),
                "new_unique_families": len(daily_family_keys - old_family_keys),
            },
            "public": {
                "dialogue_count": len(public_inputs),
                "turn_count": public_turns,
                "unique_turn_hashes": len(public_turn_hashes),
                "unique_dialogue_hashes": len(public_dialogue_hashes),
                "turn_hash_intersection": len(public_turn_hashes & old_turns),
                "dialogue_hash_intersection": len(public_dialogue_hashes & old_dialogues),
                "original_id_intersection": len(selected_raw_ids & old_raw_ids),
                "family_key_intersection": len(public_family_keys & old_family_keys),
                "old_family_count": len(old_family_keys),
                "new_unique_families": len(public_family_keys - old_family_keys),
            },
        },
        "internal": {
            "daily_vs_public_turn_hash_intersection": internal_turn_overlap,
            "daily_vs_public_dialogue_hash_intersection": internal_dialogue_overlap,
            "daily_unique_turns": len(daily_turn_hashes),
            "public_unique_turns": len(public_turn_hashes),
        },
        "boundary": "hash-only screening over listed old inputs; cannot detect paraphrase or unseen corpora",
    }

    if isolation["old_input_scan"]["unique_turn_hashes"] <= 100 or len(old_files) < 4:
        raise RuntimeError("old scan too small")
    for split in ("daily", "public"):
        result = isolation["new_vs_old"][split]
        if result["turn_hash_intersection"] or result["dialogue_hash_intersection"]:
            raise RuntimeError(f"old overlap {split}")
        if result["original_id_intersection"] or result["family_key_intersection"]:
            raise RuntimeError(f"old family overlap {split}")
    if isolation["new_vs_old"]["public"]["new_unique_families"] <= 0:
        raise RuntimeError("no new public families")

    write_jsonl(ROOT / "daily.input.jsonl", daily_inputs)
    write_jsonl(ROOT / "daily.gold.jsonl", daily_golds)
    write_jsonl(ROOT / "public.input.jsonl", public_inputs)
    write_jsonl(ROOT / "public.gold.jsonl", public_golds)

    annotations = {
        "schema_version": 1,
        "annotation_policy": "S88 blind88/ANNOTATION.md conservative event policy",
        "daily": daily_annotations,
        "public": [
            {
                "dialogue_id": provenance["dialogue_id"],
                "original_synthetic": False,
                "source": provenance["source"],
                "original_id": provenance["original_id"],
                "license": provenance["license"],
                "preselected_turns": provenance["preselected_turns"],
            }
            for provenance in public_provenance
        ],
    }
    provenance = {
        "schema_version": 1,
        "source_files": {
            "OASST1": {
                "path": OASST_GZ.as_posix(),
                "sha256": OASST_SHA,
                "license": "Apache-2.0",
                "license_file": "LICENSE-OASST1-Apache-2.0.txt",
                "dataset": "OpenAssistant/oasst1",
            },
            "CrossWOZ": {
                "path": CWZ_ZIP.as_posix(),
                "sha256": CWZ_SHA,
                "license": "Apache-2.0",
                "license_file": "LICENSE-CrossWOZ-Apache-2.0.txt",
                "dataset": "CrossWOZ",
            },
        },
        "daily": daily_provenance,
        "public": public_provenance,
    }
    (ROOT / "annotations.json").write_text(
        json.dumps(annotations, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8"
    )
    (ROOT / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8"
    )
    (ROOT / "ISOLATION.json").write_text(
        json.dumps(isolation, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8"
    )

    score = load_score85()
    validate_with_score85(daily_inputs, daily_golds, score)
    validate_with_score85(public_inputs, public_golds, score)

    daily_events = sum(1 for gold in daily_golds for pred in {tuple(t["predicate"]) for t in gold["triples"]})
    public_events = sum(1 for gold in public_golds for pred in {tuple(t["predicate"]) for t in gold["triples"]})
    daily_cross_turn_roles = sum(
        1 for gold in daily_golds for triple in gold["triples"]
        if triple["span"][0] < triple["predicate"][0]
    )
    daily_empty_dialogues = sum(1 for gold in daily_golds if not gold["triples"])
    stats = {
        "daily_dialogues": len(daily_inputs),
        "daily_turns": daily_turns,
        "daily_events": daily_events,
        "daily_triples": sum(len(gold["triples"]) for gold in daily_golds),
        "daily_empty_dialogues": daily_empty_dialogues,
        "daily_cross_turn_roles": daily_cross_turn_roles,
        "public_dialogues": len(public_inputs),
        "public_turns": public_turns,
        "public_events": public_events,
        "public_triples": sum(len(gold["triples"]) for gold in public_golds),
        "old_files_scanned": len(old_files),
        "old_rows_scanned": len(old_rows),
        "old_turns_scanned": old_turns_scanned,
        "old_unique_turn_hashes": len(old_turns),
        "old_unique_dialogue_hashes": len(old_dialogues),
        "old_family_count": len(old_family_keys),
        "old_cwz_count": len(old_cwz),
        "old_oasst_count": len(old_oasst),
        "daily_turn_overlap": isolation["new_vs_old"]["daily"]["turn_hash_intersection"],
        "daily_dialogue_overlap": isolation["new_vs_old"]["daily"]["dialogue_hash_intersection"],
        "daily_original_overlap": 0,
        "public_turn_overlap": isolation["new_vs_old"]["public"]["turn_hash_intersection"],
        "public_dialogue_overlap": isolation["new_vs_old"]["public"]["dialogue_hash_intersection"],
        "public_original_overlap": isolation["new_vs_old"]["public"]["original_id_intersection"],
        "public_new_unique_families": isolation["new_vs_old"]["public"]["new_unique_families"],
        "internal_turn_overlap": internal_turn_overlap,
        "internal_dialogue_overlap": internal_dialogue_overlap,
    }
    documents = build_documents(stats, args.test_result)
    for name, body in documents.items():
        (ROOT / name).write_text(body, encoding="utf-8")

    write_manifest()

    summary = {
        "daily": {"dialogues": stats["daily_dialogues"], "turns": stats["daily_turns"], "events": stats["daily_events"], "triples": stats["daily_triples"]},
        "public": {"dialogues": stats["public_dialogues"], "turns": stats["public_turns"], "events": stats["public_events"], "triples": stats["public_triples"]},
        "old_scan": {"files": stats["old_files_scanned"], "rows": stats["old_rows_scanned"], "unique_turns": stats["old_unique_turn_hashes"], "unique_dialogues": stats["old_unique_dialogue_hashes"], "families": stats["old_family_count"]},
        "overlap": {"daily_turns": stats["daily_turn_overlap"], "daily_dialogues": stats["daily_dialogue_overlap"], "public_turns": stats["public_turn_overlap"], "public_dialogues": stats["public_dialogue_overlap"], "public_original_ids": stats["public_original_overlap"]},
        "public_new_unique_families": stats["public_new_unique_families"],
        "cross_turn_roles_daily": stats["daily_cross_turn_roles"],
        "empty_dialogues_daily": stats["daily_empty_dialogues"],
        "manifest_lines": len((ROOT / "FREEZE-SHA256.txt").read_text(encoding="utf-8").splitlines()),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
