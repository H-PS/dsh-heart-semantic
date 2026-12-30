"""HEART R7 S85 offline semantic predictor (parser-venv entry point).

Interface:
  parser-venv python -B -X utf8 lab85/predict85.py \
      --input input.jsonl --output new-output.jsonl

Input rows:  {"turns":[{"speaker":"A","text":"..."},...]}
Output rows: {"triples":[{"predicate":[turn,start,end],
                          "role":"actor"|"theme",
                          "span":[turn,start,end],
                          "confidence":0.8}]}

All spans are zero-based UTF-16 half-open offsets in the original turn text.
Each turn is predicted causally from that turn and earlier history only.
The frozen S84 BERT-character head proposes current-turn frames; a deterministic
history resolver can bind pronouns/demonstratives to earlier mentions. No
network, production store, host, blind data or external model is accessed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = ROOT.parent
V66 = WORK / "HEART-R7-V66-Local"
S84_CACHE = (WORK / "HEART-R7-S84-Local" / "tmp" /
             "s84-semantic-run" / "encode" / "features.npz")
TMP_ROOT = ROOT / "tmp" / "semantic"

sys.path[:0] = [str(ROOT / "semantic"), str(V66 / "v75")]
from spans.pool75 import propose  # noqa: E402
from neural import tag75  # noqa: E402

# Policy selected on the permitted V70 talkDev development diagnostics.
THRESHOLD = 0.55
MAX_FRAMES = 2
CONTEXT_TURNS = 3

PUNCT = set("，。！？；：,.!?;:\n\r\t “”\"'‘’()（）【】[]《》<>")
STOP_LEFT = set("把被将给对向从到了着过是有让使叫")
PRONOUNS = {"他", "她", "它", "他们", "她们", "它们", "其", "对方",
            "前者", "后者", "这人", "那人", "这个人", "那个人", "这位", "那位"}
NON_ENTITY_DEMON = {"这样", "那样", "这么", "那么", "这时", "那时", "此时",
                    "这里", "那里", "这儿", "那儿", "这次", "那次", "这些",
                    "那些", "这种", "那种"}
CLASSIFIERS = set("本领张个件位条把辆间座份些种块根台部页只门盏杯双对")
NUMERALS = set("一二两三四五六七八九十几")


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def u16_offsets(text: str) -> list[int]:
    out = [0]
    for ch in text:
        out.append(out[-1] + (2 if ord(ch) > 0xFFFF else 1))
    return out


def slice_u16(text: str, start: int, end: int) -> str:
    raw = text.encode("utf-16-le")
    return raw[2 * start:2 * end].decode("utf-16-le")


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_frozen_model():
    path = ROOT / "semantic" / "weights.npz"
    pins = json.loads((ROOT / "semantic" / "freeze.json").read_bytes())
    if pins.get("weights.npz") != sha_file(path):
        raise ValueError("frozen S84 weights hash mismatch")
    return tag75.load(path)


class FeatureStore:
    """Read the allowed S84 dev cache; encode unseen texts in a child venv."""

    def __init__(self):
        self.features: dict[str, np.ndarray] = {}
        if S84_CACHE.is_file():
            with np.load(S84_CACHE, allow_pickle=False) as pack:
                for name in pack.files:
                    if name.startswith("f_"):
                        self.features[name[2:]] = np.array(
                            pack[name], dtype=np.float32, copy=True
                        )

    def ensure(self, texts: list[str]) -> None:
        missing = sorted({text_key(t): t for t in texts
                          if text_key(t) not in self.features}.items())
        if not missing:
            return
        TMP_ROOT.mkdir(parents=True, exist_ok=True)
        llm_py = Path(os.environ.get(
            "HEART_LLMLINGUA_PYTHON",
            str(WORK / "llmlingua-venv" / "Scripts" / "python.exe"),
        ))
        if not llm_py.is_file():
            raise RuntimeError(
                "new input requires the local llmlingua-venv encoder child; "
                f"missing {llm_py}"
            )
        with tempfile.TemporaryDirectory(prefix="encode-", dir=TMP_ROOT) as td:
            folder = Path(td)
            req = folder / "texts.json"
            out = folder / "features.npz"
            req.write_text(
                json.dumps([text for _key, text in missing], ensure_ascii=False),
                encoding="utf-8",
            )
            env = os.environ.copy()
            env.update({
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1",
            })
            proc = subprocess.run(
                [str(llm_py), "-B", "-X", "utf8", str(HERE / "encode_new.py"),
                 "--texts-json", str(req), "--out", str(out)],
                cwd=str(ROOT), env=env, capture_output=True, text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    "local offline encoder child failed with exit "
                    f"{proc.returncode}: {proc.stderr[-300:]}"
                )
            with np.load(out, allow_pickle=False) as pack:
                for name in pack.files:
                    if name.startswith("f_"):
                        self.features[name[2:]] = np.array(
                            pack[name], dtype=np.float32, copy=True
                        )
        absent = [text for key, text in missing if key not in self.features]
        if absent:
            raise RuntimeError("encoder child did not return all requested texts")

    def get(self, text: str) -> np.ndarray:
        key = text_key(text)
        if key not in self.features:
            self.ensure([text])
        feat = self.features[key]
        if feat.shape != (len(text), 256) or not np.isfinite(feat).all():
            raise ValueError("bad encoder feature geometry")
        return feat


def chunks(text: str):
    offsets = u16_offsets(text)
    if offsets[-1] <= 128:
        yield 0, text
        return
    a = 0
    while a < len(text):
        b = a
        while b < len(text) and offsets[b + 1] - offsets[a] <= 128:
            b += 1
        if b < len(text):
            cuts = [k for k in range(a + 1, b + 1)
                    if text[k - 1] in "，。！？；!?;\n"]
            b = max(cuts, default=b)
        if text[a:b].strip():
            yield offsets[a], text[a:b]
        a = b


def score_options(text: str, prob: np.ndarray) -> list[dict]:
    options = propose(text, prob, 24)
    off = u16_offsets(text)
    index = {u: i for i, u in enumerate(off)}
    frames = []
    for order, option in enumerate(options):
        per_role = []
        for role, (left, right) in enumerate(option):
            a, b = index.get(left), index.get(right)
            if a is None or b is None or not 0 <= a < b <= len(text):
                per_role = []
                break
            value = float((
                prob[a, 3 * role] + prob[b - 1, 3 * role + 1]
                + prob[a:b, 3 * role + 2].mean()
            ) / 3.0)
            per_role.append(value)
        if len(per_role) != 3:
            continue
        frames.append({
            "option": option,
            "order": order,
            "minconf": min(per_role),
            "avg": sum(per_role) / 3.0,
            "per_role": per_role,
        })
    return frames


def shift_span(span, turn: int, base: int) -> list[int]:
    return [turn, int(span[0]) + base, int(span[1]) + base]


def turn_frames(turn: int, text: str, store: FeatureStore,
                model) -> list[dict]:
    frames = []
    for chunk_index, (base, piece) in enumerate(chunks(text)):
        prob = tag75.predict(model, store.get(piece))
        for frame in score_options(piece, prob):
            option = frame["option"]
            frames.append({
                "predicate": shift_span(option[0], turn, base),
                "actor": {"span": shift_span(option[1], turn, base),
                          "conf": frame["per_role"][1]},
                "theme": {"span": shift_span(option[2], turn, base),
                          "conf": frame["per_role"][2]},
                "minconf": frame["minconf"],
                "avg": frame["avg"],
                "order": (chunk_index, frame["order"]),
            })
    frames.sort(key=lambda f: f["order"])
    return frames


def overlaps(a: list[int], b: list[int]) -> bool:
    return a[0] == b[0] and a[1] < b[2] and b[1] < a[2]


def select_frames(frames: list[dict], threshold: float = THRESHOLD,
                  max_frames: int = MAX_FRAMES) -> list[dict]:
    if not frames:
        return []
    if max_frames <= 1:
        return [frames[0]] if frames[0]["minconf"] >= threshold else []
    picked = []
    predicates = []
    for frame in frames:
        if frame["minconf"] < threshold:
            continue
        pred = frame["predicate"]
        if any(overlaps(pred, old) for old in predicates):
            continue
        if any(overlaps(pred, frame[r]["span"]) for r in ("actor", "theme")):
            continue
        picked.append(frame)
        predicates.append(pred)
        if len(picked) >= max_frames:
            break
    return picked


def reference_kind(mention: str):
    mention = mention.strip()
    if mention in PRONOUNS:
        return "pronoun", None
    if len(mention) >= 2 and mention[0] in "这那该此" and mention not in NON_ENTITY_DEMON:
        rest = mention[1:]
        while rest and rest[0] in NUMERALS:
            rest = rest[1:]
        if rest and rest[0] in CLASSIFIERS:
            rest = rest[1:]
        if rest:
            return "demonstrative", rest
    return None, None


def expand_left(text: str, start_u16: int, end_u16: int) -> tuple[int, int]:
    offsets = u16_offsets(text)
    try:
        cp = offsets.index(start_u16)
    except ValueError:
        return start_u16, end_u16
    left = cp
    while left > 0:
        ch = text[left - 1]
        if ch.isspace() or ch in PUNCT:
            break
        if ch in STOP_LEFT:
            if ch == "把" and left >= 1 and text[left - 1] in "车门伞":
                left -= 1
                continue
            break
        left -= 1
    return offsets[left], end_u16


def lexical_antecedent(turns, turn: int, head: str):
    """Find the nearest expanded NP containing head in earlier turns."""
    if not head:
        return None
    for j in range(turn - 1, max(-1, turn - 1 - CONTEXT_TURNS), -1):
        text = turns[j]["text"]
        offsets = u16_offsets(text)
        matches = []
        start = 0
        while True:
            idx = text.find(head, start)
            if idx < 0:
                break
            a0, b0 = offsets[idx], offsets[idx + len(head)]
            left, _ = expand_left(text, a0, b0)
            if b0 - left <= 64:
                matches.append([j, left, b0])
            start = idx + max(1, len(head))
        if matches:
            return matches[-1], 0.9
    return None


def resolve_span(role: str, span: list[int], turns, turn: int,
                 notes: list[dict]):
    text = turns[turn]["text"]
    mention = slice_u16(text, span[1], span[2])
    kind, head = reference_kind(mention)
    if not kind:
        return span, 1.0, "surface"
    if kind == "demonstrative":
        found = lexical_antecedent(turns, turn, head)
        if found is not None:
            return found[0], found[1], "lexical"
    for j in range(turn - 1, max(-1, turn - 1 - CONTEXT_TURNS), -1):
        cands = notes[j].get(role, []) if j < len(notes) else []
        if not cands:
            continue
        best = max(cands, key=lambda c: (c["score"], -c["span"][1]))
        score = min(0.98, 0.55 + 0.4 * float(best["score"]))
        return list(best["span"]), score, "history"
    return span, 1.0, "unresolved"


def add_candidate(bucket: dict, span: list[int], score: float,
                  source: str) -> None:
    key = tuple(span)
    old = bucket.get(key)
    if old is None or score > old["score"]:
        bucket[key] = {"span": list(span), "score": float(score),
                       "source": source}


def make_note(turn: int, text: str, frames: list[dict],
              triples: list[dict]) -> dict:
    actor_bucket: dict = {}
    theme_bucket: dict = {}
    for frame in frames:
        for role, bucket in (("actor", actor_bucket), ("theme", theme_bucket)):
            spot = frame[role]
            if spot["conf"] < 0.30:
                continue
            span = list(spot["span"])
            if role == "actor" and span[0] == turn:
                a, b = expand_left(text, span[1], span[2])
                span = [turn, a, b]
            if span[1] < span[2]:
                add_candidate(bucket, span, spot["conf"], "tagger")
    for triple in triples:
        if triple["predicate"][0] != turn:
            continue
        bucket = actor_bucket if triple["role"] == "actor" else theme_bucket
        add_candidate(bucket, triple["span"], max(0.8, triple["confidence"]),
                      "resolved")
    return {
        "text": text,
        "actor": sorted(actor_bucket.values(),
                        key=lambda x: (-x["score"], x["span"])),
        "theme": sorted(theme_bucket.values(),
                        key=lambda x: (-x["score"], x["span"])),
    }


def predict_dialogue(turns: list[dict], store: FeatureStore, model,
                     threshold: float = THRESHOLD,
                     max_frames: int = MAX_FRAMES,
                     use_binder: bool = True) -> dict:
    notes: list[dict] = []
    triples: list[dict] = []
    for i, turn in enumerate(turns):
        text = turn["text"]
        frames = turn_frames(i, text, store, model)
        chosen = select_frames(frames, threshold, max_frames)
        produced = []
        for frame in chosen:
            pred = frame["predicate"]
            for role in ("actor", "theme"):
                info = frame[role]
                span = list(info["span"])
                conf = float(info["conf"])
                if use_binder:
                    bound, bscore, _how = resolve_span(role, span, turns, i, notes)
                    span = list(bound)
                    if span != info["span"]:
                        conf = conf * min(1.0, float(bscore))
                produced.append({
                    "predicate": list(pred),
                    "role": role,
                    "span": list(span),
                    "confidence": round(max(0.0, min(1.0, conf)), 6),
                })
        triples.extend(produced)
        notes.append(make_note(i, text, frames, produced))
    triples.sort(key=lambda t: (
        t["predicate"][0], t["predicate"][1], t["predicate"][2],
        0 if t["role"] == "actor" else 1, t["span"][0], t["span"][1],
        t["span"][2],
    ))
    return {"triples": triples}


def validate_input_row(row) -> list[dict]:
    if not isinstance(row, dict) or set(row) != {"turns"}:
        raise ValueError("each input row must contain only turns")
    turns = row["turns"]
    if not isinstance(turns, list) or not turns:
        raise ValueError("turns must be a non-empty list")
    for turn in turns:
        if (not isinstance(turn, dict) or set(turn) != {"speaker", "text"}
                or not isinstance(turn["speaker"], str) or not turn["speaker"]
                or not isinstance(turn["text"], str) or not turn["text"].strip()):
            raise ValueError("bad turn schema")
        turn["text"].encode("utf-16-le", "strict")
    return turns


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.input.resolve()
    target = args.output.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if target.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {target}")
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    for name in ("temp",):
        (TMP_ROOT / name).mkdir(exist_ok=True)
    os.environ["TMP"] = os.environ["TEMP"] = os.environ["TMPDIR"] = str(TMP_ROOT / "temp")

    rows = []
    for line_no, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(validate_input_row(json.loads(line)))
        except Exception as exc:
            raise ValueError(f"invalid input line {line_no}: {exc}") from exc
    if not rows:
        raise ValueError("input is empty")

    model = load_frozen_model()
    store = FeatureStore()
    # Batch encode unseen texts once in the child venv.
    needed = []
    for turns in rows:
        for turn in turns:
            for _base, piece in chunks(turn["text"]):
                if text_key(piece) not in store.features:
                    needed.append(piece)
    if needed:
        store.ensure(sorted(set(needed)))

    output_rows = [predict_dialogue(turns, store, model) for turns in rows]
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="\n") as handle:
        for row in output_rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
