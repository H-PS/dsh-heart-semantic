"""Train rank86 historical link + NULL accept models on permitted training folds only.

Training sources: HEART-R7-V66-Local v69/authored, v69/openFit, v73/learning/extra.txt
(334 dialogues; same train split as S84 semantic export).  It never reads V70
talkDev/qaDev or any blind/independent directory.  Upstream realism comes from
running the allowed lab85 baseline on the training fold only, plus synthetic
current-reference hypotheses derived from training gold (for the 12 historical
pronoun dialogues where the baseline emits no frame).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
S86 = HERE.parent
WORK = S86.parent
V66 = WORK / "HEART-R7-V66-Local"
sys.path[:0] = [str(HERE), str(V66 / "v75"), str(V66 / "v73"), str(V66 / "v71"), str(V66)]

from core73 import annotated  # noqa: E402
from rank86_core import (build_candidates, featurize_accept, featurize_link,  # noqa: E402
                         slice_u16, u16_offsets)


KIND_WEIGHT = {"exact": 0.35, "partial": 2.0, "hist": 4.0, "wrong_hist": 3.0, "real_base": 0.7, "false": 1.0, "default": 1.0}


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_train():
    rows = []
    for name in ["v69/authored", "v69/openFit"]:
        ins = [json.loads(x) for x in (V66 / name / "input.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        gs = [json.loads(x) for x in (V66 / name / "gold.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        for a, b in zip(ins, gs):
            rows.append({"source": name, "turns": a["turns"], "gold": b["triples"]})
    for line in (V66 / "v73/learning/extra.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        turns, gold = annotated(line)
        trips = [{"predicate": list(p), "role": r, "span": list(s)} for p, r, s in sorted(gold)]
        rows.append({"source": "v73/extra", "turns": turns, "gold": trips})
    return rows


def write_train_exports(rows):
    dev = HERE / "dev"
    dev.mkdir(exist_ok=True)
    inp, gold = dev / "train.input.jsonl", dev / "train.gold.jsonl"
    with inp.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps({"turns": r["turns"]}, ensure_ascii=False, separators=(",", ":")) + "\n")
    with gold.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps({"triples": r["gold"]}, ensure_ascii=False, separators=(",", ":")) + "\n")
    return inp, gold


def baseline_on_train(inp: Path):
    dev_base = HERE / "dev" / "base_train.jsonl"
    if dev_base.is_file():
        rows = [json.loads(x) for x in dev_base.read_text(encoding="utf-8").splitlines() if x.strip()]
        if len(rows) == 334:
            return rows
    tmp_root = S86 / "tmp" / "rank86"
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="trainbase-", dir=tmp_root) as td:
        out = Path(td) / "base.jsonl"
        proc = subprocess.run([sys.executable, "-B", "-X", "utf8", str(S86 / "lab85" / "predict85.py"),
                               "--input", str(inp), "--output", str(out)],
                              cwd=str(S86), capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError("lab85 baseline failed on train: " + proc.stderr[-300:])
        rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines() if x.strip()]
    dev_base.parent.mkdir(exist_ok=True)
    dev_base.write_text("\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in rows) + "\n", encoding="utf-8")
    return rows


def find_span_u16(text: str, sub: str, start_cp: int = 0):
    idx = text.find(sub, start_cp)
    if idx < 0:
        return None
    off = u16_offsets(text)
    return off[idx], off[idx + len(sub)]


def current_ref_span(text: str, role: str, pred_span):
    off = u16_offsets(text)
    try:
        ps, pe = off.index(pred_span[1]), off.index(pred_span[2])
    except ValueError:
        ps, pe = 0, len(text)
    if role == "actor":
        for sub in ["他们", "她们", "他", "她"]:
            # prefer an occurrence before the predicate
            best = None
            start = 0
            while True:
                idx = text.find(sub, start)
                if idx < 0:
                    break
                if idx < ps:
                    best = idx
                    break
                start = idx + 1
            if best is not None:
                a, b = find_span_u16(text, sub, best)
                return [0, a, b]
    else:
        for sub in ["它们", "它"]:
            start = pe
            a_b = find_span_u16(text, sub, start)
            if a_b is None:
                a_b = find_span_u16(text, sub, 0)
            if a_b is not None:
                return [0, a_b[0], a_b[1]]
        m = re.search(r"(?:这|那)(?:[一二两三四五六七八九十]?[本领张个件位条把辆间座份些种块根台部页只门盏杯双对片支条件套堆群批])?[\u4e00-\u9fff]{1,4}", text)
        if m:
            a_b = find_span_u16(text, m.group(0), m.start())
            if a_b is not None:
                return [0, a_b[0], a_b[1]]
    return None


def span_list(turns, sp):
    return [int(sp[0]), int(sp[1]), int(sp[2])]


def gold_map(gold):
    return {(tuple(r["predicate"]), r["role"]): span_list([], r["span"]) for r in gold}


def main():
    rows = load_train()
    inp_path, gold_path = write_train_exports(rows)
    base_rows_all = baseline_on_train(inp_path)
    assert len(base_rows_all) == len(rows)

    slots = []      # {group, ctx, items, spans, gold, gold_present}
    link_items = []  # {slot, group, feat, label, span}

    def add_slot(group, turns, base_rows, triple, gold_span, force_reject=False, include=True, kind="default"):
        items = build_candidates(turns, base_rows, triple)
        if not items:
            return False
        ctx = items[0]["ctx"]
        spans = [tuple(c["cand"]["span"]) for c in items]
        gold_t = tuple(gold_span) if gold_span is not None else None
        present = gold_t is not None and gold_t in spans
        if not include:
            return False
        if force_reject and gold_span is None:
            label = 0
        elif present:
            label = 1
        else:
            label = 0
        sid = len(slots)
        slots.append({"group": group, "ctx": ctx, "items": items, "gold": gold_t,
                      "gold_present": present, "label": label, "force_reject": force_reject,
                      "kind": kind, "weight": KIND_WEIGHT.get(kind, 1.0)})
        for c, sp in zip(items, spans):
            y = 1 if (gold_t is not None and sp == gold_t and not force_reject) else 0
            link_items.append({"slot": sid, "group": group, "feat": featurize_link(c),
                               "label": y, "span": sp, "weight": KIND_WEIGHT.get(kind, 1.0)})
        return True

    for gi, row in enumerate(rows):
        turns = row["turns"]
        gold = row["gold"]
        gmap = gold_map(gold)
        # synthetic base rows: prior gold frames (realistic context) + current hypothesis later
        prior_gold = []
        ngold = 0
        for tri in gold:
            pred, role, gspan = span_list(turns, tri["predicate"]), tri["role"], span_list(turns, tri["span"])
            ngold += 1
            conf = 0.84 + (ngold % 5) * 0.03
            # 1) exact gold-span hypothesis
            base_rows = prior_gold + [{"predicate": pred, "role": role, "span": list(gspan), "confidence": conf}]
            add_slot(gi, turns, base_rows, base_rows[-1], gspan, kind="exact")
            # 2) partial span hypothesis (learn left expansion / full NP)
            surf = slice_u16(turns[gspan[0]]["text"], gspan[1], gspan[2])
            if len(surf) >= 3:
                starts = set()
                if "的" in surf and surf.rfind("的") + 1 < len(surf):
                    suffix = surf[surf.rfind("的") + 1:]
                    starts.add(gspan[2] - len(suffix.encode("utf-16-le")) // 2)
                for k in (1, 2, 3):
                    if len(surf) > k:
                        starts.add(gspan[2] - len(surf[-k:].encode("utf-16-le")) // 2)
                for start_u in sorted(starts):
                    if not valid_partial(turns, gspan, start_u):
                        continue
                    pconf = 0.58
                    base_rows = prior_gold + [{"predicate": pred, "role": role, "span": [gspan[0], start_u, gspan[2]], "confidence": pconf}]
                    items = build_candidates(turns, base_rows, base_rows[-1])
                    if any(tuple(c["cand"]["span"]) == tuple(gspan) for c in items):
                        add_slot(gi, turns, base_rows, base_rows[-1], gspan, kind="partial")
            # 3) historical gold hypothesis: unresolved current pronoun/demonstrative
            if gspan[0] < pred[0]:
                ref = current_ref_span(turns[pred[0]]["text"], role, pred)
                if ref is not None:
                    ref[0] = pred[0]
                    h_triple = {"predicate": pred, "role": role, "span": ref, "confidence": 0.62}
                    add_slot(gi, turns, prior_gold + [h_triple], h_triple, gspan, kind="hist")
            # 4) wrong historical base for current gold, where a prior same-role mention exists
            if gspan[0] == pred[0] and prior_gold:
                same_role = [x for x in prior_gold if x["role"] == role]
                if same_role:
                    wrong = same_role[-1]
                    w_triple = {"predicate": pred, "role": role, "span": list(wrong["span"]), "confidence": 0.55}
                    items = build_candidates(turns, prior_gold + [w_triple], w_triple)
                    if any(tuple(c["cand"]["span"]) == tuple(gspan) for c in items):
                        add_slot(gi, turns, prior_gold + [w_triple], w_triple, gspan, kind="wrong_hist")
            # append this gold frame for later turns' history
            prior_gold.append({"predicate": pred, "role": role, "span": list(gspan), "confidence": conf})

        # 5) real upstream baseline slots on training fold (may include wrong spans)
        b_row = base_rows_all[gi].get("triples", [])
        for t in b_row:
            pred = t["predicate"]
            gspan = gmap.get((tuple(pred), t["role"]))
            add_slot(gi, turns, b_row, {"predicate": pred, "role": t["role"], "span": list(t["span"]), "confidence": t.get("confidence", 0.5)}, gspan, kind="real_base")

        # 6) synthetic false-predicate slots for NULL rejection training
        all_preds = [tuple(x["predicate"]) for x in gold]
        false_made = 0
        for ti, turn in enumerate(turns):
            if false_made >= 2:
                break
            text = turn["text"]
            if len(text) < 4:
                continue
            # choose a short span that does not overlap any gold predicate in this turn
            candidates_pred = []
            for ln in (2, 3):
                for st in range(0, max(1, len(text) - ln + 1), max(2, ln)):
                    off = u16_offsets(text)
                    sp = [ti, off[st], off[min(len(text), st + ln)]]
                    if sp[2] <= sp[1]:
                        continue
                    if any(overlap(sp, p) for p in all_preds if p[0] == ti):
                        continue
                    if slice_u16(text, sp[1], sp[2]).strip() in ("", "，", "。", "！", "？"):
                        continue
                    candidates_pred.append(sp)
                    break
                if candidates_pred:
                    break
            if not candidates_pred:
                continue
            psp = candidates_pred[0]
            role = "actor" if false_made % 2 == 0 else "theme"
            # base span: a structural chunk or tiny prefix away from predicate
            bsp = [ti, 0, min(2, len(text))]
            off = u16_offsets(text)
            if bsp[2] <= bsp[1]:
                continue
            conf = 0.42 if role == "actor" else 0.58
            f_triple = {"predicate": psp, "role": role, "span": bsp, "confidence": conf}
            add_slot(gi, turns, [f_triple], f_triple, None, force_reject=True, kind="false")
            false_made += 1

    print(f"slots={len(slots)} link_items={len(link_items)} groups={len(rows)}")
    # ---------- link model (GroupKFold OOF + final) ----------
    link_feats = sorted({k for x in link_items for k in x["feat"]})
    Xl = np.zeros((len(link_items), len(link_feats)), dtype=np.float64)
    for i, x in enumerate(link_items):
        f = x["feat"]
        for j, name in enumerate(link_feats):
            Xl[i, j] = f.get(name, 0.0)
    yl = np.array([x["label"] for x in link_items], dtype=np.int32)
    gl = np.array([x["group"] for x in link_items], dtype=np.int32)
    wl = np.array([x["weight"] for x in link_items], dtype=np.float64)
    cv = GroupKFold(n_splits=5)
    oof_logit = np.zeros(len(link_items), dtype=np.float64)
    for tr, va in cv.split(Xl, yl, gl):
        if len(set(yl[tr])) < 2:
            oof_logit[va] = -2.0
            continue
        clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced", solver="lbfgs")
        clf.fit(Xl[tr], yl[tr], sample_weight=wl[tr])
        oof_logit[va] = clf.decision_function(Xl[va])
    link_clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced", solver="lbfgs")
    link_clf.fit(Xl, yl, sample_weight=wl)
    # ---------- slot accept features from OOF link scores ----------
    slot_link_idx = {}
    for i, x in enumerate(link_items):
        slot_link_idx.setdefault(x["slot"], []).append(i)
    accept_rows = []
    for sid, s in enumerate(slots):
        idxs = slot_link_idx.get(sid, [])
        scored = []
        for i in idxs:
            lg = float(oof_logit[i])
            scored.append({"cand": s["items"][idxs.index(i)]["cand"], "logit": lg, "prob": 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, lg))))})
        if scored:
            best_idx = max(range(len(scored)), key=lambda k: (scored[k]["logit"], scored[k]["cand"].get("is_base", 0.0), len(scored[k]["cand"]["span"]), -k))
        else:
            best_idx = 0
        af = featurize_accept(s["ctx"], scored, best_idx)
        accept_rows.append({"feat": af, "label": s["label"], "group": s["group"],
                            "weight": s["weight"],
                            "best_span": scored[best_idx]["cand"]["span"] if scored else None,
                            "gold": s["gold"], "gold_present": s["gold_present"], "prob": None})
    accept_feats = sorted({k for x in accept_rows for k in x["feat"]})
    Xa = np.zeros((len(accept_rows), len(accept_feats)), dtype=np.float64)
    for i, x in enumerate(accept_rows):
        f = x["feat"]
        for j, name in enumerate(accept_feats):
            Xa[i, j] = f.get(name, 0.0)
    ya = np.array([x["label"] for x in accept_rows], dtype=np.int32)
    ga = np.array([x["group"] for x in accept_rows], dtype=np.int32)
    wa = np.array([x["weight"] for x in accept_rows], dtype=np.float64)
    oof_a = np.zeros(len(accept_rows), dtype=np.float64)
    for tr, va in cv.split(Xa, ya, ga):
        if len(set(ya[tr])) < 2:
            oof_a[va] = 0.5
            continue
        clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced", solver="lbfgs")
        clf.fit(Xa[tr], ya[tr], sample_weight=wa[tr])
        oof_a[va] = clf.predict_proba(Xa[va])[:, 1]
    accept_clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced", solver="lbfgs")
    accept_clf.fit(Xa, ya, sample_weight=wa)
    for i, p in enumerate(oof_a):
        accept_rows[i]["prob"] = float(p)

    def eval_threshold(th):
        tp = fp = fn = 0
        for x in accept_rows:
            emit = x["prob"] >= th
            gold = x["gold"]
            correct = emit and gold is not None and x["best_span"] is not None and tuple(x["best_span"]) == tuple(gold)
            if correct:
                tp += 1
            else:
                if emit:
                    fp += 1
                if gold is not None:
                    fn += 1
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        return f1, tp, fp, fn

    best = (-1.0, None)
    grid = sorted({round(x["prob"], 4) for x in accept_rows} | {0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9})
    for th in grid:
        if not 0.0 < th < 1.0:
            continue
        f1, tp, fp, fn = eval_threshold(th)
        if f1 > best[0] + 1e-12:
            best = (f1, th, tp, fp, fn)
    _, threshold, tp, fp, fn = best
    # link top-1 OOF accuracy on covered slots
    covered = [i for i, s in enumerate(slots) if s["gold_present"]]
    link_correct = 0
    for sid in covered:
        idxs = slot_link_idx.get(sid, [])
        if not idxs:
            continue
        best_i = max(idxs, key=lambda i: (oof_logit[i], link_items[i]["label"], -i))
        if tuple(link_items[best_i]["span"]) == tuple(slots[sid]["gold"]):
            link_correct += 1
    # base exact baseline on the same covered slots
    base_correct = 0
    for sid in covered:
        bs = tuple(slots[sid]["ctx"]["base_span"])
        if bs == tuple(slots[sid]["gold"]):
            base_correct += 1
    model = {
        "version": "rank86-historical-role-rerank-v1",
        "trained_on": ["v69/authored", "v69/openFit", "v73/learning/extra.txt"],
        "training_dialogues": len(rows),
        "trained_without": "V70 talkDev/qaDev and independent/blind sets",
        "link": {"features": link_feats, "weights": [float(x) for x in link_clf.coef_[0]], "bias": float(link_clf.intercept_[0])},
        "accept": {"features": accept_feats, "weights": [float(x) for x in accept_clf.coef_[0]], "bias": float(accept_clf.intercept_[0])},
        "accept_threshold": float(threshold),
        "metadata": {
            "slots": len(slots), "link_items": len(link_items),
            "link_positive": int(yl.sum()), "accept_positive": int(ya.sum()),
            "cv_groups": len(rows), "accept_threshold_cv_f1": float(best[0]),
            "accept_cv_tp_fp_fn": [int(tp), int(fp), int(fn)],
            "link_oof_top1_accuracy_covered": link_correct / max(1, len(covered)),
            "base_exact_accuracy_covered": base_correct / max(1, len(covered)),
            "covered_slots": len(covered),
            "slot_kinds": {k: sum(1 for z in slots if z["kind"] == k) for k in sorted({z["kind"] for z in slots})},
            "source_sha256": {"train_input": sha_file(inp_path), "train_gold": sha_file(gold_path)},
        },
    }
    out = HERE / "model.json"
    out.write_text(json.dumps(model, ensure_ascii=False, indent=2), encoding="utf-8")
    report = dict(model["metadata"])
    report["accept_threshold"] = float(threshold)
    report["model_sha256"] = sha_file(out)
    (HERE / "train_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def overlap(a, b):
    return a[0] == b[0] and a[1] < b[2] and b[1] < a[2]


def valid_partial(turns, gspan, start_u):
    if not (0 <= start_u < gspan[2]):
        return False
    return True


if __name__ == "__main__":
    main()
