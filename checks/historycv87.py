"""Family-held-out development CV for link87 history binding.

Reads only tmp/split/input.jsonl and tmp/split/gold.jsonl. Writes only under
tmp/devhistory/. This is training diagnostics, never acceptance.

The split carries no provenance/family field, so five content/structure
families are defined below to keep related dialogue templates out together.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT.parent
V66 = WORK / "HEART-R7-V66-Local"
SPLIT = ROOT / "tmp" / "split"
OUT = ROOT / "tmp" / "devhistory"
N_ORIG = 334

# Absolute zero-based row indices in tmp/split/input.jsonl.
FAMILIES = {
    "F1_attraction_trip": {334, 335},
    "F2_dining_menu": {338, 339, 340, 342, 351},
    "F3_hotel_recommend": {336, 347, 348, 350},
    "F4_hotel_attribute": {337, 341, 343, 344, 345, 346, 349, 352, 354},
    "F5_location_open_qa": {353, 355, 356},
}
ROW_FAMILY = {idx: name for name, ids in FAMILIES.items() for idx in ids}

# The frozen predict85 FeatureStore asks lab85/encode_new.py to write below the
# read-only S85 tree. This inline child performs the same local-only encoding
# verbatim into tmp/devhistory, without calling the guarded output wrapper.
ENCODER_CHILD = r'''
import hashlib, json, sys
from pathlib import Path
import numpy as np
root = Path(__ROOT__)
sys.path.insert(0, str(root / "semantic"))
import encoder
encoder.configure_offline = lambda runtime_root=None: runtime_root
texts = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
model, tokenizer = encoder.load_local_encoder(Path(__MODEL__))
features, meta = encoder.encode_texts(texts, model, tokenizer, encoder.projection_matrix(), batch_size=16)
payload = {"f_" + hashlib.sha256(t.encode("utf-8")).hexdigest(): f for t, f in zip(texts, features, strict=True)}
payload["meta"] = np.array(json.dumps(meta, ensure_ascii=False))
with open(sys.argv[2], "xb") as handle:
    np.savez(handle, **payload)
'''


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def dump_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows), encoding="utf-8", newline="\n")


def triple_key(t):
    return (tuple(int(x) for x in t["predicate"]), str(t["role"]), tuple(int(x) for x in t["span"]))


def base_env():
    env = os.environ.copy()
    temp = OUT / "temp"
    temp.mkdir(parents=True, exist_ok=True)
    env.update({
        "PYTHONDONTWRITEBYTECODE": "1", "QQ_BRIDGE_TEST_LIVE": "0",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
        "TMP": str(temp), "TEMP": str(temp), "TMPDIR": str(temp),
        "HOME": str(OUT / "home"), "USERPROFILE": str(OUT / "home"),
        "XDG_CACHE_HOME": str(OUT / "xdg-cache"), "XDG_CONFIG_HOME": str(OUT / "xdg-config"),
        "HF_HOME": str(OUT / "hf-home"), "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    })
    for key in ("HOME", "USERPROFILE", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "HF_HOME"):
        Path(env[key]).mkdir(parents=True, exist_ok=True)
    return env


def import_from(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compute_upstream(name: str, rows, env):
    path = OUT / "upstreams" / f"{name}.jsonl"
    if path.is_file():
        cached = load_jsonl(path)
        if len(cached) == len(rows):
            return cached, {"cached": True, "sha256": sha_file(path)}
        path.unlink()
    for key, val in env.items():
        os.environ[key] = val
    sys.path[:0] = [str(ROOT / "lab85"), str(ROOT / "strict86"), str(ROOT / "event87"),
                    str(ROOT / "model86"), str(V66 / "v75"), str(V66 / "v73"), str(V66)]
    import predict85 as P
    P.TMP_ROOT = OUT / "predict_tmp"
    P.TMP_ROOT.mkdir(parents=True, exist_ok=True)
    model = P.load_frozen_model()
    store = P.FeatureStore()
    needed = []
    for turns in rows:
        for turn in turns:
            for _base, piece in P.chunks(turn["text"]):
                if P.text_key(piece) not in store.features:
                    needed.append(piece)
    if needed:
        missing = sorted({P.text_key(t): t for t in needed}.items())
        req = OUT / "predict_tmp" / "encode_request.json"
        feat_path = OUT / "predict_tmp" / "encode_features.npz"
        if feat_path.exists():
            feat_path.unlink()
        req.write_text(json.dumps([t for _k, t in missing], ensure_ascii=False), encoding="utf-8")
        llm_py = Path(env.get("HEART_LLMLINGUA_PYTHON", str(WORK / "llmlingua-venv" / "Scripts" / "python.exe")))
        code = ENCODER_CHILD.replace("__ROOT__", json.dumps(str(ROOT))).replace("__MODEL__", json.dumps(str(WORK / "llmlingua-model")))
        proc = subprocess.run([str(llm_py), "-B", "-X", "utf8", "-c", code, str(req), str(feat_path)],
                              cwd=str(ROOT), env=env, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError("local encoder child failed: " + proc.stderr[-1200:])
        import numpy as np
        with np.load(feat_path, allow_pickle=False) as pack:
            for key in pack.files:
                if key.startswith("f_"):
                    store.features[key[2:]] = np.array(pack[key], dtype=np.float32, copy=True)
        absent = [t for k, t in missing if k not in store.features]
        if absent:
            raise RuntimeError(f"local encoder missed {len(absent)} texts")
    if name == "lab85":
        outputs = [P.predict_dialogue(turns, store, model) for turns in rows]
        identity = {"entry": "predict85.predict_dialogue defaults", "threshold": P.THRESHOLD,
                    "max_frames": P.MAX_FRAMES, "use_binder": True}
    elif name == "strict86":
        SP = import_from("strict86_predict_cv", ROOT / "strict86" / "predict.py")
        config, params, mean, std, proj = SP.load_bundle()
        outputs = [SP.M.predict_dialogue(turns, store, model, config, params, mean, std, proj) for turns in rows]
        identity = {"entry": "strict86.predict -> model86.predict_dialogue", "config": config}
    elif name == "event87":
        EP = import_from("event87_predict_cv", ROOT / "event87" / "predict.py")
        config, params, mean, std, proj = EP.load_bundle()
        outputs = [EP.predict_dialogue(turns, store, model, config, params, mean, std, proj) for turns in rows]
        identity = {"entry": "event87.predict.predict_dialogue", "config": config}
    else:
        raise ValueError(name)
    dump_jsonl(path, outputs)
    return outputs, {"cached": False, "sha256": sha_file(path), **identity}


def ensure_model(tag: str, train_indices, rows, gold, upstream, env):
    model_path = OUT / "models" / f"{tag}.json"
    if model_path.is_file():
        return model_path, {"cached": True, "sha256": sha_file(model_path)}
    split_dir = OUT / "splits"
    inp = [rows[i] for i in train_indices]
    gs = [gold[i] for i in train_indices]
    bs = [upstream[i] for i in train_indices]
    inp_path, gold_path, base_path = (split_dir / f"{tag}.input.jsonl", split_dir / f"{tag}.gold.jsonl", split_dir / f"{tag}.base.jsonl")
    dump_jsonl(inp_path, inp); dump_jsonl(gold_path, gs); dump_jsonl(base_path, bs)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-B", "-X", "utf8", str(ROOT / "link87" / "train.py"),
           "--input", str(inp_path), "--gold", str(gold_path), "--out", str(model_path), "--base", str(base_path)]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, check=False)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    (OUT / "logs" / f"train_{tag}.log").write_text(proc.stdout + "\n---STDERR---\n" + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"train {tag} failed: {proc.stderr[-1200:]}")
    return model_path, {"cached": False, "sha256": sha_file(model_path), "seconds": round(time.perf_counter() - t0, 3)}


def gold_predicates(gold_row):
    return {tuple(int(x) for x in t["predicate"]) for t in gold_row.get("triples", [])}


def pred_frame_set(row):
    return {tuple(int(x) for x in t["predicate"]) for t in row.get("triples", [])}


def summarize(pred_rows, indices, gold, extra_stats=None):
    roles = {"actor": [0, 0], "theme": [0, 0]}  # hits, total
    hist_hits = hist_total = 0
    gt_all = pt_all = tp_all = 0
    gt_hist = pt_hist = tp_hist = 0
    upstream_empty = final_empty = collapsed = 0
    rejected = rejected_no_evidence = accepted = changed = recovered_pred = recovered_slots = 0
    gold_upstream_hit_then_lost = 0
    rejected_upstream_triples = 0
    rejected_gold_triples = 0
    per_dialogue = []
    for local, i in enumerate(indices):
        grows = gold[i].get("triples", [])
        got = pred_rows[local].get("triples", [])
        gkeys = {triple_key(t) for t in grows}
        pkeys = {triple_key(t) for t in got}
        gh = [t for t in grows if int(t["span"][0]) < int(t["predicate"][0])]
        hits = []
        for t in gh:
            role = t["role"]
            hit = triple_key(t) in pkeys
            roles.setdefault(role, [0, 0])[1] += 1
            roles[role][0] += int(hit)
            hist_total += 1; hist_hits += int(hit)
            if hit:
                hits.append({"role": role, "predicate": t["predicate"], "span": t["span"]})
        gp, pp = gold_predicates(gold[i]), pred_frame_set(pred_rows[local])
        ghist = {tuple(t["predicate"]) for t in gh}
        gt_all += len(gp); pt_all += len(pp); tp_all += len(gp & pp)
        gt_hist += len(ghist); pt_hist += len(pp); tp_hist += len(ghist & pp)
        was_empty = not pred_rows[local].get("triples", [])
        if was_empty:
            final_empty += 1
            if gkeys:
                collapsed += 1
        per_dialogue.append({"row": i, "gold_hist": len(gh), "hist_hits": len(hits), "gold_predicates": len(gp),
                             "predicate_hits": len(gp & pp), "empty": was_empty, "triples": len(got)})
        if extra_stats is not None:
            up_keys = extra_stats["upstream_keys"][local]
            st = extra_stats["stats"][local]
            rejected += int(st.get("rejected", 0)); rejected_no_evidence += int(st.get("rejected_no_evidence", 0))
            changed += int(st.get("changed_span", 0)); recovered_pred += int(st.get("recovered_predicates", 0))
            recovered_slots += int(st.get("recovered_slots", 0))
            accepted += int(st.get("kept", 0))
            rejected_upstream_triples += int(st.get("base", 0)) - len(up_keys & pkeys)
            for k in gkeys & up_keys:
                if k not in pkeys:
                    gold_upstream_hit_then_lost += 1
            for k in up_keys - pkeys:
                if k in gkeys:
                    rejected_gold_triples += 1
    def prf(tp, pred, gold_n):
        p = tp / pred if pred else 0.0
        r = tp / gold_n if gold_n else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return {"tp": tp, "pred": pred, "gold": gold_n, "precision": round(p, 6), "recall": round(r, 6), "f1": round(f, 6)}
    result = {
        "dialogues": len(indices), "history_gold": hist_total, "history_hits": hist_hits,
        "history_recall": round(hist_hits / hist_total, 6) if hist_total else 0.0,
        "history_by_role": {r: {"hits": v[0], "gold": v[1]} for r, v in roles.items()},
        "predicate_all": prf(tp_all, pt_all, gt_all),
        "predicate_history_event": prf(tp_hist, pt_hist, gt_hist),
        "empty_rows": final_empty, "gold_event_rows_emitted_empty": collapsed,
        "per_dialogue": per_dialogue,
    }
    if extra_stats is not None:
        result.update({"rejected_slots": rejected, "rejected_no_independent_evidence": rejected_no_evidence,
                       "rejected_by_learned_or_other_gate": rejected - rejected_no_evidence,
                       "accepted_or_kept_slots": accepted, "changed_spans": changed,
                       "recovered_predicates": recovered_pred, "recovered_slots": recovered_slots,
                       "gold_upstream_hit_lost": gold_upstream_hit_then_lost,
                       "upstream_triples_dropped_or_unmatched": rejected_upstream_triples,
                       "upstream_gold_triples_dropped_or_rewritten": rejected_gold_triples})
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstreams", default="lab85,strict86,event87")
    ap.add_argument("--skip-cached-models", action="store_true")
    args = ap.parse_args(argv)
    t_start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    env = base_env()
    rows_raw = load_jsonl(SPLIT / "input.jsonl")
    gold = load_jsonl(SPLIT / "gold.jsonl")
    if len(rows_raw) != 357 or len(gold) != 357:
        raise ValueError(f"expected 357 aligned rows, got {len(rows_raw)}/{len(gold)}")
    if set(ROW_FAMILY) != set(range(N_ORIG, 357)) or len(set(ROW_FAMILY.values())) != 5:
        raise ValueError("family mapping must cover all 23 new rows in 5 folds")
    hist_gold = [(i, t) for i in range(N_ORIG, 357) for t in gold[i].get("triples", []) if int(t["span"][0]) < int(t["predicate"][0])]
    if len(hist_gold) != 25:
        raise ValueError(f"expected 25 history gold roles in new rows, got {len(hist_gold)}")
    sys.path.insert(0, str(ROOT / "link87"))
    import core as C
    import rerank as R

    rows = [R.validate_input_row(r) for r in rows_raw]
    new_indices = list(range(N_ORIG, 357))
    report = {
        "scope": "family-held-out development CV; training diagnostics only; not acceptance",
        "input_sha256": sha_file(SPLIT / "input.jsonl"), "gold_sha256": sha_file(SPLIT / "gold.jsonl"),
        "families": {k: sorted(v) for k, v in FAMILIES.items()}, "history_gold_roles": len(hist_gold),
        "upstreams": {}, "timing_seconds": {},
    }
    upstream_names = [x.strip() for x in args.upstreams.split(",") if x.strip()]
    for up_name in upstream_names:
        tu = time.perf_counter()
        print(f"[upstream] {up_name}", flush=True)
        up_all, up_identity = compute_upstream(up_name, rows, env)
        up_base = [R.normalize_base_row(x, turns) for x, turns in zip(up_all, rows)]
        up_new = up_all[N_ORIG:]
        echo = {"identity": up_identity, "candidate_reach": {}, "models": {}, "states": {}, "folds": {}}
        # Candidate reachability uses the frozen upstream rows only for extra history/base candidates.
        reach_oracle = reach_up = pred_emitted = 0
        unreachable_breakdown = defaultdict(int)
        for i, gt in hist_gold:
            turns = rows[i]
            pred = [int(x) for x in gt["predicate"]]
            role = gt["role"]
            span = [int(x) for x in gt["span"]]
            items = C.build_slot_candidates(turns, up_base[i], pred, role)
            spans = {tuple(it["cand"]["span"]) for it in items}
            oracle_ok = tuple(span) in spans
            pred_ok = tuple(pred) in {tuple(t["predicate"]) for t in up_base[i]}
            reach_oracle += int(oracle_ok)
            reach_up += int(oracle_ok and pred_ok)
            pred_emitted += int(pred_ok)
            if not pred_ok:
                unreachable_breakdown["upstream_predicate_missed"] += 1
            elif not oracle_ok:
                unreachable_breakdown["predicate_present_but_gold_span_not_proposed"] += 1
            else:
                unreachable_breakdown["reachable_given_upstream_predicate"] += 1
        echo["candidate_reach"] = {"gold_history_roles": len(hist_gold), "oracle_predicate_reachable": reach_oracle,
                                   "upstream_predicate_present": pred_emitted, "reachable_given_upstream": reach_up,
                                   "oracle_rate": round(reach_oracle / len(hist_gold), 6),
                                   "upstream_conditioned_rate": round(reach_up / len(hist_gold), 6),
                                   "breakdown": dict(unreachable_breakdown)}
        echo["states"]["upstream_frozen"] = summarize(up_new, new_indices, gold)
        # Original model: trained once on the original 334 only.
        print(f"[train] {up_name} original334", flush=True)
        orig_model_path, orig_info = ensure_model(f"{up_name}_orig334", list(range(N_ORIG)), rows_raw, gold, up_all, env)
        orig_model = R.Model.load(orig_model_path)
        orig_out = []
        for i in new_indices:
            triples, _stats = R.predict_dialogue(rows[i], up_base[i], orig_model)
            orig_out.append({"triples": triples})
        echo["models"]["orig334"] = orig_info
        echo["states"]["link87_orig334"] = summarize(orig_out, new_indices, gold)
        # Five strict family-held-out extended models.
        ext_by_row = {}
        ext_stats_by_row = {}
        for fold_name in sorted(FAMILIES):
            heldout_abs = sorted(FAMILIES[fold_name])
            train_idx = list(range(N_ORIG)) + [i for i in new_indices if i not in set(heldout_abs)]
            tag = f"{up_name}_{fold_name}"
            print(f"[train] {tag} n={len(train_idx)} holdout={len(heldout_abs)}", flush=True)
            mp, info = ensure_model(tag, train_idx, rows_raw, gold, up_all, env)
            echo["models"][tag] = {**info, "train_rows": len(train_idx), "heldout_rows": heldout_abs}
            model = R.Model.load(mp)
            fold_out, fold_stats, fold_base_norm = [], [], []
            for i in heldout_abs:
                triples, st = R.predict_dialogue(rows[i], up_base[i], model)
                row_out = {"triples": triples}
                ext_by_row[i] = triples
                ext_stats_by_row[i] = st
                fold_out.append(row_out); fold_stats.append(st); fold_base_norm.append(up_base[i])
            echo["folds"][fold_name] = {"heldout_rows": heldout_abs, "gold_history_roles": sum(1 for i, _ in hist_gold if i in set(heldout_abs)),
                                         "metrics": summarize(fold_out, heldout_abs, gold)}
        ext_preds = [{"triples": ext_by_row[i]} for i in new_indices]
        ext_aux = {"stats": [ext_stats_by_row[i] for i in new_indices],
                   "upstream_keys": [set(map(triple_key, up_base[i])) for i in new_indices]}
        echo["states"]["link87_ext_fold_oof"] = summarize(ext_preds, new_indices, gold, ext_aux)
        # Add upstream-empty statistics to frozen state without mutating general summarizer shape.
        up_empty = sum(1 for r in up_new if not r.get("triples"))
        echo["states"]["upstream_frozen"]["empty_rows"] = up_empty
        echo["seconds"] = round(time.perf_counter() - tu, 3)
        report["upstreams"][up_name] = echo
    report["timing_seconds"]["total"] = round(time.perf_counter() - t_start, 3)
    (OUT / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    # Concise console summary.
    for up_name, d in report["upstreams"].items():
        print(f"== {up_name} ({d['seconds']}s) ==")
        print("reach", d["candidate_reach"])
        for state in ("upstream_frozen", "link87_orig334", "link87_ext_fold_oof"):
            s = d["states"][state]
            print(state, "hist", s["history_hits"], "/", s["history_gold"], "pred_all", s["predicate_all"],
                  "pred_hist", s["predicate_history_event"], "empty", s["empty_rows"],
                  "rejected", s.get("rejected_slots"), "noev", s.get("rejected_no_independent_evidence"),
                  "goldlost", s.get("gold_upstream_hit_lost"))
        for fname, f in d["folds"].items():
            m = f["metrics"]
            print(" ", fname, "hist", m["history_hits"], "/", m["history_gold"], "pred", m["predicate_all"]["tp"], "/", m["predicate_all"]["gold"], "empty", m["empty_rows"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
