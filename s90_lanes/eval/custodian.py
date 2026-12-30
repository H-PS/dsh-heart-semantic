"""Offline four-way evaluation for an independent custodian, outside the project tree."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unicodedata import normalize

from scripts.audit_s06_controls import PERF, sources
from . import baselines as controls
from .dataset import check_row, fingerprints, read_rows, stats
from .recompute import cross_check, read_predictions
from .run import digest, evaluate
from .worker import check_projection

ROOT = controls.adapters.ROOT
KEYS = ("s88_original", "local_s89_fit88", "external_b", "s90-integrated")
ATTESTATIONS = {"offline_use_approved", "labels_held_by_evaluator", "families_unseen",
                "prior_panels_excluded", "source_reviewed"}
PANEL = {"schema", "purpose", "protocol_sha256", "rows_sha256", "samples", "families",
         "attestations", "cpu_ms_per_arm", "rss_bytes_per_arm"}
EVENT = {"predicate", "predicate_text", "roles", "role_text", "factuality", "negated",
         "quoted", "hypothetical", "implicit", "source", "memory_eligible", "is_history_role"}
THREADS = {"OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
           "PYTHONHASHSEED": "0"}


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("ascii")


def _unique(pairs):
    result = dict(pairs)
    _require(len(result) == len(pairs), "duplicate JSON key")
    return result


def _json(data):
    result = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
    # Reject non-finite values and unpaired surrogates anywhere, including metadata.
    json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return result


def _outside(path):
    _require(path.is_absolute() and path == path.resolve() and not path.is_relative_to(ROOT),
             "expected a separate absolute custodian path")


def _files(folder, expected):
    _outside(folder)
    _require(folder.is_dir() and {p.name for p in folder.iterdir()} == set(expected),
             "unexpected file set")
    for name in expected:
        path = folder / name
        _require(not path.is_symlink() and path.is_file() and path.stat().st_nlink == 1,
                 "expected private regular file")


def protocol():
    versions = sources()
    versions["s90_lanes/eval/custodian.py"] = digest(Path(__file__))
    arms = []
    for key in KEYS:
        predictor, route, weights = controls.spec(key)
        controls._files(weights)
        arms.append(dict(key=key, label=controls.ARMS[key], predictor=predictor,
                         route=route or controls.ARMS[key], weights=weights))
    return dict(schema="s90.custodian.protocol.v1", arms=arms, threads=THREADS,
                extra_generation_calls=0, code=versions, scorer_sha256=controls.SCORER,
                train_sha256=controls.TRAIN, dev_sha256=controls.DEV)


def protocol_digest():
    return sha256(_canonical(protocol())).hexdigest()


def _manifest(meta):
    _require(type(meta) is dict and set(meta) == PANEL and meta["schema"] == "s90.custodian.panel.v1"
             and meta["protocol_sha256"] == protocol_digest(), "wrong panel protocol")
    for field in ("samples", "families", "cpu_ms_per_arm", "rss_bytes_per_arm"):
        _require(type(meta[field]) is int and meta[field] > 0, "invalid count or budget")
    _require(meta["rss_bytes_per_arm"] <= 2**32, "RSS ceiling above four GiB")
    if meta["purpose"] == "contract_fixture":
        _require(meta["attestations"] == {}, "fixture cannot attest independence")
    else:
        flags = meta["attestations"]
        _require(meta["purpose"] == "custodian" and type(flags) is dict
                 and set(flags) == ATTESTATIONS and all(v is True for v in flags.values()),
                 "missing custodian attestations")


def _keys(row):
    for k in ("id", "family"):
        value = row[k]
        _require(type(value) is str and value and value == value.strip(), "invalid metadata")
        yield k, normalize("NFKC", value).casefold()
    yield from fingerprints(row)


def _separation(rows, known):
    previous = {key for row in known for key in _keys(row)}
    seen = set()
    owners = {}
    for row in rows:
        _require(type(row) is dict and set(row) == {"id", "family", "domain", "turns", "gold"}
                 and type(row["turns"]) is list
                 and all(type(t) is dict and set(t) == {"speaker", "text"} for t in row["turns"])
                 and type(row["gold"]) is dict and set(row["gold"]) == {"events"}
                 and type(row["gold"]["events"]) is list, "unexpected row or worker fields")
        for event in row["gold"]["events"]:
            _require(type(event) is dict and event.keys() in (EVENT, EVENT | {"source_span", "source_text"}),
                     "unreviewed scoring fields")
        check_row(row)
        keys = set(_keys(row))
        _require(previous.isdisjoint(keys), "overlap with development material")
        unique = {pair for pair in keys if pair[0] in ("id", "dialogue")}
        _require(seen.isdisjoint(unique), "duplicate dialogue or ID")
        seen.update(unique)
        for key in keys - unique:
            _require(owners.setdefault(key, row["family"]) == row["family"],
                     "family alias or split frame")


def load_panel(folder, pin):
    """Only a separately pinned manifest can supply the batch and common limits."""
    _files(folder, ("manifest.json", "rows.jsonl"))
    saved = (folder / "manifest.json").read_bytes()
    _require(type(pin) is str and sha256(saved).hexdigest() == pin, "wrong manifest pin")
    meta = _json(saved)
    _manifest(meta)
    raw = (folder / "rows.jsonl").read_bytes()
    _require(sha256(raw).hexdigest() == meta["rows_sha256"], "wrong panel bytes")
    known = controls.inputs() + read_rows("train")
    try:
        rows = [_json(line) for line in raw.splitlines()]
        _separation(rows, known)
        _require(len(rows) == meta["samples"]
                 and len({row["family"] for row in rows}) == meta["families"], "wrong counts")
    except (KeyError, ValueError, TypeError, AttributeError, IndexError, RecursionError):
        raise ValueError("invalid, repeated or overlapping panel") from None
    return meta, rows


def _header(meta, pin, rows):
    return dict(schema="s90.custodian.summary.v1", purpose=meta["purpose"],
                independent_acceptance="NOT_RUN" if meta["purpose"] == "contract_fixture"
                else "REQUIRES_EXTERNAL_REVIEW",
                manifest_sha256=pin, panel_sha256=meta["rows_sha256"],
                protocol_sha256=meta["protocol_sha256"], scorer_sha256=controls.SCORER,
                extra_generation_calls=0, counts=stats(rows),
                cpu_ms_per_arm=meta["cpu_ms_per_arm"], rss_bytes_per_arm=meta["rss_bytes_per_arm"])


def _budget(metrics, meta):
    _require(metrics["cpu_total_ms"] <= meta["cpu_ms_per_arm"]
             and metrics["peak_rss_bytes"] <= meta["rss_bytes_per_arm"], "arm exceeded budget")


def _check_arm(key, arm, folder, rows, meta):
    path = folder / (key + ".jsonl")
    predictor, route, weights = controls.spec(key)
    label = controls.ARMS[key]
    metrics = arm["metrics"]
    expected = dict(key=key, arm=label, predictor=predictor, route=route or label, status="RUN",
                    inference_inputs_sha256=weights, predictions_sha256=digest(path), metrics=metrics)
    _require(_canonical(arm) == _canonical(expected), "changed arm metadata or predictions")
    outputs = read_predictions(path)
    _require(list(outputs) == [r["id"] for r in rows], "changed batch or order")
    for result in outputs.values():
        check_projection(result)
    exact = cross_check(rows, outputs)
    _require(metrics.keys() == set(exact) | set(PERF) | {"model_bytes", "runtime_fit_pickle_bytes"}
             and _canonical({key: metrics[key] for key in exact}) == _canonical(exact)
             and metrics["runtime_fit_pickle_bytes"] is None
             and type(metrics["model_bytes"]) is int
             and metrics["model_bytes"] == sum(p.stat().st_size for p in controls._files(weights)),
             "invalid aggregate metrics")
    controls._measurements(rows, metrics)
    _require(all(set(band) == {"calls", "p50_ms", "p95_ms"}
                 and band["p95_ms"] <= metrics["cpu_total_ms"]
                 for band in metrics["cpu_by_length"].values())
             and metrics["cold_first_call_ms"] <= metrics["wall_total_ms"]
             and metrics["dialogues_per_wall_second"] ==
             round(1000 * len(rows) / metrics["wall_total_ms"], 3),
             "inconsistent timing breakdown")
    _budget(metrics, meta)


def verify(panel, pin, folder, summary_pin):
    """Recompute from private predictions without a new model call or revealing any IDs."""
    meta, rows = load_panel(panel, pin)
    _files(folder, ["summary.json", *(key + ".jsonl" for key in KEYS)])
    raw = (folder / "summary.json").read_bytes()
    _require(sha256(raw).hexdigest() == summary_pin, "wrong summary pin")
    doc = _json(raw)
    arms = doc["arms"]
    _require(type(arms) is list and len(arms) == len(KEYS)
             and _canonical(doc) == _canonical(dict(_header(meta, pin, rows), arms=arms)),
             "changed comparison header or arm count")
    for key, arm in zip(KEYS, arms, strict=True):
        _check_arm(key, arm, folder, rows, meta)
    _require(arms[2]["predictions_sha256"] == arms[3]["predictions_sha256"],
             "default is no longer identical to the reviewed B")
    return doc


def run(panel, pin, destination):
    """Publish locally only after all four private streams and aggregate fields agree."""
    _outside(destination)
    if destination.exists():
        raise FileExistsError("destination exists")
    _require(all(os.environ.get(k) == v for k, v in THREADS.items()), "wrong worker environment")
    meta, rows = load_panel(panel, pin)
    with TemporaryDirectory(dir=destination.parent) as temp:
        folder = Path(temp) / "private"
        folder.mkdir(mode=0o700)
        arms = []
        for key in KEYS:
            predictor, route, weights = controls.spec(key)
            arm = evaluate(rows, controls.ARMS[key], predictor, route=route,
                           models=controls._files(weights), predictions=folder / (key + ".jsonl"))
            _require(arm["status"] == "RUN", "baseline NOT_RUN")
            _budget(arm["metrics"], meta)
            arms.append(dict(arm, key=key, inference_inputs_sha256=weights))
        raw = _canonical(dict(_header(meta, pin, rows), arms=arms)) + b"\n"
        summary_pin = sha256(raw).hexdigest()
        (folder / "summary.json").write_bytes(raw)
        verify(panel, pin, folder, summary_pin)
        _require(not destination.exists() and not destination.is_symlink(), "destination changed")
        folder.rename(destination)
    return summary_pin


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument("--protocol", action="store_true")
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--verify", metavar="SUMMARY_SHA256")
    cli.add_argument("--panel", type=Path)
    cli.add_argument("--manifest-sha256")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.protocol:
        if any((args.panel, args.manifest_sha256, args.output)):
            cli.error("protocol does not consume private files")
        print(protocol_digest())
        return
    if not all((args.panel, args.manifest_sha256, args.output)):
        cli.error("NOT_RUN requires panel, manifest pin and private output directory")
    try:
        if args.run:
            result = run(args.panel, args.manifest_sha256, args.output)
        else:
            verify(args.panel, args.manifest_sha256, args.output, args.verify)
            result = args.verify
    except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError, OverflowError):
        # Predictor and data exceptions may contain snippets of the private batch.
        cli.error("NOT_RUN check local panel, protocol, private destination and shared budget")
    print(result)


if __name__ == "__main__":
    # Only the dedicated CLI process sets the environment for its four children.
    os.environ.update(THREADS)
    main()
