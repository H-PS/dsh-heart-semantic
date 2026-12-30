"""Offline CPU benchmark for the frozen S85 local semantic entry point.

Only writes aggregate benchmark artifacts below tmp/bench/. Reads the existing
lab85 predictor, S84 frozen feature cache and local model through the normal
offline path. No network, host, production store, audit85 or other-group tmp.

Run with parser-venv from HEART-R7-S85-Local:
  python -B -X utf8 checks/bench85.py
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "lab85"
S84_CACHE = (ROOT.parent / "HEART-R7-S84-Local" / "tmp" /
             "s84-semantic-run" / "encode" / "features.npz")
BENCH_ROOT = ROOT / "tmp" / "bench"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


if os.name == "nt":
    from ctypes import wintypes

    TH32CS_SNAPPROCESS = 0x2
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    PROCESS_VM_READ = 0x10

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    kernel32.Process32FirstW.argtypes = [ctypes.c_void_p, ctypes.POINTER(PROCESSENTRY32W)]
    kernel32.Process32FirstW.restype = wintypes.BOOL
    kernel32.Process32NextW.argtypes = [ctypes.c_void_p, ctypes.POINTER(PROCESSENTRY32W)]
    kernel32.Process32NextW.restype = wintypes.BOOL
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = wintypes.BOOL
    psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

    def process_table():
        snap = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
        if not snap or snap == INVALID_HANDLE_VALUE:
            return {}
        rows = {}
        try:
            entry = PROCESSENTRY32W()
            entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
            ok = kernel32.Process32FirstW(snap, ctypes.byref(entry))
            while ok:
                rows[int(entry.th32ProcessID)] = int(entry.th32ParentProcessID)
                ok = kernel32.Process32NextW(snap, ctypes.byref(entry))
        finally:
            kernel32.CloseHandle(snap)
        return rows

    def process_memory(pid: int):
        handle = kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, int(pid)
        )
        if not handle:
            return None
        try:
            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            if not psapi.GetProcessMemoryInfo(
                    handle, ctypes.byref(counters), counters.cb):
                return None
            return {
                "working_set": int(counters.WorkingSetSize),
                "peak_working_set": int(counters.PeakWorkingSetSize),
                "pagefile": int(counters.PagefileUsage),
                "peak_pagefile": int(counters.PeakPagefileUsage),
            }
        finally:
            kernel32.CloseHandle(handle)

    def tree_pids(root_pid: int):
        table = process_table()
        children = {}
        for pid, ppid in table.items():
            children.setdefault(ppid, []).append(pid)
        result = []
        stack = [int(root_pid)]
        while stack:
            pid = stack.pop()
            if pid in table:
                result.append(pid)
            stack.extend(children.get(pid, ()))
        return result

    def tree_memory(root_pid: int):
        total_ws = total_peak = total_page = total_peak_page = 0
        count = 0
        for pid in tree_pids(root_pid):
            mem = process_memory(pid)
            if not mem:
                continue
            count += 1
            total_ws += mem["working_set"]
            total_peak += mem["peak_working_set"]
            total_page += mem["pagefile"]
            total_peak_page += mem["peak_pagefile"]
        return {
            "processes": count,
            "working_set": total_ws,
            "sum_process_peak_ws": total_peak,
            "pagefile": total_page,
            "sum_process_peak_pagefile": total_peak_page,
        }

else:
    def tree_memory(root_pid: int):
        """Linux RSS snapshot, in bytes. Windows pagefile counters have no direct equivalent."""
        if not sys.platform.startswith("linux"):
            raise NotImplementedError("process sampling requires Windows or Linux procfs")
        pending = [int(root_pid)]
        visited = set()
        resident = high = processes = 0
        while pending:
            pid = pending.pop()
            if pid in visited:
                continue
            visited.add(pid)
            proc = Path("/proc") / str(pid)
            try:
                fields = (proc / "status").read_bytes().splitlines()
                for path in (proc / "task").glob("*/children"):
                    pending.extend(map(int, path.read_bytes().split()))
            except (FileNotFoundError, ProcessLookupError):
                # A child may exit between the two samples.
                continue
            values = {line.split()[0]: int(line.split()[1]) * 1024 for line in fields
                      if line.startswith((b"VmRSS:", b"VmHWM:"))}
            resident += values.get(b"VmRSS:", 0)
            high += values.get(b"VmHWM:", 0)
            processes += 1
        return {"processes": processes, "working_set": resident, "sum_process_peak_ws": high,
                "pagefile": None, "sum_process_peak_pagefile": None}


def make_synthetic_rows():
    """Independent self-authored probe; no dev/blind/private material."""
    return [
        {"turns": [
            {"speaker": "A", "text": "傍晚值班的阿姨把三把湿雨伞靠在了走廊墙边。"},
            {"speaker": "B", "text": "她随后把窗台上的旧毛巾也收进了筐里。"},
        ]},
        {"turns": [
            {"speaker": "A", "text": "小唐把蓝色钥匙放进抽屉，顺手关上了台灯。"},
            {"speaker": "B", "text": "他说明天早上再检查一遍门锁。"},
        ]},
        {"turns": [
            {"speaker": "A", "text": "嗯。"},
        ]},
        {"turns": [
            {"speaker": "A", "text": "😀周末的社区菜园里，几位邻居把新到的花苗分成三排，又把浇水用的旧水桶搬到树荫下面，准备傍晚一起补种。"},
            {"speaker": "B", "text": "这样安排挺好的。"},
        ]},
    ]


def unique_texts(rows):
    out = []
    for row in rows:
        for turn in row["turns"]:
            text = turn["text"]
            if text not in out:
                out.append(text)
    return out


def run_cold(script: Path, input_path: Path, output_path: Path):
    env = os.environ.copy()
    env.update({
        "PYTHONUTF8": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "QQ_BRIDGE_TEST_LIVE": "0",
    })
    cmd = [sys.executable, "-B", "-X", "utf8", str(script),
           "--input", str(input_path), "--output", str(output_path)]
    started = time.perf_counter()
    proc = subprocess.Popen(
        cmd, cwd=str(ROOT), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    sampled_peak_ws = 0
    sampled_peak_page = 0
    sampled_peak_procs = 0
    while proc.poll() is None:
        if proc.pid and os.name == "nt":
            mem = tree_memory(proc.pid)
            sampled_peak_ws = max(sampled_peak_ws, mem["working_set"])
            sampled_peak_page = max(sampled_peak_page, mem["pagefile"])
            sampled_peak_procs = max(sampled_peak_procs, mem["processes"])
        time.sleep(0.015)
    stdout, stderr = proc.communicate()
    elapsed = time.perf_counter() - started
    if proc.returncode != 0:
        raise RuntimeError(
            f"cold run failed exit={proc.returncode}: {stderr[-500:]}"
        )
    return {
        "elapsed_seconds": elapsed,
        "sampled_peak_tree_ws_bytes": sampled_peak_ws,
        "sampled_peak_tree_pagefile_bytes": sampled_peak_page,
        "max_processes_in_tree": sampled_peak_procs,
        "output_sha256": sha256_file(output_path),
        "output_bytes": output_path.stat().st_size,
    }


def summary(values):
    return {
        "n": len(values),
        "min": min(values),
        "median": statistics.median(values),
        "max": max(values),
        "p95": sorted(values)[min(len(values) - 1, int(round(0.95 * (len(values) - 1))))],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.out_dir is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out_dir = BENCH_ROOT / f"run-{stamp}"
    else:
        out_dir = args.out_dir.resolve()
    if BENCH_ROOT.resolve() not in out_dir.parents:
        raise ValueError("--out-dir must stay below HEART-R7-S85-Local/tmp/bench")
    if out_dir.exists():
        raise FileExistsError(out_dir)
    out_dir.mkdir(parents=True)
    BENCH_ROOT.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "tmp"
    tmp.mkdir()
    os.environ["TMP"] = os.environ["TEMP"] = os.environ["TMPDIR"] = str(tmp)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["QQ_BRIDGE_TEST_LIVE"] = "0"

    rows = make_synthetic_rows()
    input_path = out_dir / "synthetic.input.jsonl"
    input_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":"))
                  for r in rows) + "\n",
        encoding="utf-8",
    )
    texts = unique_texts(rows)

    # Cold process runs of the real CLI entry (each fresh process).
    cold_runs = []
    for i in range(3):
        cold_runs.append(run_cold(
            LAB / "predict85.py", input_path, out_dir / f"cold-{i + 1}.jsonl"
        ))
    cold_hashes = {r["output_sha256"] for r in cold_runs}
    if len(cold_hashes) != 1:
        raise RuntimeError("cold runs were not deterministic")

    # In-process breakdown and warm feature-cache timing.
    started = time.perf_counter()
    sys.path.insert(0, str(LAB))
    import predict85 as P
    import_time = time.perf_counter() - started

    started = time.perf_counter()
    model = P.load_frozen_model()
    model_load = time.perf_counter() - started

    started = time.perf_counter()
    store = P.FeatureStore()
    cache_load = time.perf_counter() - started
    hits_before = sum(1 for t in texts if P.text_key(t) in store.features)
    cache_feature_count = len(store.features)

    started = time.perf_counter()
    store.ensure(texts)
    encode_seconds = time.perf_counter() - started
    hits_after = sum(1 for t in texts if P.text_key(t) in store.features)

    # Verify warm path reproduces the CLI output exactly.
    warm_rows = [P.predict_dialogue(r["turns"], store, model) for r in rows]
    warm_json = "\n".join(
        json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in warm_rows
    ) + "\n"
    warm_hash = hashlib.sha256(warm_json.encode("utf-8")).hexdigest()
    if warm_hash != next(iter(cold_hashes)):
        raise RuntimeError("in-process warm output differs from CLI output")

    # Warm loop: model, feature store and in-memory features already resident.
    for _ in range(5):
        for r in rows:
            P.predict_dialogue(r["turns"], store, model)
    batch_ms = []
    single_ms = []
    for _ in range(30):
        t0 = time.perf_counter()
        for r in rows:
            P.predict_dialogue(r["turns"], store, model)
        batch_ms.append(1000.0 * (time.perf_counter() - t0))
        t0 = time.perf_counter()
        P.predict_dialogue(rows[0]["turns"], store, model)
        single_ms.append(1000.0 * (time.perf_counter() - t0))

    own_mem = process_memory(os.getpid()) if os.name == "nt" else None
    cache = {
        "path": "HEART-R7-S84-Local/tmp/s84-semantic-run/encode/features.npz",
        "exists": S84_CACHE.is_file(),
        "bytes": S84_CACHE.stat().st_size if S84_CACHE.is_file() else 0,
        "sha256": sha256_file(S84_CACHE) if S84_CACHE.is_file() else None,
        "features_loaded_in_memory": cache_feature_count,
        "synthetic_unique_texts": len(texts),
        "synthetic_cache_hits_before_child": hits_before,
        "synthetic_cache_hits_after_child": hits_after,
        "child_encode_seconds": encode_seconds,
    }
    result = {
        "scope": "synthetic self-authored probe; local offline CPU; no dev/blind/private data",
        "python": sys.version.split()[0],
        "rows": len(rows),
        "unique_texts": len(texts),
        "cold_cli_runs": cold_runs,
        "cold_wall_seconds": summary([r["elapsed_seconds"] for r in cold_runs]),
        "in_process": {
            "import_seconds": import_time,
            "frozen_model_load_seconds": model_load,
            "feature_cache_load_seconds": cache_load,
            "store_ensure_child_seconds": encode_seconds,
            "warm_all_rows_ms": summary(batch_ms),
            "warm_single_dialogue_ms": summary(single_ms),
            "parent_memory_after_warm": own_mem,
            "matches_cold_outputs": True,
        },
        "cache_dependency": cache,
        "output_sha256": next(iter(cold_hashes)),
    }
    (out_dir / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
