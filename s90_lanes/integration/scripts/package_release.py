"""Build a reproducible, Git-tracked S90 semantic bundle with SHA-256 sidecars."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

BUNDLE = "s90-engine.zip"
MANIFEST = "manifest.json"
SUMS = "SHA256SUMS.txt"
# Deliberately narrow the distribution to the runnable semantic subsystem.
INCLUDE = (
    "s90_lanes", "s90_integrated", "baselines/__init__.py",
    *(f"baselines/s89_b/{p}" for p in ("__init__.py", "engine.py", "ranker.py", "lattice.py",
                                      "memory.py", "scope.py", "lexicon.txt", "models/B.json")),
    "fixtures/s90_stage0_input.jsonl", "fixtures/s90_stage0_gold.jsonl",
    "docs/API-CONTRACT.md", "docs/LANE-CONTRACTS.md", "docs/LANE-integration.md",
)
EXCLUDE = {"source", ".git", "__pycache__", ".venv", "dist", "data", "holdout", "logs"}


def _git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, stderr=subprocess.DEVNULL).decode("utf-8")


def _files(root):
    if Path(_git(root, "rev-parse", "--show-toplevel").strip()).resolve() != root:
        raise ValueError("--root must be a Git worktree root")
    if _git(root, "status", "--porcelain", "--untracked-files=no", "--", *INCLUDE):
        raise ValueError("release roots must match HEAD")
    files = []
    for name in sorted(_git(root, "ls-files", "-z", "--", *INCLUDE).split("\0")):
        if not name:
            continue
        path = Path(name)
        if any(p.casefold() in EXCLUDE or p.startswith(".") for p in path.parts):
            continue
        if path.name.upper().startswith(("LICENSE", "NOTICE", "COPYING")):
            continue
        if path.parts[0] == "s90_lanes" and path.suffix != ".py" and "models" not in path.parts:
            continue
        if path.suffix.lower() not in {".py", ".json", ".jsonl", ".txt", ".md"}:
            continue
        if any(c in name for c in "\n\r\\") or path.is_absolute() or ".." in path.parts:
            raise ValueError("unsafe archive name")
        file = root / path
        if file.resolve() != file or not file.is_file():
            raise ValueError("missing file or symlink in release")
        files.append(name)
    if not files:
        raise ValueError("no tracked S90 release files")
    return files


class _HashWriter:
    """Non-seekable sink hashes the exact ZIP stream, including its directory."""
    def __init__(self, stream):
        self.stream = stream
        self.digest = sha256()
        self.size = 0

    def write(self, chunk):
        written = self.stream.write(chunk)
        self.digest.update(chunk)
        self.size += written
        return written

    def flush(self):
        self.stream.flush()


def _archive(root, names, stream):
    sink = _HashWriter(stream)
    entries = []
    with ZipFile(sink, "w", compression=ZIP_DEFLATED) as archive:
        for name in names:
            entry = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            entry.compress_type = ZIP_DEFLATED
            digest = sha256()
            with (root / name).open("rb") as source, archive.open(entry, "w") as target:
                while chunk := source.read(1024 * 1024):
                    digest.update(chunk)
                    target.write(chunk)
            entries.append(dict(path=name, size_bytes=entry.file_size, sha256=digest.hexdigest()))
    return entries, dict(path=BUNDLE, size_bytes=sink.size, sha256=sink.digest.hexdigest())


def package(root, out, *, dry_run=False):
    root = Path(root).resolve()
    commit = _git(root, "rev-parse", "--verify", "HEAD").strip()
    tags = sorted(_git(root, "tag", "--points-at", commit).splitlines())
    files = _files(root)
    summary = dict(commit=commit, tags=tags, file_count=len(files),
                   size_bytes=sum((root / f).stat().st_size for f in files))
    if dry_run:
        return dict(summary, dry_run=True, paths=files)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any((out / f).exists() or (out / f).is_symlink() for f in (BUNDLE, MANIFEST, SUMS)):
        raise ValueError("use a new output directory for each release")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        with (stage / BUNDLE).open("wb") as stream:
            entries, bundle = _archive(root, files, stream)
        if (_git(root, "rev-parse", "HEAD").strip() != commit or _files(root) != files
                or sum(e["size_bytes"] for e in entries) != summary["size_bytes"]):
            raise ValueError("release files changed while packaging")
        metadata = (json.dumps(dict(summary, files=entries, archive=bundle), ensure_ascii=False,
                               sort_keys=True, indent=2) + "\n").encode()
        (stage / MANIFEST).write_bytes(metadata)
        sums = [f"{e['sha256']}  {e['path']}\n" for e in [*entries, bundle]]
        sums.append(f"{sha256(metadata).hexdigest()}  {MANIFEST}\n")
        (stage / SUMS).write_text("".join(sums), encoding="utf-8", newline="\n")
        for name in (BUNDLE, MANIFEST, SUMS):
            (stage / name).rename(out / name)
    return dict(summary, archive=bundle)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=Path("s90_lanes/integration/dist"))
    parser.add_argument("--dry-run", action="store_true", help="list files without writing")
    args = parser.parse_args(argv)
    try:
        report = package(args.root, args.out, dry_run=args.dry_run)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
