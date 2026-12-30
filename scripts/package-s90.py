"""Build and verify a complete S90 snapshot from a clean Git checkout.

Run with Python 3.10+ on Linux. The ZIP contains only tracked paths, rooted
at the checkout. Adjacent .manifest.json and .sha256 files bind the per-file
digests, commit and archive. Run sha256sum -c on the latter in its directory.
Only the newly staged archive is ever opened for verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile
from typing import NamedTuple
import unicodedata
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile, ZipInfo
import zlib


DEFAULT_OUT = Path("/workspace/HEART-S90-交付包.zip")
SOURCE_COUNT = 2125
BLOCK = 1024 * 1024
CACHE_DIRS = frozenset({
    "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".cache",
    ".hypothesis", ".tmp", "tmp", "temp",
})
TEMP_SUFFIXES = (".pyc", ".pyo", ".tmp", ".temp", ".swp", ".swo", ".bak", "~")


class Tracked(NamedTuple):
    mode: int
    oid: str
    identity: tuple[int, ...]


def _git(root, *args):
    return subprocess.check_output(
        ["git", "--no-optional-locks", "-c", "core.fsmonitor=false", *args], cwd=root,
        stderr=subprocess.DEVNULL,
    ).decode("utf-8")


def _check_path(name):
    parts = name.split("/")
    if (any(part in ("", ".", "..") or part.casefold() == ".git" or part.endswith((".", " "))
            for part in parts)
            or any(ord(char) < 32 or char in '\\:*?"<>|\x7f' for char in name)):
        raise ValueError("unsafe snapshot path")


def _temporary(name):
    *parents, leaf = name.split("/")
    return (any(part in CACHE_DIRS for part in parents)
            or leaf in {".DS_Store", "Thumbs.db", ".coverage"}
            or leaf.endswith(TEMP_SUFFIXES))


def _identity(info):
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("links and non-regular files are not allowed")
    return (info.st_dev, info.st_ino, info.st_mode, info.st_ctime_ns, info.st_mtime_ns, info.st_size)


def _worktree(root, parent):
    with os.scandir(parent) as entries:
        for entry in entries:
            info = entry.stat(follow_symlinks=False)
            if stat.S_ISLNK(info.st_mode):
                raise ValueError("symlink in worktree")
            if parent == root and entry.name == ".git":
                continue
            if entry.name.casefold() == ".git":
                raise ValueError("nested Git metadata in worktree")
            path = Path(entry.path)
            if stat.S_ISDIR(info.st_mode):
                yield from _worktree(root, path)
            else:
                yield path.relative_to(root).as_posix(), _identity(info)


def _snapshot(root):
    if ((root / ".git").is_symlink()
            or Path(_git(root, "rev-parse", "--show-toplevel").rstrip("\n")) != root):
        raise ValueError("root must be a Git worktree root")
    commit = _git(root, "rev-parse", "--verify", "HEAD").strip()
    tracked = {}
    portable = set()
    for record in _git(root, "ls-files", "--stage", "-z").split("\0"):
        if not record:
            continue
        meta, name = record.split("\t", 1)
        mode, oid, stage = meta.split()
        _check_path(name)
        key = unicodedata.normalize("NFC", name).casefold()
        if key in portable or _temporary(name) or key.endswith(".zip"):
            raise ValueError("conflicting or excluded tracked path; refusing an incomplete snapshot")
        if mode not in {"100644", "100755"} or stage != "0":
            raise ValueError("tracked link, submodule or unmerged entry")
        portable.add(key)
        tracked[name] = (int(mode, 8), oid)

    files = {}
    for name, identity in _worktree(root, root):
        if _temporary(name):
            continue
        if name not in tracked:
            raise ValueError("unexpected untracked or ignored file in worktree")
        files[name] = Tracked(*tracked[name], identity)
    if files.keys() != tracked.keys():
        raise ValueError("missing tracked file")
    if _git(root, "status", "--porcelain=v1", "--untracked-files=no", "--ignore-submodules=none", "-z"):
        raise ValueError("tracked worktree and index must match HEAD")
    count = sum(name.startswith("source/") for name in files)
    if count != SOURCE_COUNT:
        raise ValueError(f"expected {SOURCE_COUNT} tracked source files, found {count}")
    return commit, dict(sorted(files.items()))


def _open_file(path, flags):
    return os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK)


def _matches_normalized_blob(name, payload, oid):
    """Allow only the restored component checkout's CRLF expansion, never other edits."""
    if not name.startswith("source/") or b"\0" in payload or b"\r\n" not in payload:
        return False
    normalized = payload.replace(b"\r\n", b"\n")
    digest = hashlib.new("sha1" if len(oid) == 40 else "sha256")
    digest.update(f"blob {len(normalized)}\0".encode("ascii"))
    digest.update(normalized)
    return digest.hexdigest() == oid


def _write_archive(root, target, files):
    records = []
    with ZipFile(target, "x", compression=ZIP_DEFLATED) as archive:
        for name, tracked in files.items():
            entry = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = tracked.mode << 16
            entry.compress_type = ZIP_DEFLATED
            entry.file_size = tracked.identity[-1]
            digest = hashlib.sha256()
            blob = hashlib.new("sha1" if len(tracked.oid) == 40 else "sha256")
            blob.update(f"blob {entry.file_size}\0".encode("ascii"))
            with open(root / name, "rb", opener=_open_file) as source:
                if _identity(os.fstat(source.fileno())) != tracked.identity:
                    raise ValueError("worktree changed before archiving")
                with archive.open(entry, "w") as member:
                    while chunk := source.read(BLOCK):
                        digest.update(chunk)
                        blob.update(chunk)
                        member.write(chunk)
            comparison = "exact"
            if blob.hexdigest() != tracked.oid:
                # Only the Git comparison is normalized. The archive and its
                # manifest are always bound to the raw checkout bytes.
                if not name.startswith("source/"):
                    raise ValueError("project file differs from the tracked Git blob")
                with open(root / name, "rb", opener=_open_file) as source:
                    if _identity(os.fstat(source.fileno())) != tracked.identity:
                        raise ValueError("component changed during archiving")
                    payload = source.read()
                if (hashlib.sha256(payload).digest() != digest.digest()
                        or not _matches_normalized_blob(name, payload, tracked.oid)):
                    raise ValueError("component mismatch beyond line endings")
                comparison = "crlf_to_lf"
                del payload
            if entry.file_size != tracked.identity[-1]:
                raise ValueError("file bytes differ from the tracked Git blob")
            records.append(dict(path=name, git_comparison=comparison, mode=oct(tracked.mode)[2:], size_bytes=entry.file_size,
                                sha256=digest.hexdigest()))
    return records


def _sha256(stream):
    digest = hashlib.sha256()
    while chunk := stream.read(BLOCK):
        digest.update(chunk)
    return digest.hexdigest()


def _verify_archive(target, files, records):
    with ZipFile(target, "r") as archive:
        entries = archive.infolist()
        if ([entry.orig_filename for entry in entries] != list(files)
                or len(records) != len(files)
                or sum(entry.filename.startswith("source/") for entry in entries) != SOURCE_COUNT):
            raise ValueError("archive paths or file counts differ from the snapshot")
        for entry, record in zip(entries, records):
            tracked = files[entry.filename]
            if (entry.external_attr >> 16 != tracked.mode or entry.file_size != tracked.identity[-1]
                    or record["path"] != entry.filename or record["size_bytes"] != entry.file_size
                    or record["mode"] != oct(tracked.mode)[2:]):
                raise ValueError("archive member metadata mismatch")
            with archive.open(entry) as member:
                if _sha256(member) != record["sha256"]:
                    raise ValueError("archive member SHA-256 mismatch")


def _check_outputs(paths, replace):
    for path in paths:
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        _identity(info)
        if not replace:
            raise ValueError("snapshot output exists; use --replace to refresh it")


def package(root, out=DEFAULT_OUT, *, replace=False):
    root = Path(root).absolute()
    out = Path(out).absolute()
    if root != root.resolve() or out.parent != out.parent.resolve() or out.is_relative_to(root):
        raise ValueError("use direct paths and keep output outside the worktree")
    _check_path(out.name)
    if out.suffix != ".zip":
        raise ValueError("--out must name a .zip file")
    outputs = [out, out.with_name(out.name + ".manifest.json"), out.with_name(out.name + ".sha256")]
    _check_outputs(outputs, replace)
    commit, files = _snapshot(root)
    with tempfile.TemporaryDirectory(dir=out.parent) as temporary:
        staged = [Path(temporary) / path.name for path in outputs]
        target, manifest, sums = staged
        records = _write_archive(root, target, files)
        _verify_archive(target, files, records)
        with target.open("rb") as stream:
            outer = _sha256(stream)
        report = dict(commit=commit, file_count=len(files), source_count=SOURCE_COUNT,
                      crlf_comparisons=sum(item["git_comparison"] == "crlf_to_lf" for item in records),
                      size_bytes=sum(item["size_bytes"] for item in records),
                      archive=dict(path=out.name, size_bytes=target.stat().st_size, sha256=outer))
        metadata = (json.dumps(dict(report, files=records), ensure_ascii=False,
                               sort_keys=True, indent=2) + "\n").encode("utf-8")
        manifest.write_bytes(metadata)
        sums.write_text(f"{outer}  {out.name}\n{hashlib.sha256(metadata).hexdigest()}  {manifest.name}\n"
                        f"# commit {commit}\n", encoding="utf-8", newline="\n")
        if _snapshot(root) != (commit, files):
            raise ValueError("HEAD, index or worktree changed during packaging")
        _check_outputs(outputs, replace)
        for source, destination in zip(staged, outputs):
            os.replace(source, destination)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="ZIP path in an existing directory")
    parser.add_argument("--replace", action="store_true", help="replace previous regular outputs after validation")
    args = parser.parse_args(argv)
    try:
        result = package(args.root, args.out, replace=args.replace)
    except (ValueError, BadZipFile, zlib.error) as exc:
        parser.error(str(exc))
    except (OSError, subprocess.CalledProcessError):
        parser.error("Git or filesystem failure; check the checkout and output directory")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
