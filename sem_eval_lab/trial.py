"""Read local accepted commits into a disposable, detached sparse checkout."""
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


@dataclass(frozen=True)
class Lane:
    name: str
    repo: Path
    branch: str
    commit: str


class MergeConflict(RuntimeError):
    def __init__(self, lane, paths):
        super().__init__(f"lane {lane}: merge aborted ({len(paths)} conflicts)")
        self.lane = lane
        self.paths = paths


# Materialize only the evaluation dependencies and local lab in scratch.
_ROOTS = ("sem_eval_lab", "s90_lanes", "s90_integrated", "fixtures", "baselines/s89_b",
          "artifacts/baselines_s90", "joint88", "joint89", "link87", "mention88",
          "pred89", "attribution87")
_BUSINESS = ("s90_lanes/argument/", "s90_lanes/crossturn/", "s90_lanes/integration/",
             "s90_lanes/joint/", "s90_lanes/predicate/", "joint88/", "joint89/",
             "link87/", "mention88/", "pred89/")


def _git(tree, *args, check=True):
    # Never inherit a worktree/index override from a caller or a Git hook.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_ALLOW_PROTOCOL="file")
    result = subprocess.run(
        ["git", "-c", "core.autocrlf=false", "-c", "user.name=LaneE",
         "-c", "user.email=lane-e@local", *args],
        cwd=tree, env=env, capture_output=True, text=True)
    if check and result.returncode:
        raise RuntimeError(f"git {args[0]} failed ({result.returncode})")
    return result


def _git_path(tree, name):
    """Resolve a repository path without assuming a particular .git layout."""
    result = _git(tree, "rev-parse", "--git-path", name)
    path = Path(result.stdout.strip())
    return path if path.is_absolute() else Path(tree) / path


def _merge_head(tree):
    return _git_path(tree, "MERGE_HEAD")


def _assert_no_merge_state(tree):
    """Reject a checkout that still has an active or unmerged merge."""
    if _merge_head(tree).exists() or _git(tree, "ls-files", "-u").stdout:
        raise RuntimeError("unresolved trial merge state")


def _merge(tree, lane):
    remote = Path(lane.repo).resolve(strict=True)
    branch = "refs/heads/" + lane.branch
    if not remote.is_dir() or _git(tree, "check-ref-format", branch, check=False).returncode:
        raise ValueError("invalid local branch")
    ref = "refs/lab/" + lane.name
    _git(tree, "fetch", "-q", "--no-tags", "--no-recurse-submodules", "--no-write-fetch-head",
         "--no-auto-maintenance", "--", str(remote), branch + ":" + ref)
    if _git(tree, "merge-base", "--is-ancestor", lane.commit, ref, check=False).returncode:
        raise ValueError(f"{lane.name}: pin is not on the fetched branch")
    changed = _git(tree, "diff", "--name-only", "-z", "--no-renames", "HEAD..." + lane.commit).stdout
    if any(not (path.startswith(_BUSINESS) and path.endswith(".py"))
           for path in changed.split("\0") if path):
        raise ValueError(f"{lane.name}: changes outside semantic Python modules")

    before = _git(tree, "rev-parse", "HEAD").stdout
    result = _git(tree, "merge", "--no-ff", "--no-edit", "-q", lane.commit, check=False)
    if result.returncode:
        if not _merge_head(tree).exists():
            raise RuntimeError(f"{lane.name}: merge failed before starting")
        try:
            paths = _git(tree, "diff", "--name-only", "-z", "--diff-filter=U").stdout
        finally:
            _git(tree, "merge", "--abort")
        if (_git(tree, "rev-parse", "HEAD").stdout != before
                or _git(tree, "status", "--porcelain").stdout
                or _merge_head(tree).exists()
                or _git(tree, "ls-files", "-u").stdout):
            raise RuntimeError("incomplete merge rollback")
        if paths:
            raise MergeConflict(lane.name, paths.rstrip("\0").split("\0"))
        raise RuntimeError(f"{lane.name}: merge aborted without conflicts")


@contextmanager
def trial(repo, base, lanes):
    """Yield an isolated directory only after all requested merges succeed."""
    lanes = tuple(lanes)
    if (not re.fullmatch(r"[0-9a-f]{12}", base)
            or len({lane.name for lane in lanes}) != len(lanes)
            or any(not re.fullmatch("[ABCD]", lane.name)
                   or not re.fullmatch(r"[0-9a-f]{12}", lane.commit) for lane in lanes)):
        raise ValueError("expected distinct A-D lanes and 12-digit commit pins")
    repo = Path(repo).resolve(strict=True)
    with TemporaryDirectory(prefix="sem-eval-", dir="/tmp") as folder:
        tree = Path(folder)
        # Independent objects as well as an independent index. A live lane can
        # move or prune refs while the dev workers are reading this snapshot.
        _git(tree, "clone", "-q", "--no-checkout", "--no-local", "--", str(repo), ".")
        # joint88 and joint89 load the attribution judge dynamically by path.
        _git(tree, "sparse-checkout", "set", "--no-cone", "/event87/judgment.py",
             *(f"/{p}/" for p in _ROOTS))
        _git(tree, "checkout", "-q", "--detach", base)
        for lane in lanes:
            _merge(tree, lane)
        _assert_no_merge_state(tree)
        try:
            yield tree
        finally:
            # A predictor or caller must never leak an unfinished merge into the
            # disposable checkout. Abort it before reporting the invariant.
            if _merge_head(tree).exists():
                _git(tree, "merge", "--abort", check=False)
            _assert_no_merge_state(tree)
