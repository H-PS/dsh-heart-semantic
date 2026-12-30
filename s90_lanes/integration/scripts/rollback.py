"""Create local checkpoints or inspect a reversible checkout of an exact tag."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess


def git(root, *args):
    result = subprocess.run(["git", *args], cwd=root, text=True, capture_output=True)
    if result.returncode:
        raise ValueError(f"git {args[0]} failed")
    return result.stdout.strip()


def _tag(root, name):
    if not name or name.startswith("-"):
        raise ValueError("invalid tag")
    ref = "refs/tags/" + name
    git(root, "check-ref-format", ref)
    return ref


def run(root, command, tag=None, execute=False):
    if command == "list-tags":
        return {"tags": git(root, "tag", "--list").splitlines()}

    head = git(root, "rev-parse", "--verify", "HEAD")
    if command == "checkpoint":
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        tag = tag or f"s90-checkpoint-{stamp}-{head[:10]}"
        _tag(root, tag)
        if git(root, "status", "--porcelain"):
            raise ValueError("checkpoint requires a clean working tree")
        git(root, "tag", "--", tag, head)
        return {"tag": tag, "commit": head}

    if command != "rollback":
        raise ValueError("unknown operation")
    ref = _tag(root, tag)
    target = git(root, "rev-parse", "--verify", ref + "^{commit}")
    branch = git(root, "branch", "--show-current")
    checkout = ["switch", "--no-overwrite-ignore", "--detach", target]
    restore = [branch] if branch else ["--detach", head]
    plan = dict(tag=tag, target=target, current=head, dry_run=not execute,
                command=["git", *checkout], restore=["git", "switch", "--no-overwrite-ignore", *restore])
    if execute:
        if git(root, "status", "--porcelain"):
            raise ValueError("rollback requires a clean working tree")
        git(root, *checkout)
        if git(root, "rev-parse", "HEAD") != target:
            raise ValueError("rollback verification failed")
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list-tags")
    sub.add_parser("checkpoint").add_argument("tag", nargs="?")
    back = sub.add_parser("rollback")
    back.add_argument("tag")
    back.add_argument("--execute", action="store_true", help="actually detach at the verified commit")
    args = parser.parse_args(argv)
    try:
        report = run(args.root, args.command, getattr(args, "tag", None), getattr(args, "execute", False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
