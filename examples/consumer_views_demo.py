"""Run from the checkout with python -B examples/consumer_views_demo.py."""
import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from s90_lanes.integration.shadow import build_shadow


def conversation():
    return [
        dict(scope="demo", speaker="user", id="a", version=1, text="我买了茶。", allow_context=True),
        dict(scope="demo", speaker="user", id="b", version=1, text="我喜欢茶。", reply_to=["a", 1]),
        dict(scope="demo", speaker="user", id="a", version=2, text="我买了咖啡。", allow_context=True),
        dict(scope="demo", speaker="peer", id="c", version=1, text="她说“我没买茶。”"),
        dict(scope="demo", speaker="user", id="d", version=1, text=" 🎈我喜欢咖啡。\n"),
    ]


def demo(mode, budget):
    snapshot = build_shadow(conversation(), scope="demo", self_speaker="user",
                            mode=mode, budget_utf16=budget)
    views = snapshot["consumer_views"]
    return dict(
        mode=mode, selected=snapshot["selected"], healthy=snapshot["healthy"],
        errors=snapshot["errors"], sources=snapshot["sources"],
        core=[dict(predicate=e["predicate"], status=e["status"], source=e["source"])
              for e in views["core"]["events"]],
        emotion=[dict(predicate=e["predicate"], source=e["source"], status=e["status"],
                      roles=[(a["role"], a["span"]) for a in e["arguments"]
                             if a["role"] in ("theme", "experiencer")])
                 for e in views["emotion"]["events"]],
        attention=dict(pending=snapshot["pco"]["pending"],
                       proposals=len(views["attention"]["candidates"])),
        life=[e["predicate"] for e in views["life"]["events"]],
        association=snapshot["association"], pas=snapshot["pas"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("baseline", "candidate"), default="baseline")
    parser.add_argument("--budget", type=int, default=256, help="UTF-16 units for optional history")
    args = parser.parse_args()
    print(json.dumps(demo(args.mode, args.budget), ensure_ascii=False, indent=2))
