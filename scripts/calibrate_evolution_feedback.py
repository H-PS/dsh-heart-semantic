"""Four declared-history controls against the existing feedback and evolution APIs."""
from hashlib import sha256
import json

from s90_lanes.feedback import FeedbackSession
from s90_lanes.personality_evolution import PersonalityEvolution
from scripts.replay_feedback102 import SCOPE, message, delivery, comment, claim, record

DAY = 86400
NOW = DAY+100
REVIEWER = "reviewer"
BASE = dict(scope=SCOPE["scope"], actor=SCOPE["agent"], audience=SCOPE["audience"],
            reviewer=REVIEWER, initial_traits=dict(tone="plain", length="normal"))
CASES = ("independent", "late", "thread", "invalid")
MARKS = {"occasion", "trait", "value", "left", "right"}


def batch(first, offset, context, *, parent=None, value="warm", trait="tone"):
    options = {} if parent is None else dict(reply=parent)
    reply = message(first, f"reply-{first}", text="🎐慢慢说。", **options)
    feedback = comment(first+5, first, text="喜欢这样说。")
    assessment = claim(first+6, first, assessment="approve", start=2, end=5, quote="慢慢说",
                       source_start=0, source_end=2, source_quote="喜欢")
    rows = [reply, *delivery(reply), feedback, assessment]
    for r in rows:
        r["at_utc"] += offset
        if "expires_utc" in r:
            r["expires_utc"] = 30*DAY
    rows[4].update(occasion=context, trait=trait, value=value, left=2, right=5)
    return rows


def example(name):
    first = batch(1, 0, "home")
    second = batch(8, 0 if name == "late" else DAY, "work", parent=6 if name == "thread" else None)
    second[-1]["at_utc"] = DAY+14
    tail = [record(15, "invalidate", receipt=5, evidence="invalidate-5", at_utc=DAY+15)]
    return first + second + (tail if name == "invalid" else [])


def feedback(rows, now=NOW):
    plain = [{k: v for k, v in r.items() if k not in MARKS} for r in rows]
    return FeedbackSession(**SCOPE).project(plain, through=len(plain), now_utc=now)


def declared(rows, names, *, original=False):
    result = []
    for n in names:
        assertion = rows[n-1]
        label = rows[assertion["display"]-1]
        source = rows[assertion["source"]-1]
        result.append(dict(scope=label["scope"], actor=label["agent"], audience=label["audience"],
                           id=f"e{n}", context=label["occasion"], trait=label["trait"], value=label["value"],
                           at_utc=source["at_utc"] if original else assertion["at_utc"],
                           status="confirmed", source_kind="feedback", source_id=f"s{n}",
                           expires_utc=assertion["expires_utc"]))
    return result


def baseline(rows):
    names = [r["seq"] for r in rows if r["action"] == "feedback"]
    book = PersonalityEvolution(**BASE)
    candidates = book.propose(declared(rows, names), audience=SCOPE["audience"], now_utc=NOW)["candidates"]
    return len(candidates)


def calibrate():
    result = {}
    for name in CASES:
        rows = example(name)
        observed = feedback(rows)["feedback"]
        data = json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
        result[name] = dict(parent=baseline(rows), active=[item["claim"] for item in observed],
                            input_sha256=sha256(data).hexdigest())
    return result


if __name__ == "__main__":
    results = calibrate()
    for key, row in results.items():
        print(key, row["parent"], row["active"], row["input_sha256"][:12])
