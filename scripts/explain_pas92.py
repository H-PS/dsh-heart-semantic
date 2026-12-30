"""Post-run attrition audit of the locked PAS92 controls, independent of model selection."""
from hashlib import sha256
import json
import argparse
from pathlib import Path

if __package__:
    from . import audit_pas92 as protocol
else:
    import audit_pas92 as protocol

from s90_lanes.affect import PasSession


def replay(case):
    session = PasSession(scope=protocol.SCOPE, self_speaker=protocol.SPEAKER, agent=protocol.AGENT, zone="UTC",
                         tokenizer="test-utf8-bytes", count_tokens=protocol.byte_length,
                         budget_tokens=protocol.PROTOCOL["budget_bytes"],
                         budget_utf16=protocol.PROTOCOL["budget_utf16"])
    rows = case["rows"]
    for n in range(1, len(rows)+1):
        extra = protocol.receipts() if n == len(rows) else dict(activities=[], profiles=[])
        out = session.begin(rows[:n], now_utc=protocol.PROTOCOL["now_utc"], **extra)
    sources = out["sources"]
    views = out["consumer_views"]

    def check(event, anchor):
        return sources[event["predicate"][0]] == protocol.identity(anchor)

    record = {event: {key: any(check(row, anchor) for row in items)
                      for key, anchor in (("source", case["target"]), ("probe", rows[-1]))}
              for event, items in (("core", views["core"]["events"]), ("life", views["life"]["events"]),
                                   ("personal", views["core"]["personal_evidence"]))}
    packet = out["pas"]["packet"]
    record["digest"] = sha256(packet["request_json"].encode()).hexdigest()
    record["counter_calls"] = packet["counter_calls"]
    record["bytes"] = packet["tokens"]
    return record


def explain(paired):
    locked = protocol.design()
    protocol.require(protocol.digest(locked) == paired["design_sha256"] == protocol.DESIGN_SHA,
                     "contrast design changed")
    cases = locked["cases"][::2]
    missed = []
    for case, result in zip(cases, paired["rows"], strict=True):
        protocol.require(case["permit"] and case["topic"] == result["topic"] and case["form"] == result["form"],
                         "unmatched row")
        if not result["allowed"]:
            row = replay(case)
            protocol.require(row["digest"] == result["request_sha256"][0], "packet changed")
            missed.append(dict(row, topic=case["topic"], form=case["form"]))
    return dict(missed=missed, distinct_journals={
        str(permit): len({protocol.digest(c["rows"]) for c in locked["cases"] if c["permit"] is permit})
        for permit in (True, False)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired", type=Path)
    args = parser.parse_args()
    print(json.dumps(explain(json.loads(args.paired.read_text(encoding="utf-8"))),
                     indent=2, ensure_ascii=False, sort_keys=True))
