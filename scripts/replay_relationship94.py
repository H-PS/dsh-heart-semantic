"""Offline relationship journal contract replay through the real shadow packet builder."""
from itertools import product
import json

from s90_integrated.schema import utf16_length
from s90_lanes.affect import PasSession
from s90_lanes.relationship import RelationshipBook


def replay(visibility, kind, stop):
    config = dict(channel="local", room="room", visibility=visibility, agent="voice", audience="user")
    book = RelationshipBook(**config)
    binding = dict(scope=book.scope, agent="voice", audience="user")
    pas = PasSession(scope=book.scope, self_speaker="user", agent="voice", zone="UTC",
                     tokenizer="test-codepoints", count_tokens=len, budget_tokens=512)
    text = "经常在周末骑车🚲" if kind == "stable_habit" else "我们是邻居"
    basis = "habit_observation" if kind == "stable_habit" else "direct_relation"
    source = dict(action="source", speaker="user", version=1, claim="topic", share=visibility,
                  basis=basis, text="🌿" + text + "。", start=2, end=2 + utf16_length(text), expires_utc=60)
    records = [dict(source, id="first", episode="one", expires_utc=5 if stop == "expiry" else 60)]
    if kind == "stable_habit":
        records.append(dict(source, id="second", episode="two"))
    review = len(records) + 1
    records.append(dict(action="confirm", supports=list(range(1, review)), expires_utc=70))
    records.append(dict(source, id="unrelated", episode="other", basis="temporary_address"))
    records.append({
        "expiry": None,
        "withdraw": dict(action="withdraw", id="first", version=2),
        "edit": dict(source, id="first", version=2, episode="one", basis="inference"),
        "revoke": dict(action="revoke", review=review),
    }[stop])
    receipts, messages, exposed = [], [], []
    for index, record in enumerate(records, 1):
        now = 5 if index == len(records) else index
        if record:
            event = dict(binding, seq=index, at_utc=now, **record)
            if not book.append(event, now_utc=now):
                raise RuntimeError("lost a fresh event")
            receipts.append(event)
        if book.append(receipts[0], now_utc=now):
            raise RuntimeError("stale redelivery took effect")
        revived = RelationshipBook(**config)
        for row in receipts:
            revived.append(row, now_utc=now)
        view = book.view(now_utc=now)
        profiles = book.host_profiles(now_utc=now)
        if revived.view(now_utc=now) != view or revived.host_profiles(now_utc=now) != profiles:
            raise RuntimeError("restart mismatch")
        messages.append(dict(scope=book.scope, id=str(index), speaker="user", version=1, text="聊聊今天吧。"))
        out = pas.begin(messages, profiles=profiles, activities=[], now_utc=now)
        packet = out["pas"]["packet"]
        request = json.loads(packet["request_json"])
        expected = review <= index < len(records)
        if (out["sources"][-1] != dict(speaker="user", id=str(index), version=1)
                or packet["generation_calls"] or packet["tokens"] != len(packet["request_json"])
                or request["messages"] != [dict(role="user", content=messages[-1]["text"])]
                or request["context"] != ([dict(relationship=text)] if expected else [])
                or out["pas"]["used_utf16"] != (utf16_length(text) if expected else 0)
                or bool(view["confirmed"]) != expected
                or expected and view["confirmed"]["kind"] != kind):
            raise RuntimeError(f"packet, source or authority mismatch at {visibility}/{kind}/{stop}/{index}")
        exposed.append(bool(request["context"]))
    return dict(visibility=visibility, kind=kind, stop=stop, exposed=exposed, profiles=len(profiles))


def run():
    cases = [replay(*args) for args in product(("private", "group"), ("confirmed_relation", "stable_habit"),
                                              ("expiry", "withdraw", "edit", "revoke"))]
    return dict(schema="relationship94.v1", input="synthetic authenticated receipt contracts",
                units="UTF-16 material; test codepoints for request", host="NOT_RUN", generation_calls=0,
                restart_checks=sum(len(case["exposed"]) for case in cases),
                reviewed_packets=sum(sum(case["exposed"]) for case in cases), cases=cases)


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, sort_keys=True, indent=2))
