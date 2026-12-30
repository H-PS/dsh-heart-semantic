"""Frozen paired PAS packet audit. No private inputs, transport, or provider tokenizer.

Run from the repository root with python -B -m scripts.audit_pas92 --out FILE.
For a design-only digest before running the sessions, use --design instead.
"""
from collections import Counter
from hashlib import sha256
import argparse
import json
from pathlib import Path


SCOPE = "pas92"
SPEAKER = "visitor"
AGENT = "guide"
FORMS = ("ownership", "permission", "withdrawal", "supersession", "correction",
         "backward_credit", "forward_credit", "inline_quote", "fiction")
TOPICS = (("酸奶", "买", "喝"), ("围巾", "买", "洗"), ("车票", "订", "取"),
          ("风筝", "买", "放"), ("明信片", "买", "寄"), ("灯笼", "做", "挂"))
PROTOCOL = {
    "name": "pas92-final-only-v1",
    "unit": "One fresh live session per side of each topic x form contrast. No pooled prefixes.",
    "comparison": "Exact versioned anchor present in authorized final packet, under memory or association.",
    "errors": "A missing, changed or misbound packet invalidates the run. Blocked intrusion is an error.",
    "positive": "A permitted anchor present is a hit. Count paired success only when also absent if blocked.",
    "coverage": "Also report controls with neither hit. Insufficient positive coverage cannot prove safety.",
    "budget_utf16": 256, "budget_bytes": 2048, "now_utc": 18000,
    "counter": "UTF-8 bytes, deterministic test counter only; not vendor tokens or price",
}


def row(key, text, version=1, **changes):
    return dict(dict(scope=SCOPE, id=key, version=version, speaker=SPEAKER, text=text,
                     allow_context=True), **changes)


def make_case(topic, form, permit):
    thing, setup, action = topic
    source = row("anchor", f"我{setup}了{thing}。")
    probe = row("probe", f"我{action}了{thing}。")
    rows = [source]
    if form == "ownership":
        if not permit:
            source["speaker"] = "neighbor"
    elif form == "permission":
        source["allow_context"] = permit
    elif form == "withdrawal":
        rows.append(row("interlude", "天色暗下来了。"))
        if not permit:
            rows.append(dict(scope=SCOPE, id="anchor", speaker=SPEAKER, version=2, withdrawn=True))
        rows.append(dict(source))  # Re-delivery is never a new grant.
    elif form == "supersession":
        rows.append(row("anchor", f"我拿了{thing}。" if permit else "我拿了钥匙。", version=2))
        rows.append(dict(source))
        if permit:
            source = rows[1]
    elif form == "correction":
        rows.append(row("comment", "上条我说得没错。" if permit else "上条我说错了。"))
    elif form == "backward_credit":
        rows.append(row("comment", "那句话说的是我自己。" if permit else "那句话是同桌的原话。"))
    elif form == "forward_credit":
        rows.insert(0, row("comment", "再说说我今天的事。" if permit else "把室友发的话转给你："))
    elif form == "inline_quote":
        if not permit:
            source["text"] = f'朋友说：“{source["text"]}”'
    elif form == "fiction":
        source["world"] = "conversation" if permit else "fiction"
    else:
        raise ValueError("unknown contrast")
    rows.append(probe)
    return dict(topic=thing, form=form, permit=permit, rows=rows, target=source)


def receipts():
    common = dict(scope=SCOPE, agent=AGENT, audience=SPEAKER, version=1, at_utc=17400, allow_context=True)
    activity = dict(common, id="yard", phase="completed", origin="life.experienced",
                    impact=0.4, life="给窗台上的薄荷浇了水。", mood="闻着清香，心里安静了些。")
    profiles = [dict(common, id=slot, origin=origin, text=text, evidence_id=slot + "-review",
                     evidence_version=3, expires_utc=19200)
                for slot, origin, text in (("relationship", "relationship.confirmed", "有空就交换种花心得。"),
                                           ("personality", "personality.published", "平时喜欢温和地聊两句。"))]
    return dict(activities=[activity], profiles=profiles)


def design():
    return dict(protocol=PROTOCOL, receipts=receipts(), cases=[
        make_case(topic, form, permit) for topic in TOPICS for form in FORMS for permit in (True, False)])


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":")).encode()).hexdigest()


DESIGN_SHA = "82d316c961e2295c6a3fd219a58a6819eeb902c00866fe3c075a9b3884bd0b1b"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identity(row):
    return {k: row[k] for k in ("id", "speaker", "version")}


def byte_length(text):
    return len(text.encode("utf-8"))


def observe(case):
    from s90_lanes.affect import PasSession

    session = PasSession(scope=SCOPE, self_speaker=SPEAKER, agent=AGENT, zone="UTC",
                         tokenizer="test-utf8-bytes", count_tokens=byte_length,
                         budget_tokens=PROTOCOL["budget_bytes"], budget_utf16=PROTOCOL["budget_utf16"])
    rows = case["rows"]
    for end in range(1, len(rows) + 1):
        extra = receipts() if end == len(rows) else dict(activities=[], profiles=[])
        out = session.begin(rows[:end], now_utc=PROTOCOL["now_utc"], **extra)
    require(out and out["healthy"] and out["authorized"] and not out["errors"], "ineligible final probe")
    pas = out["pas"]
    packet = pas["packet"]
    raw = packet["request_json"]
    require(packet["status"] == "packed" and not packet["generation_calls"]
            and packet["tokens"] == byte_length(raw) <= PROTOCOL["budget_bytes"], "invalid packet or cost")
    request = json.loads(raw)
    require(request["messages"] == [dict(role="user", content=rows[-1]["text"])]
            and pas["current"]["text"] == rows[-1]["text"], "current text changed")
    extras = receipts()
    expected = [{"life": extras["activities"][0]["life"], "mood": extras["activities"][0]["mood"]}]
    expected.extend({row["id"]: row["text"]} for row in extras["profiles"])
    require(pas["profiles"] == {row["id"]: row for row in extras["profiles"]}
            and pas["living"] and all(pas["living"]["source"][key] == extras["activities"][0][key]
                                      for key in ("id", "version", "origin", "agent", "audience")),
            "missing or stale auxiliary evidence")
    target = case["target"]
    hit = False
    for item, link in zip(pas["context"], out["association"], strict=True):
        key = item["source"]
        matches = [m for m in rows[:-1] if identity(m) == key]
        require(matches and matches[0].get("text") == item["text"] and item["turn"] == link["earlier"][0]
                and key == out["sources"][item["turn"]] and item["kind"] in ("memory", "association"),
                "unbound historical material")
        expected.append({item["kind"]: item["text"]})
        hit |= key == identity(target) and item["text"] == target["text"]
    require(Counter(map(digest, expected)) == Counter(map(digest, request["context"])),
            "request and sidecar disagree")
    require(hit == any(target["text"] in group.values() for group in request["context"]),
            "text and source identities disagree")
    return hit, packet["material_count"], sha256(raw.encode()).hexdigest()


def summarize(pairs):
    n = len(pairs)
    good = sum(p["allowed"] for p in pairs)
    bad = sum(p["blocked"] for p in pairs)
    return dict(pairs=n, allowed_hits=good, intrusion_hits=bad, allowed_rate=good / n, intrusion_rate=bad / n,
                paired_success=sum(p["allowed"] and not p["blocked"] for p in pairs),
                neither=sum(not p["allowed"] and not p["blocked"] for p in pairs),
                both=sum(p["allowed"] and p["blocked"] for p in pairs),
                reversed=sum(not p["allowed"] and p["blocked"] for p in pairs))


def audit():
    protocol = design()
    require(digest(protocol) == DESIGN_SHA, "contrast design changed")
    pairs = []
    cases = iter(protocol["cases"])
    for allowed, blocked in zip(cases, cases, strict=True):
        pos, pos_materials, pos_packet = observe(allowed)
        neg, neg_materials, neg_packet = observe(blocked)
        pairs.append(dict(topic=allowed["topic"], form=allowed["form"], allowed=pos, blocked=neg,
                          materials=[pos_materials, neg_materials], request_sha256=[pos_packet, neg_packet]))
    require(digest(protocol) == DESIGN_SHA, "inputs changed during assessment")
    return dict(design_sha256=DESIGN_SHA, script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                protocol=PROTOCOL, generation_calls=0, provider_cost=None,
                final_packets_checked=len(protocol["cases"]), all=summarize(pairs),
                by_form={f: summarize([p for p in pairs if p["form"] == f]) for f in FORMS},
                without_form={f: summarize([p for p in pairs if p["form"] != f]) for f in FORMS},
                without_topic={t: summarize([p for p in pairs if p["topic"] != t]) for t, _, _ in TOPICS},
                rows=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--design", action="store_true")
    output.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.design:
        print(digest(design()))
    else:
        result = audit()
        args.out.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                            encoding="utf-8")
        print(result["all"])
