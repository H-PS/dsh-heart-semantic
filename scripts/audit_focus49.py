"""Independently recount CONSUMER48 and compare first load with a live session.

Only the public focus API consumes the synthetic journals below. No private text
is recovered, and no decoder is called to reprocess a removed version.
"""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

from s90_lanes.integration import focus, shadow
from s90_lanes.integration.scripts.replay_focus47 import message, reference

REPORTS = Path(__file__).resolve().parents[1] / "reports/s90-final/v3"
HASHES = {
    "before": "1cba757d7dd38d7061b81b3793a054ed0294ba47ae2c5c421f156d61bb29e3e0",
    "after": "cdaf06f3cd0adbfc51ffc5866ce2f3bbc999a8c3a65a560ee1b001ddcab20624",
}
CONTROLS = {
    "named": "我取消咖啡。",
    "claim": "我撤回订了咖啡那句话。",
    "topic": "我说错了，咖啡是红茶。",
    "relative": "我撤回上一句。",
    "independent": "我订了鲜花。",
    "negative": "我没有取消咖啡。",
    "quoted": "他说：“我取消咖啡。”",
    "conditional": "如果取消咖啡，我会告诉你。",
}
REMOVALS = ("expiry", "withdrawal", "replacement", "eviction")


def require(condition, label):
    if not condition:
        raise ValueError(label)


def recount(arm):
    raw = (REPORTS / f"CONSUMER48-{arm}.json").read_bytes()
    require(sha256(raw).hexdigest() == HASHES[arm], "changed input snapshot")
    report = json.loads(raw)
    pairs = report["scenarios"]
    errors = Counter()
    require(len(pairs) == 24 and report["decoded"] == 48 * report["repeats"]
            and report["generated"] == 0, "unexpected cases or calls")
    for kind, size, source, stage in product(("named", "independent"), (1, 2, 45),
                                            ("journal", "recall"), ("before", "after")):
        pair = pairs[f"{kind}_{size}_{source}_{stage}"]
        require(set(pair) == {"published", "rebuilt"}, "missing phase")
        for phase, row in pair.items():
            independent = kind == "independent"
            allowed = independent or source == "recall"
            expected = dict(child_visible=allowed, child_pco=allowed,
                            child_pas=independent or (source == "recall" and phase == "rebuilt"),
                            sibling_pco=True, sibling_pas=True,
                            order_pco=independent and source == "recall")
            require(row.keys() == expected.keys() and all(type(v) is bool for v in row.values()),
                    "malformed check")
            for field in ("child_visible", "child_pco", "child_pas", "order_pco"):
                errors[phase + "_" + field] += row[field] != expected[field]
            errors[phase + "_lost_sibling"] += not (row["sibling_pco"] and row["sibling_pas"])
    require(dict(errors) == report["errors"], "incorrect stored totals")
    return dict(errors)


def intent(key, text, **fields):
    return message(key, text, allow_context=True, long_term_intent=True, **fields)


def inspect_view(session, rows, previous=None):
    root = session.begin(rows)
    require(root is not None, "expected an independent current turn")
    if previous is not None:
        require(session.snapshot(previous) is None and not session.merge(previous, [reference("child")]),
                "stale callback accepted")
    if session.claim_recall(root):
        session.merge(root, [reference("child"), reference("other")])
    require(not session.claim_recall(root), "duplicated recall")
    view = session.snapshot(root)
    require(view["healthy"] and view["authorized"] and view["selected"] == "candidate"
            and view["pas"]["current"]["text"] == rows[-1]["text"], "degradation or changed original")
    context = [entry["turn"] for entry in view["pas"]["context"]]
    require(context == [item["earlier"][0] for item in view["association"]], "PAS differs from links")
    sources = view["sources"]
    pco = {sources[i]["id"] for i in view["pco"]["intent_turns"]}
    pas = {sources[i]["id"] for i in context}
    visible = {item["id"] for item in sources if item}
    return dict(child_pco="child" in pco, child_pas="child" in pas, visible="child" in visible,
                older="older" in pco, sibling_pco="other" in pco, sibling_pas="other" in pas)


def trial(control, removal, *, warm, duplicate=False):
    now = 1
    session = focus.FocusSession(scope="room", self_speaker="A", mode="candidate", clock=lambda: now)
    rows = [intent("order", "我订了咖啡。"),
            message("control", CONTROLS[control], allow_context=True),
            intent("child", "我买了红茶。", reply_to=["control", 1]),
            intent("other", "我带了红茶。"), message("query", "我喝了红茶。")]
    if removal == "expiry":
        rows[0]["expires_at"] = 2
    if duplicate:
        rows.insert(0, intent("older", "我买了咖啡。"))
    previous = session.begin(rows) if warm else None
    if warm:
        original = session.snapshot(previous)
        require(original["healthy"] and original["selected"] == "candidate", "unhealthy first decode")
        if duplicate:
            require({0, 1} <= set(original["pco"]["intent_turns"]), "ambiguous control already acted")
        session.claim_recall(previous)
    if removal == "replacement":
        rows.append(message("order", "我订了画册。", version=2, allow_context=True))
    elif removal == "withdrawal":
        rows.append(dict(reference("order", 2), withdrawn=True))
    elif removal == "eviction":
        rows.extend(message(f"gap{i}", "嗯。") for i in range(50 - len(rows)))
    rows.append(message("next", " 🎈我喝了红茶。\n"))
    now = 2
    return inspect_view(session, rows, previous)


def restart(control, removal):
    """Read the same journal with and without the original session's publication history."""
    now = 1

    def new_session():
        return focus.FocusSession(scope="room", self_speaker="A", mode="candidate", clock=lambda: now)

    rows = [intent("order", "我订了咖啡。"),
            message("control", CONTROLS[control], allow_context=True)]
    if removal == "expiry":
        rows[1]["expires_at"] = 2
    warm = new_session()
    old = warm.snapshot(warm.begin(rows))
    require(old["healthy"] and old["selected"] == "candidate", "unhealthy publication")
    if removal == "withdrawal":
        rows.append(dict(reference("control", 2), withdrawn=True))
    elif removal == "replacement":
        rows.append(message("control", "我看了画册。", version=2, allow_context=True))
    rows.append(message("next", "我喝了咖啡。"))
    now = 2
    result = {"intent_at_publication": 0 in old["pco"]["intent_turns"]}
    for name, session in (("warm", warm), ("cold", new_session())):
        with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decode:
            root = session.begin(rows)
        require(decode.call_count == 1 and not any(t["text"] == CONTROLS[control]
                                                   for t in decode.call_args.args[0]),
                "inactive control reached the decoder")
        if session.claim_recall(root):
            session.merge(root, [reference("order")])
        view = session.snapshot(root)
        require(view["healthy"] and view["selected"] == "candidate"
                and view["pas"]["current"]["text"] == rows[-1]["text"], "invalid restart")
        result[name] = dict(order_pco=0 in view["pco"]["intent_turns"],
                            order_pas=any(item["turn"] == 0 for item in view["pas"]["context"]))
    return result


def run():
    report = {arm: recount(arm) for arm in HASHES}
    report["focus_sha256"] = sha256(Path(focus.__file__).read_bytes()).hexdigest()
    by_control = {}
    with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decode:
        for control in CONTROLS:
            pairs = {}
            for removal in REMOVALS:
                pairs[removal] = {arm: trial(control, removal, warm=arm == "warm") for arm in ("warm", "cold")}
            by_control[control] = pairs
        report["ambiguous_older_preserved"] = {
            kind: trial("named", kind, warm=True, duplicate=True)["older"] for kind in REMOVALS[:-1]}
        report["decoded"] = decode.call_count
    require(report["decoded"] == len(CONTROLS) * len(REMOVALS) * 3 + 6, "unexpected decode count")
    report["trials"] = by_control
    with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decode:
        report["lost_control"] = {
            control: {removal: restart(control, removal) for removal in REMOVALS[:-1]}
            for control in CONTROLS}
        report["restart_decoded"] = decode.call_count
    require(report["restart_decoded"] == 9 * len(CONTROLS), "unexpected restart decode count")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
