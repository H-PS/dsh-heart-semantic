"""Replay reviewed expression variants through the existing local PAS. No generated replies."""
import json

from s90_integrated.schema import utf16_length
from s90_lanes.personality import PersonalitySession

BINDING = dict(scope="local-room", agent="assistant", audience="reader",
               edition="voice", revision=3)
BASIS = "好奇，也坦诚。没有把握的地方会留白。"
STYLES = {
    ("daily", "warm", "normal"): "闲聊时语气轻松，喜欢留一点余地。",
    ("daily", "warm", "brief"): "闲聊时偶尔只接一两句，也很亲切。",
    ("daily", "plain", "normal"): "聊起日常，措辞平实自然。",
    ("daily", "plain", "brief"): "日常的事，寥寥几句也能聊得自在。",
    ("work", "plain", "normal"): "谈正事时，条理和分寸都很重要。",
    ("work", "plain", "brief"): "谈正事时，说到要紧处就够了。",
}
DEFAULTS = {("daily", "warm", "normal"), ("work", "plain", "normal")}


def publication():
    return dict(BINDING, basis=BASIS, origin="personality.published", at_utc=0,
                expires_utc=500, styles=[
                    dict(occasion=key[0], tone=key[1], length=key[2], expression=value,
                         default=key in DEFAULTS) for key, value in STYLES.items()])


def session(**options):
    args = dict(scope="local-room", agent="assistant", audience="reader", publication=publication(),
                zone="UTC", tokenizer="test-codepoints", count_tokens=len, budget_tokens=1024)
    return PersonalitySession(**dict(args, **options))


def decision(seq, action="turn", **changes):
    row = dict(BINDING, seq=seq, at_utc=seq, action=action)
    if action in ("review", "turn"):
        row.update(occasion="daily", tone=None, length=None, expires_utc=400)
    if action == "turn":
        row.update(id=str(seq), version=1)
    return dict(row, **changes)


def step(live, messages, decisions, row):
    decisions.append(row)
    if row["action"] == "turn":
        messages.append(dict(scope=row["scope"], speaker=row["audience"], id=row["id"],
                             version=row["version"], text="🌿聊聊今天吧。"))
    return live.begin(messages, decisions=decisions, through=len(decisions),
                      now_utc=row["at_utc"], activities=[])


def trace(reviewed, temporary, end):
    live, messages, decisions = session(), [], []
    commands = [decision(1)]
    if reviewed:
        commands.append(decision(2, "review", tone="plain", expires_utc=7 if end=="expiry" else 400))
    for n in range(2, 9):
        if n == 7 and reviewed and end == "revoke":
            commands.append(decision(len(commands)+1, "revoke", review=2))
        commands.append(decision(len(commands)+1, occasion="work" if n == 4 else "daily",
                                 length="brief" if temporary and n in (3, 4) else None))
    observed = []
    for row in commands:
        output = step(live, messages, decisions, row)
        if row["action"] != "turn":
            assert output is None
            continue
        n = len(messages)
        selected = output["selected"]
        pas = output["shadow"]["pas"]
        payload = json.loads(pas["packet"]["request_json"])
        assert payload["messages"] == [dict(role="user", content=messages[-1]["text"])]
        assert not pas["packet"]["generation_calls"]
        assert pas["packet"]["tokens"] == len(pas["packet"]["request_json"])
        is_live = (reviewed and n > 1 and n != 4 and
                   (end == "keep" or (end == "expiry" and n < 6) or (end == "revoke" and n < 7)))
        expected = ("work" if n == 4 else "daily", "plain" if n == 4 or is_live else "warm",
                    "brief" if temporary and n in (3, 4) else "normal")
        assert tuple(selected[k] for k in ("occasion", "tone", "length")) == expected
        text = BASIS + "\n" + STYLES[expected]
        assert payload["context"] == [dict(personality=text)]
        assert pas["used_utf16"] == utf16_length(text)
        assert selected["sources"]["tone"] == (2 if is_live else "edition")
        assert selected["sources"]["length"] == ("turn" if expected[-1]=="brief" else "edition")
        assert live.begin(messages, decisions=decisions, through=len(decisions),
                          now_utc=row["at_utc"], activities=[]) is None
        observed.append(dict(axes=expected, sources=selected["sources"], utf16=pas["used_utf16"]))
    return observed


def run():
    traces = {}
    for reviewed, end in ((False, "absent"), (True, "keep"), (True, "expiry"), (True, "revoke")):
        stable = trace(reviewed, False, end)
        local = trace(reviewed, True, end)
        assert [i for i, (a, b) in enumerate(zip(stable, local, strict=True), 1) if a != b] == [3, 4]
        traces[end] = dict(stable=stable, with_turn_request=local)
    return dict(schema="personality98.v1", host="NOT_RUN", model_blind="NOT_RUN",
                inputs="synthetic host contract", generation_calls=0, packets=64,
                units="UTF-16 material, test codepoints on entire packet", comparisons=traces)


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2, sort_keys=True))
