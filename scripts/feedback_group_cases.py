"""Synthetic per-audience logs. Only the host can attest actual receipt ownership."""
from scripts.replay_feedback102 import SESSION, dialogue, record


def member(name):
    effects = dict(SESSION["effect_binding"], audience=name, stream="effects-" + name)
    return dict(SESSION, stream="feedback-" + name, audience=name, effect_binding=effects)


def localize(name, rows):
    binding = member(name)
    result = []
    for row in rows:
        item = dict(row, audience=name, stream=binding["stream"])
        if "self_stream" in item:
            item["self_stream"] = binding["effect_binding"]["stream"]
        for key in ("speaker", "actor"):
            if item.get(key) == SESSION["audience"]:
                item[key] = name
        for key in ("operation", "evidence", "proof_evidence", "unknown_evidence"):
            if key in item:
                item[key] = name + "/" + item[key]
        result.append(item)
    return result


def logs(effects=False, names=("left", "right")):
    return {name: localize(name, dialogue(effects)) for name in names}


def undo(name, rows):
    return localize(name, [record(len(rows)+1, "undo", actor="owner", claim=len(rows))])[0]


def counts(records):
    return {name: len(rows) for name, rows in records.items()}
