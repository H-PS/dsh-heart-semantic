"""Public history controls. Score actual terminal decisions, not offers."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import platform
import resource
from time import perf_counter_ns, process_time_ns

from scripts import history75 as study
from scripts.audit_hist72 import inspect, roles
from scripts.audit_modal66 import latency
from s90_integrated.schema import utf16_length, validate_span

CONTROLS = Path(__file__).resolve().parents[1] / "reports/s90-final/v3/HISTORY75-controls.json"
PIN = "965eaa9c8f830b1b4b681ca95e92d3a903ed5abdb0021c183a81c6ecb1f0d849"
DYAD = frozenset(("A", "B"))
CLAIM = ("source", "source_span", "negated", "quoted", "hypothetical", "attribution", "factuality")


def corpus():
    raw = CONTROLS.read_bytes()
    if sha256(raw).hexdigest() != PIN:
        raise ValueError("history control drift")
    data = json.loads(raw)
    for n in data["lengths"]:
        for topic, (origin, question) in enumerate(data["topics"]):
            for c in data["contrasts"]:
                first = c.get("prepend", "") + c.get("origin", origin[:2]) + origin[2:]
                second = question[:-1] + "。" if c.get("statement") else question
                turns = [dict(speaker="AB"[i % 2], text="嗯。") for i in range(n - 3)]
                turns.extend([dict(speaker="A", text=first), dict(speaker="B", text=second),
                              dict(speaker=c.get("speaker", "A"), text=c["reply"])])
                yield turns, topic, c["id"], c["allow"]


def locate(turns, text):
    raw = turns[-1]["text"]
    start = raw.rindex(text)
    return (len(turns)-1, utf16_length(raw[:start]), utf16_length(raw[:start+len(text)]))


def editable(event):
    return (event.get('unresolved') is True and event.get('memory_eligible') is False
            and event.get('status') == 'unknown' and event.get('hypothetical') is False
            and not study.h.revised(event))


def observe(turns, before, after):
    """Independently check role, polarity, quote carrier and full provenance."""
    if (set(after) != {"events", "triples", "argument_candidates", "candidates"}
            or after["argument_candidates"] != before["argument_candidates"]
            or after["candidates"] != before["candidates"]):
        raise ValueError("pool or output drift")
    inspect(turns, after, after)

    def events(view, last):
        return {tuple(e["predicate"]): e for e in view["events"] if (e["predicate"][0] == len(turns)-1) == last}

    if events(before, False) != events(after, False):
        raise ValueError("earlier decision changed")
    old, new = events(before, True), events(after, True)
    carrier, answer, short = (locate(turns, s) for s in ("说", "没有", "有"))
    ready = set(old) == {carrier, short} and bool(roles(old[short])) and roles(old[short]) == roles(old[carrier])
    if new == old:
        return ready, "unchanged"
    if any(not editable(event) for side, other in ((old, new), (new, old))
           for span, event in side.items() if event != other.get(span)):
        raise ValueError("protected event changed")
    moved = answer in new and answer not in old
    folded = carrier in old and carrier not in new
    stripped = carrier in old and not folded and old[carrier] != new[carrier]
    expected = old.copy()
    if moved:
        original = expected.pop(short, None)
        replacement = new[answer]
        if (not original or roles(replacement) != roles(original)
                or any(replacement[key] != original[key] for key in CLAIM)
                or set(replacement) != {*CLAIM, 'predicate', 'arguments', 'memory_eligible', 'unresolved', 'status'}
                or any(set(arg) != {'role', 'span'} for arg in replacement['arguments'])):
            raise ValueError('unsupported boundary change')
        expected[answer] = replacement
    if stripped:
        expected[carrier] = dict(old[carrier], arguments=[])
    if folded:
        del expected[carrier]
    if expected != new or ((folded or stripped) and not ready):
        raise ValueError('unwitnessed terminal edit')
    if not folded:
        if stripped:
            return ready, 'boundary_strip' if moved else 'strip'
        return ready, 'boundary'
    if not moved:
        raise ValueError('carrier removed without an answer')
    evidence = replacement['attribution']['evidence']
    if (replacement['source'] != 'reported' or replacement['negated'] is not True
            or replacement['quoted'] is not True or evidence['quoted'] != [list(carrier)]
            or evidence['negated'] != [list(answer)]):
        raise ValueError('invalid reported answer')
    source_turn, _, end = validate_span(replacement['source_span'], turns)
    if source_turn != carrier[0] or end > carrier[1]:
        raise ValueError('invalid narrator')
    return True, 'fold'


def summarize(rows, arms):
    result = {}
    for arm in arms:
        stats = defaultdict(Counter)
        for row in rows:
            allowed = row["allow"]
            ready, action = row["observations"][arm]
            for key in ("total", str(row["length"]), row["contrast"]):
                stats[key].update({"allow" if allowed else "deny": 1,
                                   "ready_allow" if allowed else "ready_deny": int(ready), action: 1,
                                   "kept" if allowed else "wrong": int(action == "fold")})
        result[arm] = dict(stats)
    return result


def run(*, extensions=None):
    extensions = extensions or {}
    arms = (*study.ARMS, *extensions)
    if len(set(arms)) != len(arms) or set(extensions) & {'engine', 'projection', 'graph'}:
        raise ValueError("duplicate policy")
    timings = defaultdict(list)

    def timed(name, fn, *args, **kwargs):
        start, wall = process_time_ns(), perf_counter_ns()
        value = fn(*args, **kwargs)
        timings[name].append((process_time_ns()-start, perf_counter_ns()-wall, int(name == "engine")))
        return value

    study.peer73.analyze([dict(speaker="A", text="天气真好。")], dyad=DYAD)
    rows = []
    for index, (turns, topic, kind, allowed) in enumerate(corpus()):
        base = timed("engine", study.api.analyze_dialogue, turns, dict(study.peer73._CONFIG))
        study.h.check_route(base)
        if base["engine_version"] != "s90-engine/1.16.0":
            raise ValueError("unexpected engine")
        before = timed("projection", study.peer73.project, turns, base, dyad=DYAD)
        original = study.h.digest([turns, before])
        offers = timed("graph", study.graph, turns, before, DYAD)
        shift = index % len(arms)
        observations = {}
        for arm in arms[shift:] + arms[:shift]:
            if arm in extensions:
                out = timed(arm, extensions[arm], turns, before, tuple(offers), dyad=DYAD)
            else:
                out = timed(arm, study.project, turns, before, offers, arm, dyad=DYAD)
                study.audit(dict(turns=turns, gold=dict(events=[])), before, out, study.select(offers, arm), arm)
            observations[arm] = observe(turns, before, out)
            if study.h.digest([turns, before]) != original:
                raise ValueError("mutated shared input")
        rows.append(dict(length=len(turns), contrast=kind, topic=topic, allow=allowed,
                         observations=observations))
    return dict(rows=rows, results=summarize(rows, arms), controls=PIN, calls=len(rows),
                files={p.name: sha256(p.read_bytes()).hexdigest() for p in map(Path, (__file__, study.__file__))},
                timing={k: latency(v) for k, v in timings.items()}, python=platform.python_version(),
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, generative_calls=0)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, sort_keys=True, ensure_ascii=False))
