"""Compare named revision deadlines in published and rebuilt FocusSession snapshots."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from s90_lanes.integration import focus, shadow
from s90_lanes.integration.scripts.replay_focus47 import message, reference


def journal(named, depth, *, expires):
    """Depth counts reply edges after the control. Maximum depth 46 fits 50 rows."""
    order = message("order", "我订了咖啡。", allow_context=True, long_term_intent=True)
    if expires:
        order["expires_at"] = 2
    rows = [order, message("control", "我取消咖啡。" if named else "我订了鲜花。", allow_context=True)]
    for index in range(depth - 1):
        rows.append(message(str(index), "嗯。", reply_to=[rows[-1]["id"], 1], allow_context=True))
    rows += [message("child", "我买了红茶。", reply_to=[rows[-1]["id"], 1],
                     allow_context=True, long_term_intent=True),
             message("other", "我带了红茶。", allow_context=True, long_term_intent=True),
             message("current", " 🎈我喝了红茶。\n")]
    return rows


def replay(named, depth, source, stage):
    now = 1
    session = focus.FocusSession(scope="room", self_speaker="A", mode="candidate", clock=lambda: now)
    rows = journal(named, depth, expires=source == "journal")
    root = session.begin(rows)
    refs = [reference("child"), reference("other")]
    if source == "recall":
        refs += [dict(reference("order"), expires_at=2), dict(reference("order"), expires_at=10),
                 dict(reference("other", 2), expires_at=0)]

    def read():
        view = session.snapshot(root)
        if (not view["healthy"] or view["selected"] != "candidate"
                or view["pas"]["current"]["text"] != rows[-1]["text"]):
            raise RuntimeError("unexpected fallback or changed input")
        intent = view["pco"]["intent_turns"]
        context = [item["turn"] for item in view["pas"]["context"]]
        if context != [item["earlier"][0] for item in view["association"]]:
            raise RuntimeError("material does not match association")
        return dict(child_pco=depth + 1 in intent, child_pas=depth + 1 in context,
                    child_visible=view["sources"][depth + 1] is not None,
                    sibling_pco=depth + 2 in intent, sibling_pas=depth + 2 in context,
                    order_pco=0 in intent)

    if stage == "before":
        now = 2
    if not session.claim_recall(root) or not session.merge(root, refs) or session.claim_recall(root):
        raise RuntimeError("expected one recall including an independent sibling")
    if stage == "after" and not all(read()[key] for key in ("child_pco", "child_pas")):
        raise RuntimeError("missing child before deadline")
    now = 2
    published = read()
    # Audit a fresh root on the same boundary. Callback limits are root-local,
    # so only the host journal deadline must carry over.
    previous = root
    rows.append(dict(rows[-1], id="again"))
    root = session.begin(rows)
    if (session.snapshot(previous) is not None or not session.claim_recall(root)
            or not session.merge(root, [reference("child"), reference("other")])):
        raise RuntimeError("superseded root or fresh recall failed")
    return dict(published=published, rebuilt=read())


def run(repeats=3):
    cases = [(named, depth, source, stage) for named in (False, True) for depth in (1, 2, 45)
             for source in ("journal", "recall") for stage in ("before", "after")]
    scenarios, samples, errors = {}, [], Counter()
    replay(False, 1, "journal", "before")
    with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decode:
        start = perf_counter_ns()
        cpu = process_time_ns()
        for _ in range(repeats):
            for named, depth, source, stage in cases:
                then = perf_counter_ns()
                pair = replay(named, depth, source, stage)
                samples.append((perf_counter_ns() - then) / 1e6)
                name = f"{'named' if named else 'independent'}_{depth}_{source}_{stage}"
                if scenarios.setdefault(name, pair) != pair:
                    raise RuntimeError("unstable replay")
        elapsed = (perf_counter_ns() - start) / 1e9
        cpu = (process_time_ns() - cpu) / 1e6
    if decode.call_count != len(samples) * 2:
        raise RuntimeError("unexpected decode count")
    for name, pair in scenarios.items():
        named = name.startswith("named_")
        journal_expired = "_journal_" in name
        for phase, result in pair.items():
            hidden = named and journal_expired
            errors[phase + "_child_pco"] += result["child_pco"] == hidden
            errors[phase + "_child_visible"] += result["child_visible"] == hidden
            errors[phase + "_child_pas"] += result["child_pas"] == (hidden or named and phase == "published")
            errors[phase + "_order_pco"] += result["order_pco"] == (named or journal_expired)
            errors[phase + "_lost_sibling"] += not (result["sibling_pco"] and result["sibling_pas"])
    samples.sort()
    return dict(scenarios=scenarios, errors=errors, repeats=repeats, decoded=decode.call_count, generated=0,
                peak_kib=getrusage(RUSAGE_SELF).ru_maxrss, cpu_ms=round(cpu, 3),
                pairs_per_s=round(len(samples) / elapsed, 2),
                wall_ms={f"p{q}": round(samples[(q * len(samples)-1)//100], 3) for q in (50, 95, 99)},
                sha256={Path(path).name: sha256(Path(path).read_bytes()).hexdigest()
                        for path in (focus.__file__, __file__)})


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
