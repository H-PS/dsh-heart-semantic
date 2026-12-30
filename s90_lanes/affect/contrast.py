"""Offline, synthetic PAS comparison. Run with python3 -B -m s90_lanes.affect.contrast.

The export lacks baselines.s89_b.lattice. Only in this test process, supply
predicate proposals from the bundled joint lexicon. No handcrafted events,
roles, attribution decisions, report grants or PAS snapshots. These timings
exclude the unavailable predicate model and are not full decoder timings.
"""
from contextlib import contextmanager
import json
from math import ceil
import resource
import sys
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from s90_lanes import predicate
from s90_lanes.integration import shadow
from s90_lanes.joint.api import _infer_predicate_candidates
from .test_pas import project, rows, session


def _proposals(turns):
    return [dict(span=p["predicate"], score=p["score"], kind=p["kind"],
                 evidence=["test:joint-lexicon"]) for p in _infer_predicate_candidates(turns)]


@contextmanager
def lexical_fixture():
    # The facade imports consensus.diagnostics even for supplied proposals.
    # Let it check the original markers, without importing the two unavailable
    # ranking modules. Leave no cached partially imported module after the test.
    with (patch.dict(sys.modules), patch.object(predicate, "consensus", None, create=True),
          patch.object(predicate, "competition", None, create=True),
          patch.object(predicate, "segments", None, create=True),
          patch.object(predicate.api, "predict_consensus_candidates", _proposals)):
        yield


# Independent expectations per delivery. A previous positive must never reach
# a later counter trial. A named factual memory should still be retrievable.
SCENES = {
    "switch": [("我害怕雷声。", "害怕", None), ("我喜欢雷声。", "喜欢", None),
               ("我听了雷声。", None, None)],
    "backfill": [("我买了风铃。", None, None), ("我害怕风铃。", "害怕", "我买了风铃。"),
                 ("我听了风铃。", None, "我买了风铃。")],
    "negation": [("我讨厌噪音。", "讨厌", None), ("我不讨厌噪音。", None, None),
                 ("我听了噪音。", None, None)],
    "unicode": [(" 🌧️ 我担心航班。\n", "担心", None), ("换个话题吧。", None, None)],
    "quoted": [("她说：“我担心航班。”", None, None)],
    "other": [("她害怕大风。", None, None)],
    "uncertain": [("也许我喜欢山风。", None, None)],
    "mixed": [("我喜欢云海。我害怕雷声。", None, None)],
    "past": [("我昨天害怕雷声。", None, None)],
    "cognitive": [("我记得木雕。", None, None)],
    "uncovered": [("我害怕雷声，才怪。", None, None)],
}


def _timings(samples):
    return {f"p{p}": round(sorted(samples)[ceil(p * len(samples) / 100) - 1] / 1e6, 3)
            for p in (50, 95)}


def run():
    cases, wall, cpu = [], [], []
    with lexical_fixture():
        project(session(), rows("我喜欢陶艺。"))  # Exclude one warm-up.
        with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as analyze:
            for name, scene in SCENES.items():
                trials, previous = [], set()

                def counter(raw):
                    trials.append(raw)
                    return len(raw)

                live = session(count_tokens=counter)
                journal = rows(*(text for text, _, _ in scene))
                for n, (text, expected, fact) in enumerate(scene):
                    trials.clear()
                    calls = analyze.call_count
                    start, clock = perf_counter_ns(), process_time_ns()
                    out = project(live, journal[:n + 1])
                    cpu.append(process_time_ns() - clock)
                    wall.append(perf_counter_ns() - start)
                    pas = out["pas"]
                    packet = pas["packet"]
                    if packet["status"] != "packed":
                        raise RuntimeError((name, n, packet["status"], out["errors"]))
                    request = json.loads(packet["request_json"])
                    groups = request["context"]
                    voice = [g["inner_voice"] for g in groups if "inner_voice" in g]
                    stale = previous.intersection(v for g in groups for v in g.values())
                    stale_trial = any(previous.intersection(v for g in json.loads(raw)["context"]
                                                            for v in g.values()) for raw in trials)
                    cases.append(dict(scene=name, turn=n, source=out["sources"][-1],
                                      original=text, request=request, decodes=analyze.call_count - calls,
                                      wall_ms=round(wall[-1] / 1e6, 3), cpu_ms=round(cpu[-1] / 1e6, 3),
                                      intact=request["messages"] == [dict(role="user", content=text)],
                                      expected=expected, voice=voice, affect=pas.get("affect"),
                                      stale=sorted(stale), stale_trial=stale_trial, expected_memory=fact,
                                      recalled=fact is not None and dict(memory=fact) in groups,
                                      counter_calls=len(trials), generation_calls=packet["generation_calls"],
                                      codepoints=packet["tokens"], used_utf16=pas["used_utf16"]))
                    if expected:
                        previous.add(text)
    return dict(fixture="joint lexical proposals only, no external_b or consensus inference",
                deliveries=len(cases), decodes=analyze.call_count, warmup=1,
                generation_calls=sum(c["generation_calls"] for c in cases),
                counter_calls=sum(c["counter_calls"] for c in cases),
                input_codepoints=sum(c["codepoints"] for c in cases),
                intact=sum(c["intact"] for c in cases),
                positive=sum(bool(c["expected"]) for c in cases),
                voiced=sum(bool(c["expected"] and c["voice"]) for c in cases),
                false_voice=sum(bool(not c["expected"] and c["voice"]) for c in cases),
                stale_requests=sum(bool(c["stale"]) for c in cases),
                stale_trials_by_delivery=sum(c["stale_trial"] for c in cases),
                expected_memory=sum(bool(c["expected_memory"]) for c in cases),
                recalled=sum(c["recalled"] for c in cases),
                wall_ms=_timings(wall), cpu_ms=_timings(cpu),
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, cases=cases)


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2, allow_nan=False))
