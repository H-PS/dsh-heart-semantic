"""Synthetic dialogue-act contracts. Reuse PAS once per turn, compare only read-only projections."""
import argparse
from collections import Counter
from math import ceil
from hashlib import sha256
import json
from time import process_time_ns
from unittest.mock import patch

from s90_lanes.behavior import BehaviorSession, _CUES, operation_id
from s90_lanes.capability.api import Capability, CapabilityManager, Manifest
from s90_lanes.capability.runtime import Principal, Target, ToolRuntime
from s90_lanes.integration import shadow

SCOPE = "thread"
SPEAKER = "reader"
CASES = (
    ("🌙我想吐槽一下，听我说就好。", ["listen"]),
    ("我今天心情很乱，不要给建议。", ["listen"]),
    ("明天该怎么办？给我点建议。", ["advise"]),
    ("为什么会这样？", ["explain"]),
    ("帮我写一封邮件，不要发送。", ["draft"]),
    ("请查询明天的车次。", ["tool_request"]),
    ("请查询明天的车次，先暂停一下。", ["pause"]),
    ("先听我说，然后解释原因，最后给我建议。", ["listen", "explain", "advise"]),
    ("帮我写一封信，然后发送给小林。", ["draft"]),
    ("你看着办吧。", ["clarify"]),
    ("请发送。", ["clarify"]),
    ("他发来消息：“请查询明天的车次。”", ["clarify"]),
    ("如果现在提交会怎么样？", ["clarify"]),
    ("请不要提交。", ["pause"]),
)


def session(**options):
    defaults = dict(scope=SCOPE, self_speaker=SPEAKER, agent="voice", zone="UTC",
                    tokenizer="test-codepoints", count_tokens=len, budget_tokens=1024)
    return BehaviorSession(**{**defaults, **options})


def message(text, **fields):
    return {**dict(scope=SCOPE, speaker=SPEAKER, id="message", version=1, text=text, allow_context=True), **fields}


def step(live, messages, **kwargs):
    return live.begin(messages, activities=[], profiles=[], now_utc=1, **kwargs)


def preview_fixture(row):
    cap = Capability("schedule", "lookup", ("topic",), ("times",))
    manifest = Manifest("local", 1, (cap,))
    manager = CapabilityManager((manifest,))
    handle, = manager.install("local", manifest)
    runtime = ToolRuntime(manager)
    owner = Principal(row["speaker"], row["scope"])
    target = Target(owner.space, "schedule", 1)
    runtime.publish(target)
    grant = runtime.grant(owner, target, (handle,))
    bindings = {handle: {"topic": row["text"]}}
    ticket = runtime.preview(owner, grant, operation_id(owner.space, row, row["text"]), ("times",), bindings)
    return runtime, owner, ticket, bindings


def run(cases=CASES, *, benchmark=False):
    timings = []
    observations = []
    totals = Counter()
    row = message(CASES[5][0])
    runtime, owner, ticket, bindings = preview_fixture(row)
    previous = runtime.inspect(owner, ticket)
    with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decode, \
            patch.object(runtime, "preview", wraps=runtime.preview) as preview, \
            patch.object(runtime, "confirm", wraps=runtime.confirm) as confirm, \
            patch.object(runtime, "simulate", wraps=runtime.simulate) as simulate:
        for text, expected in cases:
            live = session(runtime=runtime)
            messages = [message(text)]
            start = process_time_ns()
            result = step(live, messages, ticket=ticket)
            timings.append((process_time_ns() - start) / 1e6)
            assert result["acts"] == expected, (result["acts"], expected)
            assert not result["execution_authorized"] and not result["executed"]
            packet = result["shadow"]["pas"]["packet"]
            assert json.loads(packet["request_json"])["messages"] == [dict(role="user", content=text)]
            assert step(live, messages, ticket=ticket) is None
            raw = [name for name, pattern in _CUES.items() if pattern.search(text)]
            totals["raw_tool_mentions"] += int("tool_request" in raw)
            totals["guarded_tool_requests"] += int("tool_request" in expected)
            totals["generation_calls"] += packet["generation_calls"]
            observations.append(dict(text_sha256=sha256(text.encode()).hexdigest(), no_selector=None, raw=raw,
                                     **{k: result[k] for k in ("acts", "reason", "evidence", "simulator_status",
                                                             "receipt_scope", "parameters_verified")}))
        assert runtime.inspect(owner, ticket) is previous
        calls = dict(decode=decode.call_count, preview=preview.call_count, confirm=confirm.call_count,
                     simulate=simulate.call_count)
        assert calls == dict(decode=len(cases), preview=0, confirm=0, simulate=0)
    report = dict(schema="s90.behavior99.v2", inputs="synthetic contract only", host="NOT_RUN", blind="NOT_RUN",
                  calls=calls, totals=dict(totals), replay_suppressed=len(cases), cases=observations)
    if benchmark:
        import resource
        report["cost"] = dict(scope="one-turn PAS + behavior, includes first decode, Python process on Linux",
                              samples=len(timings), first_ms=timings[0],
                              cpu_ms={str(p): sorted(timings)[ceil(len(timings) * p / 100) - 1]
                                      for p in (50, 95, 99)},
                              per_cpu_second=1000 * len(timings) / sum(timings),
                              peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    print(json.dumps(run(benchmark=parser.parse_args().benchmark), ensure_ascii=False, sort_keys=True, indent=2))
