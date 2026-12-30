"""Synthetic local-adapter replay for Gateway item 18."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from time import process_time_ns

from s90_lanes.gateway import Gateway, ProviderResult, ProviderSpec


def digest(text):
    return sha256(text.encode()).hexdigest()


def boundaries():
    """Correlate interrupted and invalid replies with the original request."""
    def primary(request):
        op = request["operation"]
        if op == "interrupt":
            raise KeyboardInterrupt
        if op == "overrun":
            return ProviderResult("completed", 6, True, 7)
        if op == "missing":
            return None
        return ProviderResult("failed", 1, False)

    gateway = Gateway()
    gateway.register(ProviderSpec("primary", 1, 20, 200), primary)
    gateway.register(ProviderSpec("other", 1, 20, 200),
                     lambda request: ProviderResult("completed", 2, True, 1))
    cases = {}
    for op in ("overrun", "missing", "interrupt", "unpriced"):
        request = dict(operation=op, scope="thread", input_digest=digest(op),
                       requested_units=5, providers=("primary", "other"))
        try:
            first = gateway.submit(**request)
        except KeyboardInterrupt:
            if op != "interrupt":
                raise
            first = gateway.submit(**request)
        assert not gateway.cancel(op)
        assert first == gateway.submit(**request)
        assert first["calls"] == 1 and first["cost_units"] is None
        assert first["status"] == ("failed" if op == "unpriced" else "unknown")
        cases[op] = {key: first[key] for key in ("status", "calls", "cost_status", "used_units")}
    assert gateway.usage()["primary"] == dict(calls=4, units=21)
    assert gateway.usage()["other"]["calls"] == 0
    return dict(cases=cases, usage=gateway.usage())


def run(*, benchmark=False):
    calls = []
    gateway = Gateway()

    def primary(request):
        calls.append(("primary", request["operation"]))
        if request["operation"] == "fallback":
            return ProviderResult("failed", 1, True, 1, "temporary")
        if request["operation"] == "unknown":
            return ProviderResult("unknown", 1, False, None, "lost receipt")
        return ProviderResult("completed", 2, True, 2, "ok")

    def secondary(request):
        calls.append(("secondary", request["operation"]))
        return ProviderResult("completed", 2, True, 3, "ok")

    gateway.register(ProviderSpec("primary", 1, 20, 200), primary)
    gateway.register(ProviderSpec("secondary", 1, 20, 200), secondary)

    success = gateway.submit(operation="success", scope="thread", input_digest=digest("success"),
                             requested_units=5, providers=("primary",))
    again = gateway.submit(operation="success", scope="thread", input_digest=digest("success"),
                           requested_units=5, providers=("primary",))
    assert success == again and success["status"] == "completed"
    degraded = gateway.submit(operation="fallback", scope="thread", input_digest=digest("fallback"),
                              requested_units=5, providers=("primary", "secondary"))
    assert degraded["status"] == "degraded" and degraded["calls"] == 2
    unknown = gateway.submit(operation="unknown", scope="thread", input_digest=digest("unknown"),
                             requested_units=5, providers=("primary", "secondary"))
    assert unknown["status"] == "unknown" and unknown["cost_units"] is None
    assert calls.count(("secondary", "unknown")) == 0

    gateway.cancel("cancelled")
    cancelled = gateway.submit(operation="cancelled", scope="thread", input_digest=digest("cancelled"),
                               requested_units=5, providers=("primary",))
    assert cancelled["status"] == "cancelled" and cancelled["calls"] == 0

    report = dict(schema="s90.gateway18.v1", host="NOT_RUN", blind="NOT_RUN",
                  external_calls=0, local_adapter_calls=len(calls),
                  statuses={"success": success["status"], "fallback": degraded["status"],
                            "unknown": unknown["status"], "cancelled": cancelled["status"]},
                  idempotent=True, unknown_cost=unknown["cost_status"])
    if benchmark:
        samples = []
        for i in range(100):
            local = Gateway()
            local.register(ProviderSpec("primary", 1, 2, 20),
                           lambda request: ProviderResult("completed", 1, True, 1))
            start = process_time_ns()
            local.submit(operation=f"bench-{i}", scope="thread", input_digest=digest(str(i)),
                         requested_units=1, providers=("primary",))
            samples.append((process_time_ns() - start) / 1e6)
        ordered = sorted(samples)
        report["cost"] = {"samples": len(samples),
                          "cpu_ms_p50_p95_p99": [round(ordered[int(p * len(ordered)) - 1], 4)
                                                  for p in (.5, .95, .99)]}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--boundaries", action="store_true")
    args = parser.parse_args()
    report = run(benchmark=args.benchmark)
    if args.boundaries:
        report["boundaries"] = boundaries()
        report["local_adapter_calls"] += report["boundaries"]["usage"]["primary"]["calls"]
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))
