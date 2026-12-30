"""Deterministic Self Model contract replay. All host attestations are fixtures."""
import json
from collections import Counter
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.capability.api import Capability, CapabilityManager, Manifest
from s90_lanes.capability.runtime import Principal, Target, ToolRuntime
from s90_lanes.self_model import SelfModel, simulation_view

BINDING = dict(stream="s96", scope="private", agent="assistant", audience="owner",
               provider="editor", capability="draft", target="document")


def event(seq, kind, **fields):
    row = dict(BINDING, seq=seq, at_utc=seq, kind=kind, version=1, target_version=1)
    return dict(row, **fields)


def chain():
    return [
        event(1, "install"),
        event(2, "grant", install=1, expires_utc=8),
        event(3, "attempt", grant=2, operation="first"),
        event(4, "result", operation="first", attempt=3, issuer="runtime",
              evidence="return1", outcome="returned"),
        event(5, "verify", operation="first", attempt=3, result=4, issuer="observer",
              evidence="effect1", outcome="verified"),
    ]


def mock_run(kind):
    manifest = Manifest("editor", 1, (Capability("draft", "draft", ("text",), ("note",)),))
    manager = CapabilityManager((manifest,))
    handle, = manager.install("editor", manifest)
    runtime = ToolRuntime(manager)
    actor = Principal("assistant", "private")
    target = Target("private", "document", 1)
    runtime.publish(target)
    grant = runtime.grant(actor, target, (handle,))
    fields = {handle: {"text": "mock_input"}}
    ticket = runtime.preview(actor, grant, "first", ("note",), fields)
    read = lambda: simulation_view(runtime, actor, ticket)
    views = [read()]
    confirmation = runtime.confirm(actor, ticket, fields)
    views.append(read())
    if kind == "cancel":
        runtime.cancel(actor, ticket)
    elif kind == "lost":
        with patch("s90_lanes.capability.api._mock_call", side_effect=OSError):
            runtime.simulate(actor, confirmation, fields)
    else:
        runtime.simulate(actor, confirmation, fields)
    views.append(read())
    runtime.revoke(grant)
    views.append(read())
    manager.uninstall(handle)
    manager.install("editor", manifest)
    views.append(read())
    return views


def cases():
    for kind in ("inference", "plugin_report"):
        yield kind, [event(1, kind, evidence="note", claim="completed"),
                     event(2, "withdraw", source=1)], set()
    for outcome in ("failed", "cancelled", "partial", "unknown"):
        yield "result_" + outcome, chain()[:3] + [dict(chain()[3], outcome=outcome)], set()
    for outcome in ("failed", "partial", "unknown"):
        yield "verification_" + outcome, chain()[:4] + [dict(chain()[4], outcome=outcome)], set()
    for source in range(1, 6):
        yield f"withdraw_{source}", chain() + [event(6, "withdraw", source=source)], {5}
    for kind, fields in (("revoke", dict(grant=2)), ("remove", dict(install=1)),
                         ("install", dict(version=2, target_version=2))):
        yield kind, chain() + [event(6, kind, **fields)], {5, 6}
    yield "late", (chain()[:3] + [event(4, "install", version=2)]
                   + [dict(chain()[3], seq=5, at_utc=5),
                      dict(chain()[4], seq=6, at_utc=6, result=5)]), {6}
    yield "expire", chain() + [event(6, "plugin_report", claim="completed",
                                     evidence="report", at_utc=8)], {5, 6}


def measure():
    snapshots, counts = {}, Counter()
    for label, rows, expected in cases():
        model = SelfModel(**BINDING)
        trace = []
        for i, row in enumerate(rows, 1):
            params = dict(now_utc=row["at_utc"], through=i)
            view = model.project(rows[:i], **params)
            assert view == model.project(rows[:i], **params)
            assert view == SelfModel(**BINDING).project(rows[:i], **params)
            assert len(view["experiences"]) == int(i in expected), (label, i)
            counts["prefixes"] += 1
            counts["verified"] += len(view["experiences"])
            counts["without_completion"] += int(i not in expected)
            trace.append([view["permission"], view["operations"].get("first", {}).get("state"),
                          len(view["unverified"]), len(view["experiences"])])
        snapshots[label] = trace
    mocks = {}
    for label, status in (("cancel", "cancelled"), ("lost", "unknown"), ("success", "simulated_only")):
        views = mock_run(label)
        assert [view["status"] for view in views] == ["preview", "confirmed", status, status, status]
        assert all(not view["verified_experience"] for view in views)
        assert [view["simulated_grant"] for view in views] == [True, True, True, False, False]
        assert [view["current_plan"] for view in views] == [True, True, True, True, False]
        counts["simulation_reads"] += len(views)
        mocks[label] = [[v["status"], v["attempted"], v["current_plan"], v["simulated_grant"],
                         v["verified_experience"]] for v in views]
    duplicate = chain()[:3] + [dict(chain()[3], outcome="unknown", evidence="missing")]
    duplicate += [dict(chain()[3], seq=5, at_utc=5, outcome="returned", evidence="return2")]
    duplicate += [dict(chain()[4], seq=6, at_utc=6, outcome="unknown",
                       result=5, evidence="verify1")]
    duplicate += [dict(chain()[4], seq=7, at_utc=7, outcome="unknown",
                       result=5, evidence="verify2")]
    try:
        SelfModel(**BINDING).project(duplicate, through=len(duplicate), now_utc=7)
    except ContractError:
        counts["duplicate_verification_rejected"] += 1
    else:
        raise AssertionError("duplicate verification issuer was accepted")
    return dict(host="NOT_RUN", source="synthetic_attestations", external_calls=0,
                counts=counts, columns=["permission", "operation", "claims", "experiences"],
                traces=snapshots, mock_columns=["status", "attempted", "current_plan",
                                               "simulated_grant", "verified_experience"],
                simulations=mocks)


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2, sort_keys=True))
