"""Isolated synthetic receipt routing and retry preflight study. No engine imports."""

import argparse
from dataclasses import dataclass, replace
import json
from math import ceil
from resource import RUSAGE_SELF, getrusage
from time import perf_counter_ns, process_time_ns


@dataclass(frozen=True)
class Plan:
    actor: str = "owner"
    space: str = "room"
    target: str = "draft"
    version: int = 1
    topic: str = "base"
    short: bool | int = True
    producer: str = "local"
    sibling: bool = False

    def steps(self, policy="dag"):
        rows = [(self.producer, "topic", self.topic, None),
                ("process", "format", "plain", "facts"),
                ("write", "short", self.short, "outline")]
        if self.sibling:
            rows.insert(0, ("extra", "view", "side", None))
        steps = []
        for name, field, value, port in rows:
            parent = len(steps) - 1 if port else None
            shape = (name, field, port, parent)
            lineage = (port, steps[parent][1]) if port and policy == "dag" else ()
            intent = (self.actor, self.space, self.target, name, field, type(value), value, lineage)
            steps.append((shape, intent))
        return tuple(steps)


BASE = Plan()
CHANGES = dict(operation=BASE, actor=Plan(actor="peer"), space=Plan(space="other"),
               target=Plan(target="other"), version=Plan(version=2), upstream=Plan(topic="other"),
               direct=Plan(short=False), scalar_type=Plan(short=1))
ARMS = ("shape", "intent", "batch", "counter", "equal", "identity")


@dataclass(frozen=True)
class Reply:
    shape: tuple
    intent: tuple
    batch: tuple
    counter: int
    attempt: object


def matches(arm, expected, reply):
    if type(reply) is not Reply or reply.shape != expected.shape:
        return False
    if type(reply.shape[-1]) is not type(expected.shape[-1]):
        return False
    if arm == "identity":
        return reply.attempt is expected.attempt
    if arm == "equal":
        return reply.attempt == expected.attempt
    return getattr(reply, arm) == getattr(expected, arm)


class Lab:
    def __init__(self, arm, policy="dag"):
        self.arm = arm
        self.policy = policy
        self.pending = set()
        self.journal = {}
        self.calls = 0

    def dispatch(self, plan, operation, inject=None):
        batch = (plan.actor, plan.space, operation)
        steps = plan.steps()
        signature = (plan.version, steps)
        if batch in self.journal:
            prior, result = self.journal[batch]
            if prior != signature:
                raise ValueError("conflicting operation")
            return result
        if self.policy == "batch":
            keys = (batch,) * len(steps)
        else:
            scoped = steps if self.policy == "dag" else plan.steps(self.policy)
            keys = tuple(intent for _, intent in scoped)
        if not self.pending.isdisjoint(keys):
            return None
        accepted = []
        for index, (shape, intent) in enumerate(steps):
            self.pending.add(keys[index])
            self.calls += 1
            expected = Reply(shape, intent, batch, self.calls, object())
            reply = inject[index] if inject and index in inject else replace(expected)
            if not matches(self.arm, expected, reply):
                break
            accepted.append(reply)
            self.pending.remove(keys[index])
        result = tuple(accepted)
        self.journal[batch] = signature, result
        return result


def pair(arm, plan, fault):
    lab = Lab(arm)
    old = lab.dispatch(BASE, "first")
    inject = {} if fault is None else {fault: old[fault]}
    start = perf_counter_ns()
    current = lab.dispatch(plan, "second", inject)
    elapsed = perf_counter_ns() - start
    calls = lab.calls
    if lab.dispatch(plan, "second") is not current or lab.calls != calls:
        raise AssertionError("confirmation replay dispatched work")
    blocked = lab.dispatch(plan, "third") is None
    if blocked and lab.calls != calls:
        raise AssertionError("partial dispatch before preflight rejection")
    complete = len(current) == len(old)
    if fault is None:
        scores = (0, 0, int(not complete or blocked), 0)
    else:
        if not complete and len(current) != fault:
            raise AssertionError("wrong completed prefix")
        scores = (int(complete), int(not blocked), 0, calls - len(old) - fault - 1)
    return scores + (lab.calls,), elapsed


class EqualOnly:
    def __eq__(self, other):
        return True


def probes(arm):
    lab = Lab(arm)
    old = lab.dispatch(CHANGES["direct"], "old")
    first, current, _ = lab.dispatch(BASE, "same")
    prior_lab = Lab(arm)
    prior_lab.dispatch(CHANGES["direct"], "old")
    previous = prior_lab.dispatch(BASE, "same")[1]
    cases = dict(wrong_step=replace(current, shape=first.shape),
                 wrong_parent=replace(current, shape=(*current.shape[:-1], 1)),
                 bool_parent=replace(current, shape=(*current.shape[:-1], False)), missing=None,
                 late_attempt=replace(current, counter=old[1].counter, attempt=old[1].attempt),
                 reset=previous, equal_only=replace(previous, attempt=EqualOnly()),
                 other_owner=lab.dispatch(CHANGES["actor"], "same")[1],
                 other_space=lab.dispatch(CHANGES["space"], "same")[1])
    if not matches(arm, current, replace(current)):
        raise AssertionError("fresh copy rejected")
    fresh_write = lab.dispatch(BASE, "new")[-1]
    repacked = replace(fresh_write, shape=old[-1].shape)
    return dict(probe_leaks=[name for name, reply in cases.items() if matches(arm, current, reply)],
                repacked_accepted=matches(arm, fresh_write, repacked))


def retries(policy):
    cases = dict(exact=(BASE, True), shift=(Plan(sibling=True), True), version=(CHANGES["version"], True),
                 producer=(Plan(producer="other"), False), upstream=(CHANGES["upstream"], False),
                 direct=(CHANGES["direct"], False), scalar_type=(CHANGES["scalar_type"], False),
                 actor=(CHANGES["actor"], False), space=(CHANGES["space"], False),
                 target=(CHANGES["target"], False))
    errors = {"cases": len(cases), "missed": [], "overblocked": [], "retry_calls": 0}
    for name, (plan, should_block) in cases.items():
        lab = Lab("identity", policy)
        prefix = lab.dispatch(BASE, "first", {2: None})
        if len(prefix) != 2 or lab.calls != 3 or len(lab.pending) != 1:
            raise AssertionError("missing receipt must isolate only the last step")
        blocked = lab.dispatch(plan, "next") is None
        errors["retry_calls"] += lab.calls - 3
        if blocked and lab.calls != 3:
            raise AssertionError("preflight dispatched work")
        if blocked != should_block:
            errors["missed" if should_block else "overblocked"].append(name)
    return errors


def restart_calls(restore):
    previous = Lab("identity")
    previous.dispatch(BASE, "first", {2: None})
    fresh = Lab("identity")
    if restore:
        fresh.pending.update(previous.pending)
    fresh.dispatch(BASE, "next")
    return fresh.calls


def measure(arm, repeats):
    if type(repeats) is not int or repeats < 1:
        raise ValueError("expected positive repeats")
    scores, times = {}, []
    cpu = process_time_ns()
    wall = perf_counter_ns()
    for _ in range(repeats):
        for label, plan in CHANGES.items():
            for fault in (None, 0, 1, 2):
                result, elapsed = pair(arm, plan, fault)
                if scores.setdefault((label, fault), result) != result:
                    raise AssertionError("unstable outcomes")
                times.append(elapsed)
    wall = perf_counter_ns() - wall
    cpu = process_time_ns() - cpu
    times.sort()
    stale, unsafe, false_blocks, downstream, calls = map(sum, zip(*scores.values()))
    leaks = {label: sum(scores[label, pos][0] for pos in range(3)) for label in CHANGES}
    return dict(arm=arm, repeats=repeats, pairs=len(times), stale_accepted=stale,
                leaks_by_change={key: count for key, count in leaks.items() if count},
                unsafe_regrants=unsafe, false_blocks=false_blocks, downstream_calls=downstream*repeats,
                mock_calls=calls*repeats, actual_calls=0, generated=0, cpu_ms=round(cpu/1e6, 3),
                pairs_per_second=round(len(times)*1e9/wall), peak_kib=getrusage(RUSAGE_SELF).ru_maxrss,
                dispatch_wall_us=[round(times[ceil(len(times)*quantile)-1]/1e3, 3)
                                  for quantile in (.50, .95, .99)], **probes(arm))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--repeats", type=int, default=25)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("expected positive repeats")
    arms = (args.arm,) if args.arm else ARMS
    print(json.dumps(dict(routing=[measure(arm, args.repeats) for arm in arms],
                          retry_errors={policy: retries(policy) for policy in ("batch", "direct", "dag")},
                          restart_calls=dict(lost=restart_calls(False), restored=restart_calls(True))), indent=2))
