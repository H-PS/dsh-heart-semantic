"""Synthetic, single-stream revision experiment. No project inputs or outputs."""

import hashlib
import json
import math
import platform
import resource
import time
from collections import Counter, defaultdict, deque
from typing import NamedTuple


ARMS = ("ancestry", "active", "id-only", "direct", "forget-ledger", "forget-high", "full")
FORMAT = "synthetic-revision/1"


class Ref(NamedTuple):
    name: str
    actor: str = "local"
    scope: str = "room"
    version: int = 1

    @property
    def key(self):
        return self.name, self.actor, self.scope


class Event(NamedTuple):
    ref: Ref
    kind: str = "fact"
    links: tuple[Ref, ...] = ()


class Stream:
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("unknown policy")
        self.arm = arm
        self.offset = 0
        self.heads = {}
        self.high = {}
        self.retired = set()

    def push(self, offset, event):
        ref, kind, links = event
        if (type(offset) is not int or offset != self.offset + 1
                or type(ref.version) is not int or ref.version < 1):
            raise ValueError("noncontiguous stream or invalid version")
        if kind in ("withdraw", "expire"):
            current = self.heads.get(ref.key)
            if current and current.ref == ref:
                del self.heads[ref.key]
            self.offset = offset
            return
        if kind not in ("fact", "relay", "repair", "mention"):
            raise ValueError("unknown event")
        if ref.version <= self.high.get(ref.key, 0):
            self.offset = offset
            return
        if kind == "repair":
            target, = links
            old = self.heads.get(target.key)
            if (not old or old.ref != target or old.kind != "fact" or target.key == ref.key
                    or target.actor != ref.actor or target.scope != ref.scope):
                event = Event(ref, "mention", links)
            elif self.arm not in ("ancestry", "active"):
                self.retired.add(target)
        if kind in ("fact", "relay"):
            if kind == "relay" and not links:
                raise ValueError("relay needs a witness")
            for parent in links:
                prior = self.heads.get(parent.key)
                if (not prior or prior.ref != parent or prior.kind not in ("fact", "relay")
                        or parent.scope != ref.scope or parent.actor != ref.actor):
                    raise ValueError("unbound dependency")
        self.high[ref.key] = ref.version
        self.heads[ref.key] = event
        self.offset = offset

    def active_targets(self):
        return {entry.links[0] for entry in self.heads.values() if entry.kind == "repair"}

    def view(self):
        nodes = set()
        facts = set()
        children = defaultdict(list)
        for ref, kind, links in self.heads.values():
            if kind not in ("fact", "relay"):
                continue
            nodes.add(ref)
            if kind == "fact":
                facts.add(ref)
            for parent in links:
                children[parent].append(ref)
        seeds = self.active_targets() if self.arm == "active" else self.retired
        if self.arm == "id-only":
            retired_keys = {target.key for target in seeds}
            seeds = {node for node in nodes if node.key in retired_keys}
        invalid = children.keys() - nodes
        if self.arm != "direct":
            invalid.update(seeds)
        pending = deque(invalid)
        while pending:
            for child in children.get(pending.popleft(), ()):
                if child not in invalid:
                    invalid.add(child)
                    pending.append(child)
        return facts - invalid - seeds

    def state(self):
        return self.offset, self.heads, self.high, self.retired

    def checkpoint(self):
        high = [(*key, version) for key, version in self.high.items()
                if self.arm != "forget-high" or key in self.heads]
        retired = [] if self.arm == "forget-ledger" else sorted(self.retired)
        payload = [FORMAT, self.arm, self.offset, list(self.heads.values()), high, retired]
        raw = json.dumps(payload, separators=(",", ":")).encode()
        return raw, hashlib.sha256(raw).digest()

    @classmethod
    def restore(cls, arm, offset, raw, expected_digest):
        if hashlib.sha256(raw).digest() != expected_digest:
            raise ValueError("checkpoint differs from pinned bytes")
        schema, policy, cursor, heads, high, retired = json.loads(raw)
        if type(offset) is not int or (schema, policy, cursor) != (FORMAT, arm, offset):
            raise ValueError("incompatible checkpoint")
        stream = cls(arm)
        stream.offset = cursor
        for key, kind, links in heads:
            ref = Ref(*key)
            stream.heads[ref.key] = Event(ref, kind, tuple(Ref(*link) for link in links))
        stream.high = {tuple(row[:-1]): row[-1] for row in high}
        stream.retired = {Ref(*row) for row in retired}
        if arm == "forget-ledger":
            stream.retired = stream.active_targets()
        return stream


def paired_trace(depth, removal, repair):
    root, side, child, edit, late = map(Ref, ("root", "side", "child", "edit", "late"))
    base = {root, side}
    yield Event(root), {root}
    yield Event(side), base
    parent = root
    for index in range(depth):
        relay = Ref(f"relay{index}")
        yield Event(relay, "relay", (parent,)), base
        parent = relay
    yield Event(child, "fact", (parent, side)), base | {child}
    yield Event(edit, "repair" if repair else "mention", (root,)), {side} if repair else base | {child}
    remaining = {side} if repair else base | {child, late}
    yield Event(late, "fact", (child,)), remaining
    if removal == "amend":
        yield Event(edit._replace(version=2), "mention"), remaining
    else:
        yield Event(edit, removal), remaining
    yield Event(root), remaining
    fresh = root._replace(version=2)
    fresh_child = child._replace(version=2)
    yield Event(fresh), {side, fresh}
    yield Event(Ref("delayed"), "repair", (root,)), {side, fresh}
    yield Event(fresh_child, "fact", (fresh,)), {side, fresh, fresh_child}
    yield Event(fresh, "withdraw"), {side}
    yield Event(fresh), {side}
    newest = root._replace(version=3)
    yield Event(newest), {side, newest}
    yield Event(fresh, "expire"), {side, newest}


def isolation_trace():
    root = Ref("same")
    peer = root._replace(actor="peer")
    remote = root._replace(scope="remote")
    yield Event(root), {root}
    yield Event(peer), {root, peer}
    yield Event(remote), {root, peer, remote}
    yield Event(Ref("edit"), "repair", (peer,)), {root, peer, remote}
    yield Event(Ref("other"), "repair", (remote,)), {root, peer, remote}
    yield Event(Ref("first"), "repair", (root,)), {peer, remote}
    yield Event(Ref("second"), "repair", (root,)), {peer, remote}
    yield Event(Ref("first"), "expire"), {peer, remote}
    yield Event(Ref("second"), "withdraw"), {peer, remote}


def fixtures():
    traces = [list(paired_trace(depth, removal, repair))
              for depth in (1, 20, 50) for removal in ("amend", "withdraw", "expire")
              for repair in (False, True)]
    return traces + [list(isolation_trace())]


def evaluate(arm, traces):
    counts = Counter()
    for trace in traces:
        live = Stream(arm)
        candidates = set()
        ever_visible = set()
        previous = previous_gold = set()
        views = []
        saved = []
        for offset, (event, gold) in enumerate(trace, 1):
            live.push(offset, event)
            view = live.view()
            if event.kind == "fact":
                candidates.add(event.ref)
            counts["allow"] += len(gold)
            counts["deny"] += len(candidates - gold)
            counts["leak"] += len(view - gold)
            counts["loss"] += len(gold - view)
            counts["reappear"] += len((view & ever_visible) - gold - previous - previous_gold)
            ever_visible.update(view)
            previous, previous_gold = view, gold
            views.append(view)
            saved.append(live.checkpoint())
        for cut, checkpoint in enumerate(saved, 1):
            restored = Stream.restore(arm, cut, *checkpoint)
            counts["cuts"] += 1
            counts["bytes"] += len(checkpoint[0])
            changed = False
            extra = False
            for index in range(cut - 1, len(trace)):
                if index >= cut:
                    restored.push(index + 1, trace[index][0])
                    counts["replayed"] += 1
                observed = restored.view()
                if index == cut - 1:
                    counts["immediate_drift"] += observed != views[index]
                changed |= observed != views[index]
                extra |= bool(observed - views[index] - trace[index][1])
            counts["drift_cuts"] += changed
            counts["extra_leak_cuts"] += extra
            counts["end_state_drift"] += restored.state() != live.state()
    return dict(counts)


def percentiles(values):
    ordered = sorted(values)
    return [ordered[math.ceil(len(ordered) * rank / 100) - 1] for rank in (50, 95, 99)]


def benchmark(traces, rounds=28):
    samples = {arm: defaultdict(list) for arm in ARMS}
    for iteration in range(-1, rounds):
        start = iteration % len(ARMS)
        for arm in ARMS[start:] + ARMS[:start]:
            for trace in traces:
                stream = Stream(arm)
                for offset, (event, _) in enumerate(trace, 1):
                    begin = time.perf_counter_ns()
                    cpu = time.process_time_ns()
                    stream.push(offset, event)
                    stream.view()
                    checkpoint = stream.checkpoint()
                    split = time.process_time_ns()
                    midpoint = time.perf_counter_ns()
                    Stream.restore(arm, offset, *checkpoint).view()
                    finish = time.process_time_ns()
                    end = time.perf_counter_ns()
                    if iteration >= 0:
                        sample = samples[arm]
                        sample["live_cpu"].append(split - cpu)
                        sample["live_wall"].append(midpoint - begin)
                        sample["restore_cpu"].append(finish - split)
                        sample["restore_wall"].append(end - midpoint)
    for arm, sample in samples.items():
        yield arm, {label: {"us": [round(value / 1000, 2) for value in percentiles(values)],
                            "per_s": round(len(values) * 1e9 / sum(values)), "n": len(values)}
                    for label, values in sample.items()}


if __name__ == "__main__":
    inputs = fixtures()
    output = {"python": platform.python_version(), "traces": len(inputs),
              "scores": {arm: evaluate(arm, inputs) for arm in ARMS},
              "timing": dict(benchmark(inputs)),
              "peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    print(json.dumps(output, indent=2))
