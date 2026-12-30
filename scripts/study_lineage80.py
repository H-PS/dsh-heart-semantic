"""Offline ancestry ablations on two retired synthetic consumer regressions.

Run with --graphs for optional, isolated NetworkX and rustworkx cross-checks.
The inputs contain decisions, not complete semantic frames. A surviving
admission is a candidate for consumer review, never proof of a fact.
"""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import platform
import re
import resource
from time import perf_counter_ns, process_time_ns

from scripts import recount_ancestor79 as ancestor
from scripts import recount_restore77 as prior
from scripts.recount_restore77 import DIR, require

PINS = {
    "ANCESTOR79": "7980c7f3da4ab5d9ad208975f720a0baa4a92d6d819f8693615fd0faa8b8e6a1",
    "RESTORE77": "a4aad9748a2e118fde12eaa2c344e9f201a74e7a293cc2dc6a237cf74bcd097d",
}
ARMS = ("local", "one_hop", "strict", "relay")
GRAPHS = {"networkx": "3.6.1", "rustworkx": "0.18.1"}
BACKCHANNEL = re.compile(r"(?:[嗯唔哦]{1,3}|好)[。.!！]?")
SOFT = {"unconfirmed_claim", "outside_life", "unconfirmed_roles"}


@dataclass(frozen=True)
class Branches:
    parents: tuple
    states: tuple

    def __post_init__(self):
        require(len(self.parents) == len(self.states) <= 256, "window mismatch")
        for i, p in enumerate(self.parents):
            require(p is None or type(p) is int and 0 <= p < i, "invalid predecessor")
            require(self.states[i] in ("support", "neutral", "block"), "bad state")

    def allows(self, arm):
        """Mask of positions whose *parents* can support a personal claim."""
        if arm == "local":
            return (True,) * len(self.states)
        require(arm in ARMS or arm in GRAPHS, "unknown arm")
        witness = [state == "support" or (arm != "strict" and state == "neutral" and p is not None)
                   for state, p in zip(self.states, self.parents)]
        if arm in GRAPHS:
            edges = [(p, i) for i, p in enumerate(self.parents) if p is not None]
        if arm == "networkx":
            import networkx as nx
            graph = nx.DiGraph()
            graph.add_nodes_from(range(len(witness)))
            graph.add_edges_from(edges)
            return tuple(all(witness[n] for n in nx.ancestors(graph, i)) for i in graph)
        order = range(len(witness))
        if arm == "rustworkx":
            import rustworkx as rx
            graph = rx.PyDiGraph()
            graph.add_nodes_from(order)
            graph.add_edges_from_no_data(edges)
            order = rx.topological_sort(graph)
        passed = [True] * len(witness)
        for i in order:
            p = self.parents[i]
            if p is not None:
                passed[i] = witness[p] and (arm == "one_hop" or passed[p])
        return tuple(passed)


def classify(window, view):
    """Only version-bound visible rows may support or relay an earlier assertion."""
    by_turn = defaultdict(list)
    for (p, eligible, reasons), args in zip(view["decisions"], view["arguments"], strict=True):
        by_turn[p[0]].append((eligible, reasons, all(s[0] == p[0] for _, s in args)))
    suspended = {link["content"][0] for link in view["links"]}
    indices, parents, states = {}, [], []
    for i, row in enumerate(window):
        if row is None:
            parents.append(None)
            states.append("block")
            continue
        parent = None
        if "reply_to" in row:
            ref = row["reply_to"]
            require(len(ref) == 2 and type(ref[1]) is int, "invalid parent revision")
            parent = indices.get(tuple(ref))
            require(parent is not None, "unavailable ancestor")
        key = row["id"], row["version"]
        require(type(key[1]) is int and key[1] > 0 and key not in indices, "invalid source")
        indices[key] = i
        parents.append(parent)
        claims = by_turn[i]
        state = "block"
        if i not in suspended and row["allow_context"] is True:
            if BACKCHANNEL.fullmatch(row["text"].strip()):
                if all(not ok and set(reasons) <= SOFT for ok, reasons, _ in claims):
                    state = "neutral"
            elif claims and all(ok and not reasons and local for ok, reasons, local in claims):
                state = "support"
        states.append(state)
    return Branches(tuple(parents), tuple(states))


def keep(view, passed):
    """Check the branches of all arguments, even those outside the predicate's path."""
    return {tuple(p) for (p, _, _), args in zip(view["decisions"], view["arguments"], strict=True)
            if passed[p[0]] and all(passed[s[0]] for _, s in args)}


def captures():
    """Verify archived /11 and /10 decisions separately. No runtime import."""
    for label, pin in PINS.items():
        raw = (DIR / (label + "-results.json")).read_bytes()
        require(sha256(raw).hexdigest() == pin, "changed archive")
        record = json.loads(raw)
        if label == "ANCESTOR79":
            ancestor.verify(record)
            for name, case in ancestor.cases().items():
                steps = record["runs"][name]["verified"]["live"]
                views = [ancestor.expand(s, record["views"])["view"] for s in steps]
                yield label, name, case["side"], case["rows"], case["target"], case["word"], views
        else:
            prior.verify(record)
            for name, (rows, target, word, side) in prior.cases().items():
                views = [s["view"] for s in record["runs"][name]["live"]]
                yield label, name, side, rows, target, word, views


def score(arms):
    terminal = defaultdict(dict)
    observed = defaultdict(list)
    for label, name, side, rows, target, word, views in captures():
        require(len(rows) == len(views) and views[-1] is not None, "incomplete trajectory")
        for n, view in enumerate(views, 1):
            if view is None:
                continue
            window, _ = prior.project(rows[:n])
            graph = classify(window, view)
            observed[label].append(graph)
            masks = {arm: graph.allows(arm) for arm in arms}
            require(all(masks[k] == masks["relay"] for k in GRAPHS if k in masks),
                    "graph implementations disagree")
            if n != len(rows):
                continue
            # Locate the target only after each blind, label-free branch decision.
            flags = prior.flags(rows, target, word, view)
            positions = {i for i, row in enumerate(window) if row and [row["id"], row["version"]] == target}
            matches = {tuple(p) for p, _, _ in view["decisions"]
                       if p[0] in positions and prior.text_at(window, p) == word}
            require(len(matches) <= 1 and bool(matches) == ("selected" in flags), "target mismatch")
            survived = {arm: bool(matches & keep(view, mask)) for arm, mask in masks.items()}
            terminal[label + "/" + side][name] = dict(
                visible="visible" in flags, selected="selected" in flags,
                **{field: [k for k, value in survived.items() if value and field in flags]
                   for field in ("personal_evidence", "life")})
    summary = {}
    for group, cases in terminal.items():
        summary[group] = dict(
            total=len(cases), visible=sum(r["visible"] for r in cases.values()),
            selected=sum(r["selected"] for r in cases.values()),
            **{field: {arm: sum(arm in r[field] for r in cases.values()) for arm in arms}
               for field in ("personal_evidence", "life")})
    return dict(summary=summary, terminal=terminal), observed


def benchmark(observed, arms):
    """Time graph construction and query only. Rotate arm order per measurement."""
    workloads = dict(observed)
    for n in (20, 50):
        chain = Branches((None, *range(n - 1)), ("support",) + ("neutral",) * (n - 1))
        workloads["chain" + str(n)] = [chain] * 100
    timings = {}
    for label, graphs in workloads.items():
        costs = defaultdict(list)
        for arm in arms:
            graphs[0].allows(arm)
        for i, graph in enumerate(graphs):
            offset = i % len(arms)
            for arm in arms[offset:] + arms[:offset]:
                cpu, wall = process_time_ns(), perf_counter_ns()
                graph.allows(arm)
                costs[arm].append([process_time_ns()-cpu, perf_counter_ns()-wall, 0])
        timings[label] = {a: dict(prior.stats(costs[a]), raw_ns=costs[a]) for a in arms}
    return timings


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--graphs", action="store_true")
    parser.add_argument("--output", type=Path, help="new JSON file only")
    args = parser.parse_args()
    arms = ARMS
    if args.graphs:
        from importlib.metadata import version
        require(all(version(k) == v for k, v in GRAPHS.items()), "unexpected graph versions")
        arms += tuple(GRAPHS)
    result, observed = score(arms)
    timing = benchmark(observed, arms)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(dict(archives=PINS, graphs=GRAPHS if args.graphs else {}, python=platform.python_version(),
                           source=sha256(Path(__file__).read_bytes()).hexdigest(),
                           generated=0, decoded=0, timing=timing,
                           peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, **result),
                      stream, separators=(",", ":"), sort_keys=True, ensure_ascii=False, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
