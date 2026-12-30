"""Tiny independent oracle. Enumerate sequences without the engine's closure or cover code."""

from collections import Counter, defaultdict
from itertools import permutations
from random import Random
import unittest

from s90_lanes.capability.api import Capability, CapabilityManager, Manifest


def exhaustive(handles, goals, pins):
    possible = defaultdict(set)
    plans = []
    for count in range(1, len(handles) + 1):
        for steps in permutations(handles, count):
            earlier = defaultdict(set)
            needed = set()
            for handle in steps:
                inputs = {(handle, name) for name in handle.capability.requires}
                allowed = {
                    port: earlier[port[1]].intersection([pins[port]]) if port in pins else earlier[port[1]]
                    for port in inputs
                }
                if not all(allowed.values()):
                    break
                for port, choices in allowed.items():
                    possible[port].update(choices)
                needed.update(inputs)
                for name in handle.capability.outputs:
                    earlier[name].add(handle)
            else:
                if all(earlier[name] for name in goals):
                    plans.append((steps, needed))
    if not plans:
        return "unreachable goals"
    safe = [steps for steps, ports in plans if all(len(possible[port]) == 1 for port in ports)]
    if not safe:
        return "ambiguous dependency"
    return min((len(steps), sorted(item.capability.name for item in steps)) for steps in safe)


def fixtures(count=240):
    rng = Random(42031)
    for i in range(count):
        names = tuple("abcde")
        capabilities = tuple(
            Capability(f"op{j}", "lookup", (), tuple(rng.sample(names, rng.randint(1, 2))),
                       tuple(rng.sample(names, rng.choice((0, 0, 1, 1, 2)))))
            for j in range(4 + i % 2)
        )
        manifest = Manifest("case", 1, capabilities)
        manager = CapabilityManager((manifest,))
        handles = manager.install("case", manifest)
        pins = {}
        for step in handles:
            for name in step.capability.requires:
                producers = [item for item in handles if item is not step and name in item.capability.outputs]
                if producers and rng.randrange(3) == 0:
                    pins[step, name] = rng.choice(producers)
        yield manager, handles, tuple(rng.sample(names, rng.randint(1, 3))), pins


class Planning(unittest.TestCase):
    def test_against_all_short_sequences(self):
        counts = Counter()
        for index, (manager, handles, goals, pins) in enumerate(fixtures()):
            expected = exhaustive(handles, goals, pins)
            options = {item: {} for item in reversed(handles)}
            with self.subTest(index=index):
                if isinstance(expected, str):
                    counts[expected] += 1
                    with self.assertRaisesRegex(ValueError, expected):
                        manager.preview(goals, options, sources=pins)
                else:
                    counts["ok"] += 1
                    plan = manager.preview(goals, options, sources=pins)
                    names = sorted(item.capability.name for item in plan.steps)
                    self.assertEqual((len(plan.steps), names), expected)
                    links = {(link.consumer, link.output): link.producer for link in plan.links}
                    self.assertEqual(len(links), sum(len(item.capability.requires) for item in plan.steps))
                    for step in plan.steps:
                        for name in step.capability.requires:
                            producer = links[step, name]
                            self.assertIn(producer, plan.steps[:plan.steps.index(step)])
                            self.assertIn(name, producer.capability.outputs)
                            if (step, name) in pins:
                                self.assertIs(producer, pins[step, name])
        self.assertEqual(set(counts), {"ok", "unreachable goals", "ambiguous dependency"})

    def test_ten_step_closure_and_unreachable_pin(self):
        caps = tuple(Capability(f"stage{index}", "transform", (), (f"result{index}",),
                                (f"result{index - 1}",) if index else ()) for index in range(10))
        manifest = Manifest("long", 1, caps)
        manager = CapabilityManager((manifest,))
        handles = manager.install("long", manifest)
        bindings = {item: {} for item in reversed(handles)}
        plan = manager.preview(("result9",), bindings)
        self.assertEqual(plan.steps, handles)
        calls = manager.simulate(plan, bindings)
        self.assertEqual(len(calls), 10)
        for i in range(1, len(calls)):
            self.assertEqual(calls[i].upstream, ((f"result{i-1}", i-1),))
        with self.assertRaises(ValueError):
            manager.preview(("result9",), bindings, sources={(handles[3], "result2"): handles[8]})
