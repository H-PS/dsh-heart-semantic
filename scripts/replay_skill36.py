"""Reproduce template retirement across prefixes, with matched manual plans."""
from collections import Counter
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path

from s90_lanes.device.api import Simulator
from s90_lanes.device.test_invariants import PANEL, ALL


def check(ok):
    if not ok:
        raise AssertionError("template retirement mismatch")


def case(order, prefix, phase, derived):
    sim = Simulator(11)
    sim.connect(PANEL)
    lease = sim.grant(17, ALL, ttl=20, simulate=True)
    initial = dict(power=True, level=3, mute=True)
    target = dict(power=False, level=0, mute=False)
    values = initial.copy()

    def issue(plan):
        before = sim.sample(lease, PANEL, ALL, values.copy())
        return sim.confirm(lease, plan, before)

    def finish(ticket, key, goal):
        values[key] = goal[key]
        after = sim.sample(lease, PANEL, ALL, values.copy())
        return sim.verify(lease, ticket, after)

    sim.preview(lease, {k: target[k] for k in order})
    for key in order:
        ticket = sim.simulate(lease, issue(sim.current_plan(lease)))
        verdict = finish(ticket, key, target)
    check(verdict.status == "complete")
    skill = sim.learn(lease)
    sim.revoke(lease)
    lease = sim.grant(17, ALL, ttl=20, simulate=True)
    goal = {k: initial[k] for k in order}
    plan = sim.reuse(lease, skill, goal) if derived else sim.preview(lease, goal)
    previous = []
    for key in order[:prefix]:
        ticket = sim.simulate(lease, issue(plan))
        previous.append((ticket, finish(ticket, key, goal)))
        plan = sim.current_plan(lease)
    if phase in ("paused", "revised"):
        sim.pause(lease, plan)
        if phase == "revised":
            plan = sim.revise(lease, plan, goal)
    if phase in ("confirmed", "pending"):
        approval = issue(plan)
        if phase == "pending":
            pending = sim.simulate(lease, approval)
    attempts = sim.status["simulated_attempts"]
    sim.forget()
    sim.forget()
    for ticket, verdict in previous:
        check(sim.verify(lease, ticket, None) is verdict)
    check(sim.status["simulated_attempts"] == attempts)
    if derived:
        check(sim.current_plan(lease) is None)
        if phase == "pending":
            verdict = finish(pending, order[prefix], goal)
            check(verdict.status == "unknown" and verdict.proven_steps == prefix)
            check(sim.verify(lease, pending, None) is verdict)
            expected = "unknown"
        else:
            expected = "partial" if prefix else "idle"
        check(sim.status["phase"] == expected)
        return expected
    check(sim.current_plan(lease) is plan)
    if phase == "paused":
        plan = sim.revise(lease, plan, goal)
    if phase not in ("confirmed", "pending"):
        approval = issue(plan)
    if phase != "pending":
        pending = sim.simulate(lease, approval)
    verdict = finish(pending, order[prefix], goal)
    check(verdict.proven_steps == prefix+1)
    check(verdict.status == ("complete" if prefix == 2 else "progress"))
    return verdict.status


def replay():
    cases = product(permutations(("power", "level", "mute")), range(3),
                    ("preview", "paused", "revised", "confirmed", "pending"), (True, False))
    counts = Counter()
    for options in cases:
        counts[case(*options)] += 1
    check(counts == dict(idle=24, partial=48, unknown=18, progress=60, complete=30))
    root = Path(__file__).resolve().parents[1]
    files = ("s90_lanes/device/api.py", "s90_lanes/device/test_device.py",
             "s90_lanes/device/test_invariants.py", "scripts/replay_skill36.py")
    return dict(scope="SIM_ONLY", host="NOT_RUN", cases=sum(counts.values()), outcomes=counts,
                source_sha256={p: sha256((root / p).read_bytes()).hexdigest() for p in files})


if __name__ == "__main__":
    print(json.dumps(replay(), sort_keys=True, indent=2))
