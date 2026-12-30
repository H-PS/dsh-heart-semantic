"""Compare optional rollout and cumulative budget checks on local mock plans."""
from dataclasses import replace
from unittest.mock import patch

from scripts import paired_projection as paired
from scripts.paired_projection import require
from s90_lanes.capability import api
from s90_lanes.capability.governance import GovernedRuntime
from s90_lanes.capability.runtime import Principal, Target, ToolRuntime

MODULE = "scripts.replay_governance"
OUTPUT = paired.REPORTS / "v3/GOVERNED-RUNTIME-r88.json"
META = dict(parent="28561c78c644", mechanism="GOVERNED-RUNTIME", host="NOT_RUN",
            scope="local tool simulator, trusted configuration and principal",
            primary="zero mock calls on prohibited plans, legal outcomes unchanged",
            timing="grant, preview, confirm, dispatch and repeat; excludes provisioning",
            generation_calls=0, external_calls=0)
ARMS = ("prior", "rollout", "budget", "both")
SCENARIOS = ("clean", "peer", "outside", "space", "disabled", "stop", "resume",
             "exhausted", "unknown", "withdraw", "upgrade", "retarget", "revoke")
OWNER = Principal("one", "lab")
OTHER = Principal("two", "lab")
NEIGHBOR = Principal("one", "next")


def files():
    return ["s90_lanes/__init__.py", "s90_lanes/capability/__init__.py",
            *["s90_lanes/capability/" + name + ".py" for name in
              ("api", "runtime", "governance", "test_contract", "test_governance", "quarantine")],
            "scripts/replay_governance.py", "scripts/test_replay_governance.py"]


def source(index):
    return f"node_{index}"


def spec(index):
    step = api.Capability(source(index), "transform", ("x",), (f"y_{index}",),
                          (f"y_{index-1}",) if index else ())
    return api.Manifest(source(index), 1, (step,))


class Lab:
    def __init__(self, arm, size, index, case, *, capacity=4):
        self.owner = {"outside": OTHER, "space": NEIGHBOR}.get(case, OWNER)
        self.target = Target(self.owner.space, "document", 1)
        self.selected = index
        self.case = case
        self.rollout = arm in ("rollout", "both")
        self.limit = arm in ("budget", "both")
        self.specs = tuple(spec(i) for i in range(size + 1))
        self.upgrade = replace(self.specs[index], version=2)
        self.manager = api.CapabilityManager((*self.specs, self.upgrade))
        self.handles = tuple(self.manager.install(s.provider, s)[0] for s in self.specs)
        self.steps = self.handles[:-1]
        self.bindings = {h: {"x": i} for i, h in enumerate(self.steps)}
        self.goals = (f"y_{size-1}",)
        self.runtime = (ToolRuntime if arm == "prior" else GovernedRuntime)(
            self.manager, capacity=capacity)
        self.runtime.publish(self.target)
        if arm != "prior":
            for i, handle in enumerate(self.handles):
                audience = (OWNER, OTHER, NEIGHBOR)
                if self.rollout and i == index:
                    audience = () if case == "disabled" else (OWNER,)
                cap = 1 if self.limit and case == "exhausted" and i == index else capacity
                self.runtime.configure(handle, revision=1, audience=audience, limit=cap)

    def prepare(self, operation):
        grant = self.runtime.grant(self.owner, self.target, self.steps)
        ticket = self.runtime.preview(self.owner, grant, operation, self.goals, self.bindings)
        return self.runtime.confirm(self.owner, ticket, self.bindings)

    def invoke(self, approval):
        result = self.runtime.simulate(self.owner, approval, self.bindings)
        duplicate = self.runtime.simulate(self.owner, approval, self.bindings)
        require(duplicate is result and not result.executed, "retry drift")
        return result

    def transition(self, approval):
        if self.case in ("peer", "stop", "resume") and self.rollout:
            h = self.handles[-1 if self.case == "peer" else self.selected]
            self.runtime.configure(h, revision=2, audience=(), limit=4)
            if self.case == "resume":
                self.runtime.configure(h, revision=3, audience=(OWNER,), limit=4)
        if self.case == "withdraw":
            self.manager.revoke(self.specs[self.selected])
        if self.case == "upgrade":
            self.manager.install(self.upgrade.provider, self.upgrade)
        if self.case == "retarget":
            self.runtime.publish(replace(self.target, version=2))
        if self.case == "revoke":
            self.runtime.revoke(approval.ticket.grant)


def exercise(arm, size, index, case):
    lab = Lab(arm, size, index, case)
    rt = lab.runtime
    if case == "exhausted":
        warm = lab.invoke(lab.prepare("warm"))
        require(warm.status == "simulated_only" and warm.attempted == size, "missing initial use")
    calls = []
    original = api._mock_call

    def observe(handle, *args, **kwargs):
        calls.append(handle.provider)
        if case == "unknown" and handle is lab.steps[index]:
            raise OSError("interrupted")
        return original(handle, *args, **kwargs)

    approval = None
    with patch.object(api, "_mock_call", observe):
        try:
            approval = lab.prepare("trial")
            lab.transition(approval)
            result = lab.invoke(approval)
            state = result.status
        except ValueError as exc:
            state = str(exc)
    stamps = reserved = None
    attempted = complete = 0
    if approval:
        receipt = rt.inspect(lab.owner, approval.ticket)
        attempted, complete = receipt.attempted, len(receipt.completed)
        if arm != "prior":
            stamps = [[p.provider, p.capability, p.version, p.revision]
                      for p in rt.policy_for(lab.owner, approval.ticket)]
    if arm != "prior":
        reserved = [rt.status(h).reserved for h in lab.steps]
    return dict(state=state, calls=calls, attempted=attempted, complete=complete,
                stamps=stamps, reserved=reserved)


def expected(arm, size, index, case):
    denials = {"withdraw": "invalid or expired capabilities",
               "upgrade": "invalid or expired capabilities",
               "retarget": "invalid target scope or version", "revoke": "invalid permission"}
    if arm in ("rollout", "both"):
        denials.update(dict.fromkeys(("outside", "space", "disabled", "stop"), "outside rollout"))
        denials["resume"] = "superseded policy"
    if arm in ("budget", "both"):
        denials["exhausted"] = "plan exceeds budget"
    state = denials.get(case, "unknown" if case == "unknown" else "simulated_only")
    attempted = 0 if case in denials else index + 1 if case == "unknown" else size
    stamps = reserved = None
    if arm != "prior":
        reserved = [int(case == "exhausted") + int(bool(attempted))] * size
        if state != "outside rollout" or case == "stop":
            stamps = [[source(i), source(i), 1, 1] for i in range(size)]
    return dict(state=state, calls=[source(i) for i in range(attempted)], attempted=attempted,
                complete=attempted - int(case == "unknown"), stamps=stamps, reserved=reserved)


def cases(smoke):
    if smoke:
        return tuple((2, 1, c) for c in SCENARIOS)
    return tuple((size, index, case) for size in (1, 2, 3, 5)
                 for index in range(size) for case in SCENARIOS)


def label(size, index, case):
    return f"{size}/{index}/{case}"


def validate(rows, smoke):
    require(set(rows) == set(ARMS), "incomplete arms")
    roster = cases(smoke)
    for arm, observed in rows.items():
        require(set(observed) == {label(*case) for case in roster}, "incomplete scenarios")
        for case in roster:
            row = observed[label(*case)]
            require(paired.encode(row) == paired.encode(expected(arm, *case)),
                    f"policy outcome drift {arm} {label(*case)}")


def panel(smoke=False, reverse=False):
    roster = cases(smoke)
    rows = {arm: {label(*k): exercise(arm, *k) for k in (roster[::-1] if reverse else roster)}
            for arm in (ARMS[::-1] if reverse else ARMS)}
    validate(rows, smoke)
    return rows


def counts(smoke):
    return {arm: 3 if smoke else 240 for arm in ARMS}


def measure(seed, smoke, reverse):
    rows = panel(smoke, reverse)
    timing = paired.Timings()
    capacity = counts(smoke)["both"]
    for size in (1, 3, 5):
        labs = {arm: Lab(arm, size, size - 1, "clean", capacity=capacity) for arm in ARMS}
        for i in range(capacity // 3):
            offset = (seed + i) % len(ARMS)
            order = ARMS[offset:] + ARMS[:offset]
            for arm in (order[::-1] if reverse else order):
                lab = labs[arm]
                result = timing.measure(arm, lambda: lab.invoke(lab.prepare(f"op_{i}")))
                require(result.status == "simulated_only" and result.attempted == size
                        and tuple(s.handle for s in result.completed) == lab.steps, "legal dispatch lost")
    return rows, timing.report()


if __name__ == "__main__":
    paired.main(MODULE, META, OUTPUT, files, measure, counts)
