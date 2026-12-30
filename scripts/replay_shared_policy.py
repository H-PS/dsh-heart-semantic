"""Same-domain policy replacement and restart scenarios. Only local mock calls."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import paired_projection as paired
from scripts.paired_projection import require
from scripts.replay_governance import OWNER, spec, source
from s90_lanes.capability import api
from s90_lanes.capability.governance import GovernedRuntime
from s90_lanes.capability.runtime import Target
from s90_lanes.capability.shared_policy import PolicyStore, SharedRuntime

MODULE = "scripts.replay_shared_policy"
OUTPUT = paired.REPORTS / "v3/SHARED-POLICY-r89.json"
META = dict(parent="51993b863b48", mechanism="SHARED-POLICY", host="NOT_RUN",
            scope="independent local sessions, synthetic input, one trusted directory",
            primary="no mock steps on stale or spent peer approvals; legal outcomes unchanged",
            timing="grant, preview, confirm, dispatch and retry; provisioning excluded",
            generation_calls=0, external_calls=0)
ARMS = ("prior", "revision", "quota", "both")
SCENARIOS = ("clean", "spare", "unrelated", "local", "quota", "restart", "unknown",
             "stop", "resume", "cut", "withdraw")
TARGET = Target(OWNER.space, "document", 1)


def files():
    return ["s90_lanes/__init__.py", "s90_lanes/capability/__init__.py",
            *["s90_lanes/capability/" + m + ".py" for m in
              ("api", "runtime", "governance", "shared_policy", "quarantine",
               "test_contract", "test_shared_policy")],
            "scripts/replay_governance.py", "scripts/replay_shared_policy.py",
            "scripts/test_replay_shared_policy.py"]


class _RevisionOnly(SharedRuntime):
    """Keep peer policy checks but charge and inspect only the local counter."""
    _dispatch = GovernedRuntime._dispatch
    status = GovernedRuntime.status


class _QuotaOnly(SharedRuntime):
    """Share usage but ignore a peer's replacement after the initial join."""
    def _check(self, snapshot, handles):
        pass


class Client:
    def __init__(self, arm, store, size, index, *, initial, limit=1, capacity=4):
        manifests = tuple(spec(i) for i in range(size + 1))
        self.manager = api.CapabilityManager(manifests)
        self.handles = tuple(self.manager.install(m.provider, m)[0] for m in manifests)
        self.steps = self.handles[:-1]
        self.inputs = {h: {"x": i} for i, h in enumerate(self.steps)}
        self.goals = (f"y_{size-1}",)
        runtime = dict(prior=GovernedRuntime, revision=_RevisionOnly,
                       quota=_QuotaOnly, both=SharedRuntime)[arm]
        self.rt = runtime(self.manager, capacity=capacity,
                          **({} if arm == "prior" else {"store": store}))
        self.rt.publish(TARGET)
        register = self.rt.configure if initial or arm == "prior" else self.rt.attach
        for pos, handle in enumerate(self.handles):
            register(handle, audience=(OWNER,), revision=1,
                     limit=limit if index == pos else capacity)

    def prepare(self, operation):
        grant = self.rt.grant(OWNER, TARGET, self.steps)
        ticket = self.rt.preview(OWNER, grant, operation, self.goals, self.inputs)
        return self.rt.confirm(OWNER, ticket, self.inputs)

    def invoke(self, approval):
        result = self.rt.simulate(OWNER, approval, self.inputs)
        require(self.rt.simulate(OWNER, approval, self.inputs) is result
                and not result.executed, "replayed mock call")
        return result

    def reserved(self):
        return [self.rt.status(h).reserved for h in self.steps]


def exercise(arm, size, index, case):
    with TemporaryDirectory() as directory:
        store = None if arm == "prior" else PolicyStore.provision(Path(directory) / "book")
        limit = 2 if case == "spare" else 1

        def fresh(initial):
            return Client(arm, store, size, index, initial=initial, limit=limit)

        host = fresh(True)
        peer = host if case == "local" else None if case == "restart" else fresh(False)
        warm = 0
        if case in ("quota", "local", "restart", "spare", "unknown"):
            original = api._mock_call

            def interrupt(handle, *args, **kwargs):
                if case == "unknown" and handle is host.steps[index]:
                    raise OSError("interrupted")
                return original(handle, *args, **kwargs)

            with patch.object(api, "_mock_call", interrupt):
                receipt = host.invoke(host.prepare("initial"))
            require(receipt.status == ("unknown" if case == "unknown" else "simulated_only"),
                    "invalid initial attempt")
            warm = receipt.attempted
        if case == "restart":
            del host
            peer = fresh(False)
        approval = peer.prepare("trial")
        if case in ("stop", "resume", "cut", "unrelated"):
            handle = host.handles[-1 if case == "unrelated" else index]
            host.rt.configure(handle, revision=2, audience=(OWNER,) if case == "cut" else (),
                              limit=0 if case == "cut" else limit)
            if case == "resume":
                host.rt.configure(handle, revision=3, audience=(OWNER,), limit=limit)
        if case == "withdraw":
            peer.manager.uninstall(peer.steps[index])
        before = peer.reserved()
        with patch.object(api, "_mock_call", wraps=api._mock_call) as calls:
            try:
                status = peer.invoke(approval).status
            except ValueError as exc:
                status = str(exc)
        receipt = peer.rt.inspect(OWNER, approval.ticket)
        return dict(status=status, warm=warm, before=before, after=peer.reserved(),
                    attempted=receipt.attempted, completed=len(receipt.completed),
                    calls=[call.args[0].provider for call in calls.call_args_list],
                    receipt=receipt.status)


def recovery_control(event):
    """Offline negative control. Deliberately substitute only closed temporary books."""
    from s90_lanes.capability.quarantine import RecoveryError
    require(event in ("intact", "missing", "foreign", "restored"), "unknown intervention")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "book"
        store = PolicyStore.provision(path)
        client = Client("both", store, 2, 1, initial=True)
        old = path.read_bytes()
        require(client.invoke(client.prepare("initial")).attempted == 2, "no initial use")
        if event == "restored":
            path.write_bytes(old)
        if event in ("missing", "foreign"):
            path.unlink()
        if event == "foreign":
            Client("both", PolicyStore.provision(path), 2, 1, initial=True)
        with patch.object(api, "_mock_call", wraps=api._mock_call) as calls:
            try:
                new = Client("both", store, 2, 1, initial=False)
                result = new.invoke(new.prepare("second")).status
            except RecoveryError:
                result = "unavailable"
            except ValueError as error:
                result = str(error)
        return result, calls.call_count


def expected(arm, size, index, case):
    quota = arm in ("quota", "both")
    warmed = case in ("quota", "local", "restart", "spare", "unknown")
    prior = int(warmed and (quota or case == "local"))
    status = "simulated_only"
    if case == "withdraw":
        status = "invalid or expired capabilities"
    elif case in ("stop", "resume", "cut") and arm in ("revision", "both"):
        status = "superseded shared policy"
    elif case == "local" or (case in ("quota", "restart", "unknown") and quota):
        status = "plan exceeds shared budget" if quota else "plan exceeds budget"
    allowed = status == "simulated_only"
    n = size if allowed else 0
    return dict(status=status, warm=index + 1 if case == "unknown" else size * warmed,
                before=[prior] * size, after=[prior + int(allowed)] * size,
                attempted=n, completed=n, calls=[source(i) for i in range(n)],
                receipt="simulated_only" if allowed else "confirmed")


def cases(smoke):
    if smoke:
        return tuple((2, 1, case) for case in ("clean", "quota", "unknown", "resume"))
    return tuple((size, i, case) for size in (1, 2, 3, 5)
                 for i in range(size) for case in SCENARIOS)


def label(size, index, case):
    return f"{size}/{index}/{case}"


def validate(rows, smoke):
    require(set(rows) == set(ARMS), "incomplete arms")
    roster = cases(smoke)
    for arm, panel_rows in rows.items():
        require(set(panel_rows) == {label(*case) for case in roster}, "scenario mismatch")
        for case in roster:
            row = panel_rows[label(*case)]
            require(paired.encode(row) == paired.encode(expected(arm, *case)),
                    f"shared policy drift {arm} {label(*case)}")


def panel(smoke=False, reverse=False):
    order = cases(smoke)
    rows = {arm: {label(*k): exercise(arm, *k) for k in (order[::-1] if reverse else order)}
            for arm in (ARMS[::-1] if reverse else ARMS)}
    validate(rows, smoke)
    return rows


def counts(smoke):
    return dict.fromkeys(ARMS, 3 if smoke else 72)


def measure(seed, smoke, reverse):
    rows = panel(smoke, reverse)
    times = paired.Timings()
    rounds = counts(smoke)["both"] // 3
    for size in (1, 3, 5):
        with TemporaryDirectory() as tmp:
            labs = {}
            for arm in ARMS:
                store = None if arm == "prior" else PolicyStore.provision(Path(tmp) / arm)
                labs[arm] = Client(arm, store, size, size - 1, initial=True,
                                   limit=rounds, capacity=rounds)
            for i in range(rounds):
                start = (i + seed) % len(ARMS)
                order = ARMS[start:] + ARMS[:start]
                for arm in (order[::-1] if reverse else order):
                    client = labs[arm]
                    receipt = times.measure(arm, lambda: client.invoke(client.prepare(f"op_{i}")))
                    require(receipt.status == "simulated_only" and receipt.attempted == size,
                            "lost legal attempt")
            for client in labs.values():
                require(client.reserved() == [rounds] * size, "wrong total")
    return rows, times.report()


if __name__ == "__main__":
    paired.main(MODULE, META, OUTPUT, files, measure, counts)
