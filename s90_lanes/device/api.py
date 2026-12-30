"""Serialized, in-memory panel simulator. The fixture controls time, grants and sensor inputs."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from weakref import WeakKeyDictionary

# Closed vocabulary. Only typed scalar readings cross the perception boundary.
KINDS = {"power": "bool", "mute": "bool", "level": "int[0,100]"}
Value = bool | int


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _natural(value):
    return type(value) is int and value >= 0


def _valid(kind, value):
    if KINDS[kind] == "bool":
        return type(value) is bool
    return _natural(value) and value <= 100


@dataclass(frozen=True, slots=True)
class Region:
    left: int
    top: int
    right: int
    bottom: int

    def __post_init__(self):
        edges = self.left, self.top, self.right, self.bottom
        _check(all(map(_natural, edges)) and self.left < self.right and self.top < self.bottom,
               "invalid half-open rectangle")

    def contains(self, other):
        return (type(other) is Region and self.left <= other.left and self.top <= other.top
                and self.right >= other.right and self.bottom >= other.bottom)


@dataclass(frozen=True, slots=True)
class Control:
    kind: str
    version: int
    box: Region
    sensitive: bool = False

    def __post_init__(self):
        _check(type(self.kind) is str and self.kind in KINDS and _natural(self.version)
               and type(self.sensitive) is bool and type(self.box) is Region, "invalid control")


class _WindowInstance:
    __slots__ = ()


@dataclass(frozen=True, slots=True)
class Panel:
    """Construct a new simulated window. Use replace only for a continuing window."""

    window: int
    revision: int
    bounds: Region
    controls: tuple[Control, ...]
    _instance: _WindowInstance = field(default_factory=_WindowInstance, kw_only=True,
                                       repr=False, compare=False)

    def __post_init__(self):
        _check(type(self._instance) is _WindowInstance and _natural(self.window)
               and _natural(self.revision) and type(self.bounds) is Region
               and type(self.controls) is tuple and 1 <= len(self.controls) <= len(KINDS),
               "invalid panel")
        for i, control in enumerate(self.controls):
            _check(type(control) is Control and self.bounds.contains(control.box), "outside panel")
            a = control.box
            for prior in self.controls[:i]:
                b = prior.box
                _check(prior.kind != control.kind and (a.right <= b.left or b.right <= a.left
                       or a.bottom <= b.top or b.bottom <= a.top), "ambiguous control")


@dataclass(frozen=True, slots=True)
class Lease:
    device: int
    owner: int
    epoch: int
    window: int
    revision: int
    region: Region
    expires: int
    simulate: bool


@dataclass(frozen=True, slots=True)
class Snapshot:
    device: int
    window: int
    revision: int
    epoch: int
    sequence: int
    region: Region
    captured: int
    expires: int
    readings: tuple[tuple[str, Value | None], ...]
    changed: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Plan:
    epoch: int
    revision: int
    window: int
    target_revision: int
    steps: tuple[tuple[str, Value], ...]
    done: int = 0


@dataclass(frozen=True, slots=True)
class Approval:
    epoch: int
    plan_revision: int
    index: int
    before_sequence: int


@dataclass(frozen=True, slots=True, weakref_slot=True, eq=False)
class Attempt:
    """Only the original ticket identifies a receipt, never a copy of its fields."""
    approval: Approval
    number: int


@dataclass(frozen=True, slots=True)
class InvariantIssue:
    """First missing reading or first contradiction, with no raw sensor data."""
    kind: str
    held: bool | None
    reference: int
    observed: int


@dataclass(frozen=True, slots=True)
class Verdict:
    number: int
    status: str
    proven_steps: int
    observed_sequence: int | None
    # One entry for the target and every required in-scope invariant.
    checks: tuple[tuple[str, bool | None], ...]
    issues: tuple[InvariantIssue, ...] = ()


@dataclass(frozen=True, slots=True)
class Skill:
    version: int
    target_revision: int
    # Parameter name (control semantics), control version and allowed input type.
    parameters: tuple[tuple[str, int, str], ...]


@dataclass(frozen=True, slots=True)
class _SkillBinding:
    template: Skill
    owner: int
    window: int
    epoch: int
    instance: _WindowInstance
    boxes: tuple[Region, ...]


class Simulator:
    """One serialized device per instance. Its live state stays in the issuing process."""

    def __init__(self, device: int, *, retention=3):
        _check(_natural(device) and _natural(retention) and retention > 0, "invalid device")
        self._pid = os.getpid()
        self._device, self._retention = device, retention
        self._time = self._epoch = self._sequence = self._revision = self._count = 0
        self._panel = self._skill = None
        self._state = "offline"
        self._clear()

    def __getstate__(self):
        # Copying the holder would duplicate otherwise identity-bound permissions.
        raise TypeError("a live simulator cannot be copied or serialized")

    def _require_owner(self):
        # Fork inherits references without calling the copy protocol.
        _check(self._pid == os.getpid(), "simulator belongs to another process")

    def _clear(self):
        self._lease = self._snapshot = self._plan = self._approval = self._anchor = None
        self._from_skill = False
        self._pending = None
        self._issues: dict[str, InvariantIssue] = {}
        self._receipts: WeakKeyDictionary[Attempt, Verdict] = WeakKeyDictionary()
        self._phase = "idle"

    @property
    def status(self):
        self._require_owner()
        return {"state": self._state, "phase": self._phase, "simulated_attempts": self._count,
                "retained_frames": len({id(f) for f in (self._snapshot, self._anchor) if f is not None})}

    def connect(self, panel):
        self._require_owner()
        _check(self._state == "offline" and type(panel) is Panel, "cannot connect")
        self._panel, self._state = panel, "ready"

    def disconnect(self):
        self._require_owner()
        self._clear()
        self._panel = None
        if self._state != "stopped":
            self._state = "offline"

    def emergency_stop(self):
        self._require_owner()
        self._clear()
        self._state = "stopped"

    def reset(self):
        self._require_owner()
        _check(self._state == "stopped", "not stopped")
        self._panel, self._state = None, "offline"

    def takeover(self):
        self._require_owner()
        _check(self._state in ("ready", "leased"), "not connected")
        self._clear()
        self._state = "manual"

    def grant(self, owner, region, *, ttl, simulate=False):
        self._require_owner()
        _check(self._state == "ready" and _natural(owner) and self._panel.bounds.contains(region)
               and _natural(ttl) and ttl > 0 and type(simulate) is bool, "invalid grant")
        self._epoch += 1
        self._lease = Lease(self._device, owner, self._epoch, self._panel.window,
                            self._panel.revision, region, self._time + ttl, simulate)
        self._state = "leased"
        return self._lease

    def _active(self, lease):
        self._require_owner()
        _check(self._state == "leased" and lease is self._lease, "inactive lease")

    def revoke(self, lease):
        self._active(lease)
        self._clear()
        self._state = "ready"

    def transfer(self, lease, owner):
        """Transfer only the remaining observation scope. Simulation needs a fresh grant."""
        self._active(lease)
        _check(_natural(owner) and owner != lease.owner, "invalid owner")
        self.revoke(lease)
        return self.grant(owner, lease.region, ttl=lease.expires - self._time)

    def advance(self, ticks=1):
        self._require_owner()
        _check(_natural(ticks), "invalid clock increment")
        self._time += ticks
        if self._lease and self._time >= self._lease.expires:
            self.revoke(self._lease)
        if self._snapshot and self._time >= self._snapshot.expires:
            self._snapshot = None
        if self._anchor and self._time >= self._anchor.expires:
            if self._pending:
                self.verify(self._lease, self._pending, None)
            else:
                self._anchor = self._approval = None
                self._phase = "unknown" if self._plan.done else "preview"

    def _visible(self, region):
        return {c.kind: c.version for c in self._panel.controls
                if not c.sensitive and region.contains(c.box)}

    def sample(self, lease, panel, region, readings):
        """Trusted fixture supplies only requested controls. Masked values are never inspected."""
        self._active(lease)
        _check(panel is self._panel and lease.region.contains(region), "unapproved source")
        allowed = {c.kind for c in panel.controls if region.contains(c.box)}
        _check(type(readings) is dict and all(type(k) is str for k in readings)
               and readings.keys() <= allowed, "invalid sensor scope")
        values = {k: readings.get(k) for k in self._visible(region)}
        _check(all(v is None or _valid(k, v) for k, v in values.items()), "invalid reading")
        old = self._snapshot
        prior = dict(old.readings) if old and old.region == region else {}
        changed = tuple(k for k, v in values.items() if k not in prior or v != prior[k])
        self._sequence += 1
        self._snapshot = Snapshot(lease.device, lease.window, lease.revision, lease.epoch,
                                  self._sequence, region, self._time,
                                  min(lease.expires, self._time + self._retention),
                                  tuple(values.items()), changed)
        self._monitor(self._snapshot)
        return self._snapshot

    def invariant_issues(self, lease):
        """Lease-scoped explanation, including interruptions between attempts."""
        self._active(lease)
        return tuple(self._issues.values())

    def _supports_prefix(self, values):
        return None not in values.values() and all(
            values[kind] == target for kind, target in self._plan.steps[:self._plan.done])

    def _monitor(self, frame):
        """Check only controls covered by this sample, at most once per control."""
        if self._phase == "confirmed":
            self._approval = None
            self._phase = "preview"
            if not self._plan.done:
                self._anchor = None
        if self._anchor is None:
            return
        # During an attempt only its target may change. Between attempts,
        # non-goal controls stay stable. Goal values are checked at confirm.
        mutable = ({self._plan.steps[self._plan.done][0]} if self._pending
                   else set(dict(self._plan.steps)))
        reference = dict(self._anchor.readings)
        for key, value in frame.readings:
            if key in mutable or value == reference[key]:
                continue
            held = None if value is None else False
            prior = self._issues.get(key)
            if prior is None or (prior.held is None and held is False):
                self._issues[key] = InvariantIssue(key, held, self._anchor.sequence, frame.sequence)
        if self._pending:
            return
        if self._issues:
            self._phase = "partial" if any(i.held is False for i in self._issues.values()) else "unknown"
            self._anchor = None
        elif frame.region == self._lease.region and self._supports_prefix(dict(frame.readings)):
            self._anchor = frame

    def _steps(self, lease, goal):
        permitted = self._visible(lease.region)
        _check(type(goal) is dict and 0 < len(goal) <= len(permitted)
               and all(type(k) is str and k in permitted and _valid(k, v)
                       for k, v in goal.items()), "invalid goal")
        return tuple(goal.items())

    def preview(self, lease, goal):
        self._active(lease)
        _check(self._phase in ("idle", "complete"), "previous plan unresolved")
        steps = self._steps(lease, goal)
        self._revision += 1
        self._issues.clear()
        self._phase = "preview"
        self._from_skill = False
        self._plan = Plan(lease.epoch, self._revision, lease.window, lease.revision, steps)
        return self._plan

    def _current(self, lease, plan, *phases):
        self._active(lease)
        _check(plan is not None and plan is self._plan and self._phase in phases, "stale plan")

    def pause(self, lease, plan):
        self._current(lease, plan, "preview", "confirmed")
        self._approval = None
        if not plan.done:
            self._anchor = None
        self._phase = "paused"

    def revise(self, lease, plan, goal):
        """Resume as preview, preserving exactly the verified prefix."""
        self._current(lease, plan, "paused")
        steps = self._steps(lease, goal)
        _check(len(steps) > plan.done and steps[:plan.done] == plan.steps[:plan.done],
               "verified prefix changed")
        self._revision += 1
        self._plan = replace(plan, revision=self._revision, steps=steps)
        self._phase = "preview"
        return self._plan

    def confirm(self, lease, plan, before):
        self._current(lease, plan, "preview")
        _check(lease.simulate and before is not None and before is self._snapshot
               and before.region == lease.region, "fresh scoped observation required")
        values = dict(before.readings)
        key, goal = plan.steps[plan.done]
        _check(self._supports_prefix(values) and values[key] != goal, "invalid precondition")
        self._anchor = before
        self._phase = "confirmed"
        self._approval = Approval(lease.epoch, plan.revision, plan.done, before.sequence)
        return self._approval

    def simulate(self, lease, approval):
        """Record a single simulated attempt. There is no command or external dispatch."""
        self._active(lease)
        _check(self._phase == "confirmed" and approval is self._approval
               and self._anchor is self._snapshot, "invalid confirmation")
        self._count += 1
        self._pending = Attempt(approval, self._count)
        self._phase = "pending"
        self._approval = None
        return self._pending

    def verify(self, lease, attempt, after):
        """Missing evidence is terminal unknown. A duplicate returns the first verdict."""
        self._active(lease)
        _check(type(attempt) is Attempt, "invalid attempt")
        verdict = self._receipts.get(attempt)
        if verdict is not None:
            return verdict
        _check(attempt is self._pending, "unknown attempt")
        plan = self._plan
        key, target = plan.steps[plan.done]
        observed = {}
        if after is not None:
            _check(after is self._snapshot and after.region == lease.region
                   and after.sequence > attempt.approval.before_sequence, "unbound evidence")
            observed = dict(after.readings)
        expected = dict(self._anchor.readings)
        expected[key] = target
        checks = {k: None if observed.get(k) is None else observed[k] == v
                  for k, v in expected.items()}
        checks.update((key, issue.held) for key, issue in self._issues.items())
        if None in checks.values():
            state = "unknown"
        elif not all(checks.values()):
            state = "partial" if plan.done or checks[key] else "failed"
        else:
            self._plan = replace(plan, done=plan.done + 1)
            state = "complete" if self._plan.done == len(plan.steps) else "progress"
        verdict = Verdict(attempt.number, state, self._plan.done,
                          after.sequence if after else None, tuple(checks.items()),
                          self.invariant_issues(lease))
        self._receipts[attempt] = verdict
        self._pending = None
        self._anchor = after if state == "progress" else None
        self._phase = "preview" if state == "progress" else state
        return verdict

    def current_plan(self, lease):
        self._active(lease)
        return self._plan

    def learn(self, lease):
        self._current(lease, self._plan, "complete")
        versions = self._visible(lease.region)
        params = tuple((k, versions[k], KINDS[k]) for k, _ in self._plan.steps)
        skill = Skill(1, lease.revision, params)
        boxes = {c.kind: c.box for c in self._panel.controls}
        self._skill = _SkillBinding(skill, lease.owner, lease.window, lease.epoch,
                                    self._panel._instance, tuple(boxes[k] for k, _, _ in params))
        return skill

    def forget(self):
        """Retire the template and stop its outstanding steps, preserving lease receipts."""
        self._require_owner()
        self._skill = None
        if not self._from_skill:
            return
        if self._pending is not None:
            # An issued attempt cannot be undone or presumed successful.
            self.verify(self._lease, self._pending, None)
        elif self._phase in ("preview", "paused", "confirmed"):
            self._phase = "partial" if self._plan.done else "idle"
        elif self._phase == "complete":
            self._phase = "idle"
        self._plan = self._approval = self._anchor = None
        self._from_skill = False

    def reuse(self, lease, skill, parameters):
        """Bind a local template to a new grant. Always returns an unconfirmed preview."""
        self._active(lease)
        binding = self._skill
        _check(binding and skill is binding.template and lease.owner == binding.owner
               and lease.epoch > binding.epoch and lease.simulate, "fresh owner grant required")
        versions = self._visible(lease.region)
        _check(lease.window == binding.window and self._panel._instance is binding.instance
               and lease.revision == skill.target_revision
               and skill.version == 1 and all(
            versions.get(k) == v and KINDS[k] == kind for k, v, kind in skill.parameters),
            "incompatible template")
        keys = [k for k, _, _ in skill.parameters]
        boxes = {c.kind: c.box for c in self._panel.controls}
        _check(tuple(boxes[k] for k in keys) == binding.boxes, "moved template target")
        _check(type(parameters) is dict and all(type(k) is str for k in parameters)
               and parameters.keys() == set(keys), "missing or extra parameter")
        plan = self.preview(lease, {k: parameters[k] for k in keys})
        self._from_skill = True
        self._skill = replace(binding, epoch=lease.epoch)
        return plan
