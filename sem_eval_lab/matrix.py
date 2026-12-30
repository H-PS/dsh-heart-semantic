"""Reproducible comparisons of isolated and merged semantic lanes."""
from dataclasses import replace
from itertools import pairwise
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from . import factorial
from .attribution import role_effect
from .lab import compare_scores
from .panel import (BOUNDARIES, CHAIN, ENGINE_PROJECTION, FACADE, PREDICTORS, PROJECTED,
                    R4_PREDICTORS, RANKED)
from .trial import Lane, MergeConflict, _git, trial

BASE = "3ee84e87c884"
PINS = dict(A="c373f8153eb5", B="b7a06e0ce7ca", C="1b4ab7a10334", D="37d2891dfc5f")
PROJECT_PINS = dict(A="662110bab0fa", B="513309ca13ca", C="0836adb21e32", D="651e5b027611")
ROUND4_PINS = dict(A="9818e8adefeb", B="cc93f7310bf5", C="4ee1129a3d6c", D="65104003b0b3")
LINK = ("s88_original", "local_s89_fit88", "local_s89_link87")
CONTROLS = ("external_b", "s90-integrated", "s90-engine", *LINK)
DEFAULT_ROUTES = ("external_b", "s90-integrated", "s90-engine", FACADE)
_PUBLIC_FIELDS = ("dialogues", "predictions", "metrics", "diagnostics", "performance",
                  "false_positives", "source_spans", "pool_sizes", "eligibility",
                  "predictor", "route", "model_bytes", "weights")
PLAN = {
    "base": CONTROLS,
    "A": ("A-joint", "A-source", "A-history", "s90-engine"),
    "B": ("B-aligned", "B-composed", "B-pool", "s90-engine"),
    "C": ("C-boundary", "s90-engine"),
    "D": LINK,
    "AB": ("B-aligned+A-history",),
    "AC": ("C-boundary+A-history",),
    "ABCD": (*CONTROLS, *PREDICTORS),
}
R4_PLAN = {name: tuple(keys) for name, keys in PLAN.items()}
R4_PLAN["B"] += ("B-bind",)
R4_PLAN["C"] += ("C-candidates",)
R4_PLAN["D"] += ("D-joint88",)
R4_PLAN["AB"] += ("B-aligned+A-joint",)
R4_PLAN["AC"] += ("C-boundary+A-joint",)
R4_PLAN["ABCD"] += (*PROJECTED, *R4_PREDICTORS)

_PIN = re.compile(r"[0-9a-f]{12}")


def _pin_card(pins):
    """Validate and copy a complete, short-hash lane card."""
    if not isinstance(pins, dict) or set(pins) != set(PINS):
        raise ValueError("expected an accepted pin for each lane")
    if any(type(pin) is not str or not _PIN.fullmatch(pin) for pin in pins.values()):
        raise ValueError("lane pins must be 12-digit lowercase commit hashes")
    return dict(pins)


def build_plan(*, project=False, previous=False, all_versions=False, round4=False,
               previous_public=None, chain=False, defaults=False):
    """Build an isolated presence study or replay a fixed revision card."""
    if defaults:
        if any((project, previous, all_versions, round4, chain)):
            raise ValueError("default routes use one lane card and a business base")
        plan = {group or "base": DEFAULT_ROUTES for group in factorial.subsets(factorial.LANES)}
        # Keep explicit projections and D's local paths separate from the default routes.
        for name in ("A", "ABCD"):
            plan[name] += ("A-joint", ENGINE_PROJECTION)
        for name in ("base", "D", "ABCD"):
            plan[name] += LINK
        return plan
    template = R4_PLAN if round4 else PLAN
    plan = {name: tuple(keys) for name, keys in template.items()}
    if chain:
        if not round4:
            raise ValueError("chained APIs require round4")
        plan["BC"] = ("CB-bind",)
        plan["ABC"] = ("CB-bind+A-joint",)
        plan["A"] += (ENGINE_PROJECTION,)
        plan["ABCD"] += (*CHAIN, ENGINE_PROJECTION)
    if project:
        for key in PROJECTED:
            group = "A" + key[0]
            if key not in plan[group]:
                plan[group] += (key,)
        plan["ABCD"] += tuple(key for key in PROJECTED if key not in plan["ABCD"])
    if previous:
        # Original cards lack the public APIs. A second R4 card can replay
        # every route, including both full A projections, on both endpoints.
        if previous_public is None:
            previous_public = round4
        plan["previous"] = plan["ABCD"] if previous_public else PLAN["ABCD"]
    if all_versions:
        if not previous:
            raise ValueError("factorial comparisons require previous pins")
        if round4 and not previous_public:
            raise ValueError("round4 factorial comparisons require two public API cards")
        for group in factorial.subsets(factorial.LANES):
            name = factorial.configuration(group)
            # Reuse the two endpoints. Only the original A lacks project_decoded.
            if name not in plan:
                plan[name] = plan["ABCD" if "A" in group else "previous"]
    return plan


def accepted_lanes(root=Path("/workspace"), pins=None):
    """Resolve the fixed acceptance card or a complete replacement set of pins."""
    pins = _pin_card(PINS if pins is None else pins)
    return {
        name: Lane(name, Path(root) / ("HEART-R73-MERGED-807ACDF" if name == "A"
                                     else f"HEART-R73-SEM-LANE-{name}"),
                   "work/r73-auto-dev" if name == "A" else f"work/r73-sem-lane-{name.lower()}",
                   pins[name])
        for name in PINS
    }


def latest_lanes(root=Path("/workspace")):
    """Pin each named local branch once, before any trial is started."""
    pins = {}
    for name, lane in accepted_lanes(root).items():
        ref = "refs/heads/" + lane.branch
        pins[name] = _git(lane.repo, "rev-parse", "--verify", "--short=12", ref).stdout.strip()
    return accepted_lanes(root, pins)


def _worker_env():
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONNOUSERSITE="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    return env


def _run(tree, keys):
    result = subprocess.run([sys.executable, "-B", "-m", "sem_eval_lab.panel", *keys],
                            cwd=tree, env=_worker_env(), stdout=subprocess.PIPE, check=True)
    return json.loads(result.stdout)


MODULES = ("s90_integrated.test_contract", "s90_integrated.test_baselines",
           "s90_lanes.eval.test_baselines", "sem_eval_lab.test_lab")


def check_modules(tree):
    """Run each controller module separately and export counts and case names only."""
    checks = {}
    for module in MODULES:
        proc = subprocess.run([sys.executable, "-B", "-m", "unittest", "-q", module],
                              cwd=tree, env=_worker_env(), text=True, capture_output=True)
        totals = re.findall(r"^Ran (\d+) tests? in [\d.]+s$", proc.stderr, re.MULTILINE)
        count = int(totals[0]) if len(totals) == 1 else None
        failed = re.findall(r"^(?:FAIL|ERROR): (\w+)", proc.stderr, re.MULTILINE)
        passed = (proc.returncode == 0 and bool(count) and not failed
                  and proc.stderr.rstrip().splitlines()[-1] == "OK")
        checks[module] = dict(rc=proc.returncode, tests=count, failed_cases=failed, passed=passed)
    return checks


def _default_pairs(plan):
    """Same-route comparisons to base and across each single-lane addition."""
    for group in factorial.subsets(factorial.LANES):
        name = group or "base"
        if group:
            for key in plan["base"]:
                if key in plan[name]:
                    yield "base/" + key, name + "/" + key
        if len(group) > 1:
            for lane in group:
                before = group.replace(lane, "")
                for key in DEFAULT_ROUTES:
                    yield before + "/" + key, name + "/" + key
    for name in ("base", "A", "ABCD"):
        prefix = name + "/"
        yield prefix + "external_b", prefix + "s90-integrated"
        yield prefix + "s90-integrated", prefix + FACADE
        if name != "base":
            yield prefix + FACADE, prefix + "A-joint"
            yield prefix + "s90-engine", prefix + ENGINE_PROJECTION
    for name in ("A", "D"):
        for key in plan[name]:
            yield name + "/" + key, "ABCD/" + key


def _pairs(plan):
    if FACADE in plan["base"]:
        yield from _default_pairs(plan)
        return
    # Same route, different code trees.
    for name, keys in plan.items():
        if name.startswith("new-"):
            # Mixed four-way trials are compared along single-lane edges.
            continue
        if name != "ABCD":
            for key in keys:
                yield f"{name}/{key}", f"ABCD/{key}"
        if name not in ("base", "ABCD", "previous"):
            for key in keys:
                if key in CONTROLS:
                    yield f"base/{key}", f"{name}/{key}"
    # Same merged tree, explicit routes or one intervention at a time.
    for key in ("s90-integrated", "s90-engine", "A-joint", "B-aligned", "C-boundary",
                *R4_PREDICTORS):
        yield "ABCD/external_b", f"ABCD/{key}"
    for before, after in (("A-source", "A-joint"), ("A-history", "A-joint"),
                          ("B-composed", "B-aligned"), ("B-pool", "B-aligned"),
                          ("B-aligned", "B-aligned+A-history"),
                          ("C-boundary", "C-boundary+A-history"),
                          ("A-history", "C-boundary+A-history")):
        yield "ABCD/" + before, "ABCD/" + after
    for key in PROJECTED:
        if key in plan["ABCD"]:
            upstream = key.split("+")[0]
            for before in (upstream, upstream + "+A-history", "A-joint"):
                yield "ABCD/" + before, "ABCD/" + key
    if "CB-bind" in plan["ABCD"]:
        yield "ABCD/s90-engine", "ABCD/" + ENGINE_PROJECTION
        for before, after in (("B-bind", "CB-bind"), ("C-boundary", "CB-bind"),
                              ("CB-bind", "CB-bind+A-joint"),
                              ("B-aligned+A-joint", "CB-bind+A-joint"),
                              ("C-boundary+A-joint", "CB-bind+A-joint")):
            yield "ABCD/" + before, "ABCD/" + after


def _ablation_pairs(plan):
    """Compare each A revision to its predecessor, the clean base and the endpoint."""
    edges = list(pairwise(plan))
    edges.extend(("base", name) for name in plan if name != "base")
    edges.extend((name, "A") for name in plan if name != "A")
    for old, new in dict.fromkeys(edges):
        for route in DEFAULT_ROUTES:
            yield f"{old}/{route}", f"{new}/{route}"
    if RANKED in plan["A"]:
        yield "base/s90-engine", "A/" + RANKED
        yield "A/" + RANKED, "A/" + BOUNDARIES
        yield "A/" + BOUNDARIES, "A/s90-engine"
        yield "A/" + RANKED, "A/s90-engine"


def summarize(panels, plan=PLAN, *, ablation=False):
    """Refuse mismatched protocols, arm sets, budgets or ordered dialogue inputs."""
    if "base" not in panels or not panels.keys() <= plan.keys():
        raise ValueError("missing base or unexpected trial")
    protocol = panels["base"]["protocol"]
    count = protocol["counts"]["samples"]
    reference = panels["base"]["arms"]["external_b"]
    arms, budgets, routes = {}, {}, {}
    for name, panel in panels.items():
        if (protocol["split"] != "dev" or panel["protocol"] != protocol
                or set(panel["arms"]) != set(plan[name])):
            raise ValueError(f"{name}: inconsistent evaluation protocol or arms")
        for key, arm in panel["arms"].items():
            calls = arm["performance"]["predictor_calls"]
            if (arm["dialogues"] != reference["dialogues"] or type(calls) is not int or calls != count
                    or arm["metrics"]["samples"] != count or arm["metrics"]["turns"] != protocol["counts"]["turns"]
                    or len(arm["family_counts"] or ()) != protocol["counts"]["families"]
                    or len(arm["outcomes"]) != protocol["counts"]["roles"]):
                raise ValueError(f"{name}/{key}: unmatched dialogues or call count")
            upstream = key.split("+")[0]
            budget = (arm.get("weights"), arm.get("model_bytes"))
            if (not isinstance(budget[0], dict) or not budget[0]
                    or type(budget[1]) is not int or budget[1] <= 0
                    or budgets.setdefault(upstream, budget) != budget):
                raise ValueError(f"{name}/{key}: missing or changed upstream weights")
            route = (arm.get("predictor"), arm.get("route"))
            if routes.setdefault(key, route) != route:
                raise ValueError(f"{name}/{key}: inconsistent predictor or route")
            arms[f"{name}/{key}"] = arm
        if "C-candidates" in panel["arms"] and "CB-bind" in panel["arms"]:
            reference_pool = panel["arms"]["C-candidates"]["pools"].get("predicate")
            if reference_pool is None or any(panel["arms"][key]["pools"].get("predicate") != reference_pool
                                             for key in CHAIN):
                raise ValueError(f"{name}: chained candidates differ from C proposal control")
        if RANKED in panel["arms"]:
            pool = panel["arms"]["s90-engine"]["pools"].get("predicate")
            if pool is None or any(panel["arms"][key]["pools"].get("predicate") != pool
                                   for key in (RANKED, BOUNDARIES)):
                raise ValueError(f"{name}: A controls changed predicate proposal spans")
    comparisons = []
    for before, after in (_ablation_pairs(plan) if ablation else _pairs(plan)):
        if before in arms and after in arms:
            left, right = arms[before], arms[after]
            diff = compare_scores(left, right)
            if ablation:
                diff["role_effect"] = role_effect(left, right)
            comparisons.append(dict(before=before, after=after,
                                    same_projection=left["predictions"] == right["predictions"], **diff))
    complete = panels.keys() == plan.keys()
    intact = complete and all(arms[f"{name}/{key}"]["predictions"] == reference["predictions"]
                              for name, keys in plan.items() if "external_b" in keys
                              for key in ("external_b", "s90-integrated"))
    return dict(complete=complete, default_intact=intact if complete else None,
                protocol=protocol, comparisons=comparisons,
                arms={key: {k: arm[k] for k in _PUBLIC_FIELDS if k in arm} for key, arm in arms.items()})


def _lab_only(repo, head):
    return (isinstance(head, str) and _PIN.fullmatch(head)
            and not _git(repo, "merge-base", "--is-ancestor", BASE, head, check=False).returncode
            and not _git(repo, "diff", "--quiet", BASE, head, "--", ".", ":!sem_eval_lab/", check=False).returncode)


def _run_trials(repo, head, plan, selections, verify, *, ablation=False):
    panels, conflicts, checks = {}, {}, {}
    for name, keys in plan.items():
        try:
            with trial(repo, head, selections[name]) as tree:
                panels[name] = _run(tree, keys)
                if verify and not name.startswith("new-"):
                    # Keep integration regressions visible even when dev scoring succeeds.
                    checks[name] = check_modules(tree)
        except MergeConflict as exc:
            conflicts[name] = dict(lane=exc.lane, paths=exc.paths, aborted=True)
    result = dict(summarize(panels, plan, ablation=ablation), lab=head, base=BASE, plan=plan,
                  conflicts=conflicts, allow_external_ready=False)
    if verify:
        result["checks"] = checks
        result["checks_passed"] = all(
            name in checks and set(checks[name]) == set(MODULES)
            and all(check["passed"] for check in checks[name].values())
            for name in plan if not name.startswith("new-"))
    return result


def ablate_a(repo, head, *, root=Path("/workspace"), pin=None, via=(), stages=False, verify=False):
    """Hold the business tree fixed. Each scratch clone receives at most one A pin."""
    if not _lab_only(repo, head):
        raise ValueError("expected a lab-only descendant of the business baseline")
    lane = accepted_lanes(root)["A"]
    if pin is None:
        pin = _git(lane.repo, "rev-parse", "--verify", "--short=12", "refs/heads/" + lane.branch).stdout.strip()
    pins = (*via, pin)
    if (any(type(p) is not str or not _PIN.fullmatch(p) for p in pins)
            or len(set(pins)) != len(pins)
            or any(_git(lane.repo, "merge-base", "--is-ancestor", old, new, check=False).returncode
                   for old, new in pairwise(pins))):
        raise ValueError("expected distinct A pins in ancestry order")
    sequence = {"base": None, **{f"A{i}": p for i, p in enumerate(pins[:-1], 1)}, "A": pin}
    plan = dict.fromkeys(sequence, DEFAULT_ROUTES)
    if stages:
        plan["A"] += (RANKED, BOUNDARIES)
    selections = {name: [replace(lane, commit=p)] if p else [] for name, p in sequence.items()}
    result = _run_trials(repo, head, plan, selections, verify, ablation=True)
    if result["complete"]:
        # The public no-config API has its own contract and may differ from
        # external_b. Check its stability against its own clean control.
        arms = result["arms"]
        result["facade_intact"] = all(arms[f"{name}/{FACADE}"]["predictions"]
                                      == arms[f"base/{FACADE}"]["predictions"] for name in sequence)
    else:
        result["facade_intact"] = None
    return dict(result, a_sequence=sequence, accepted={"A": pin})


def experiment(repo, head, lanes, *, project=False, previous=None, all_versions=False, round4=False,
               chain=False, verify=False, defaults=False):
    """Run independent trials. A merge conflict blocks only its own configuration."""
    def valid(card):
        return (set(card) == set(PINS)
                and all(card[name].name == name and _PIN.fullmatch(card[name].commit)
                        for name in PINS))

    if not valid(lanes) or (previous is not None and not valid(previous)) or not _lab_only(repo, head):
        raise ValueError("expected a lab-only descendant of the business baseline and ordered lane identities")
    public = bool(round4 and previous and all(
        previous[k].commit not in (PINS[k], PROJECT_PINS[k]) for k in PINS))
    plan = build_plan(project=project, previous=previous is not None,
                      all_versions=all_versions, round4=round4, previous_public=public, chain=chain,
                      defaults=defaults)
    cards = factorial.version_grid(previous, lanes) if all_versions else {}
    selections = {}
    for name in plan:
        if name in cards:
            selections[name] = list(cards[name].values())
        elif name == "previous":
            selections[name] = [previous[lane] for lane in "ABCD"]
        else:
            selections[name] = [] if name == "base" else [lanes[lane] for lane in name]
    result = dict(_run_trials(repo, head, plan, selections, verify),
                  accepted={name: lane.commit for name, lane in lanes.items()},
                  previous={name: lane.commit for name, lane in (previous or {}).items()},
                  round4=round4, chain=chain)
    if defaults:
        result["presence"] = factorial.analyze(result["arms"], DEFAULT_ROUTES, presence=True)
    if all_versions:
        result["versions"] = {name: {k: lane.commit for k, lane in card.items()}
                              for name, card in cards.items()}
        fixed = set(plan["ABCD"]) - set(plan["previous"])
        result["factorial"] = factorial.analyze(result["arms"], plan["ABCD"], fixed)
    return result
