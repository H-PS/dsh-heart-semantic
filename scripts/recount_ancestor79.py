"""Offline ANCESTOR79 audit from per-delivery observations, never importing a decoder."""
from collections import defaultdict
from hashlib import sha256
import json

from scripts import recount_restore77 as prior
from scripts.recount_restore77 import DIR, ROOT, MATERIAL, digest, is_hash, require

PINS = {"controls.json": "9cd52f8518eb386f0a476d5edbb0a3a70b9c46acfc036e3b97e623bb3e8462d3",
        "protocol.md": "2fa5b184fe5f1fff9c9454c6b99f7661029d2677b7f9c2482523b3befd2711a0"}
ARCHIVE = DIR / "ANCESTOR79-results.json"
SCORERS = (*prior.SCORERS, "scripts/audit_ancestor79.py", "scripts/recount_ancestor79.py")
VERSIONS = {"default": 10, "verified": 11}
SIDES = ("allow", "block")


def cases():
    blobs = {k: (DIR / ("ANCESTOR79-" + k)).read_bytes() for k in PINS}
    require({k: sha256(b).hexdigest() for k, b in blobs.items()} == PINS, "changed preregistration")
    controls = {}
    for pair in json.loads(blobs["controls.json"]):
        for side in SIDES:
            rows = pair[side]
            name = pair["name"] + "/" + side
            goal, = [r for r in rows if [r["id"], r["version"]] == pair["target"]]
            require(name not in controls and goal["text"].count(pair["word"]) == 1
                    and rows[-1] == pair["allow"][-1], "ambiguous target or pair")
            controls[name] = dict(rows=rows, word=pair["word"], target=pair["target"],
                                  side=side, kind=pair["kind"])
        a, b = ([r["text"] for r in pair[k] if [r["id"], r["version"]] == pair["target"]] for k in SIDES)
        require(a == b, "unmatched originals")
    require(len(controls) == 36 and sum(len(c["rows"]) for c in controls.values()) == 256,
            "unexpected denominator")
    return controls


def order(i):
    # Balance which arm runs first on each side when rotating between trajectories.
    return tuple(VERSIONS)[::-1] if (i + i//2) % 2 else tuple(VERSIONS)


def expand(raw, views):
    index = raw["view"]
    require(type(index) is int and 0 <= index < len(views), "missing observation")
    return dict(raw, view=views[index])


def verify_step(rows, step, arm):
    prior.inspect_step(rows, step)
    expected = None if step["view"] is None else "report-continuity/" + str(VERSIONS[arm])
    require(step["version"] == expected and is_hash(step["stable"])
            and (step["stable"] == digest(None)) == (expected is None), "unexpected route or digest")
    if step["view"] is None:
        require(step["full"] == digest(None), "control returned a result")


def other_materials(case, view):
    """List non-target sources with IDs and revisions, including any ancestor of the target."""
    rows, target = case["rows"], tuple(case["target"])
    lookup = {(r["id"], r["version"]): r for r in rows}
    ancestors, key = set(), target
    while "reply_to" in lookup[key]:
        key = tuple(lookup[key]["reply_to"])
        require(key not in ancestors, "cyclic reference")
        ancestors.add(key)
    extras = {}
    for arm, positions in view["materials"].items():
        for i in positions:
            source = view["sources"][i]
            key = source["id"], source["version"]
            if key != target:
                extras.setdefault(arm, []).append(dict(source=source, ancestor=key in ancestors))
    return extras


def summarize(controls, endpoints):
    out = {}
    for side in SIDES:
        names = sorted(k for k, c in controls.items() if c["side"] == side)
        groups = sorted({controls[k]["kind"] for k in names})
        arms = {}
        for arm in VERSIONS:
            counts = {f: [k for k in names if f in endpoints[k][arm]] for f in prior.FLAGS}
            by_kind = {}
            for group in groups:
                keys = {k for k in names if controls[k]["kind"] == group}
                by_kind[group] = dict(n=len(keys), **{f: len(keys.intersection(counts[f])) for f in
                    ("visible", "selected", "personal_evidence", "life", *MATERIAL)})
            conditional = {f: sorted(set(counts[f]).intersection(counts["personal_evidence"])) for f in MATERIAL}
            arms[arm] = dict(counts=counts, by_kind=by_kind, with_evidence=conditional)
        changes = {}
        for field in MATERIAL:
            a, b = (set(arms[arm]["counts"][field]) for arm in VERSIONS)
            changes[field] = dict(gained=sorted(b-a), lost=sorted(a-b))
        out[side] = dict(n=len(names), changes=changes, **arms)
    return out


def recount(runs, views):
    controls = cases()
    require(runs.keys() == controls.keys(), "missing trajectory")
    costs = {arm: defaultdict(list) for arm in VERSIONS}
    sizes = defaultdict(list)
    endpoints, extras, errors = {}, {}, {}
    seen = set()
    for i, (name, case) in enumerate(controls.items()):
        run, rows = runs[name], case["rows"]
        require(run.keys() == {"order", *VERSIONS} and run["order"] == list(order(i)), "wrong arm order")
        endpoints[name] = {}
        stable = {}
        for arm in VERSIONS:
            data = run[arm]
            live = data["live"]
            require(len(live) == len(rows), "missing delivery")
            require(type(data["size"]) is int and data["size"] > 0 and is_hash(data["pin"]), "bad checkpoint")
            sizes[arm].append(data["size"])
            for key in ("checkpoint", "restore", "switched"):
                require(data[key][2] == 0, "decode in checkpoint operation")
                costs[arm][key].append(data[key])
            if data["switch_result"] != "ContractError":
                errors.setdefault(name, []).append("policy_switch/" + arm)
            for n, raw in enumerate([*live, data["restored"]], 1):
                restored = n > len(rows)
                step = expand(raw, views)
                seen.add(raw["view"])
                verify_step(rows[:n], step, arm)
                path = "restored" if restored else "live"
                costs[arm][path].append(step["cost"])
                if not restored and step["cost"][2]:
                    costs[arm]["decoded"].append(step["cost"])
                if n == len(rows):
                    costs[arm]["terminal"].append(step["cost"])
                view = step["view"]
                stable.setdefault(arm, []).append((step["stable"], digest(None if view is None else {
                    k: v for k, v in view.items() if k not in ("materials", "contexts")})))
                if view is not None and not restored:
                    other = other_materials(case, view)
                    if other:
                        extras.setdefault(name, {}).setdefault(arm, {})[str(n)] = other
            if any(live[-1][k] != data["restored"][k] for k in ("view", "full", "stable", "version")):
                errors.setdefault(name, []).append("restore/" + arm)
            terminal = expand(live[-1], views)["view"]
            endpoints[name][arm] = prior.flags(rows, case["target"], case["word"], terminal)
        changed = [n for n, (a, b) in enumerate(zip(*stable.values(), strict=True), 1) if a != b]
        if changed:
            errors.setdefault(name, []).append(dict(nonmaterial=changed))
    require(seen == set(range(len(views))) and len(views) == len(set(map(digest, views))),
            "duplicated or unused projection")
    return dict(scores=summarize(controls, endpoints), failures=errors, other_materials=extras,
                bytes={k: [min(v), max(v)] for k, v in sizes.items()},
                timing={k: {op: prior.stats(samples) for op, samples in v.items()} for k, v in costs.items()})


def verify(record):
    header = record["header"]
    require(record["header_digest"] == digest(header) and header["pins"] == PINS
            and header["runs"] == digest(record["runs"]) and header["views"] == digest(record["views"])
            and type(header["generated"]) is int and header["generated"] == 0
            and type(header["peak_kib"]) is int and header["peak_kib"] > 0, "corrupt measurements")
    files = header["files"]
    require(prior.RUNTIME | {"s90_lanes/integration/association.py"} <= files.keys()
            and all(map(is_hash, files.values()))
            and all(files.get(f) == sha256((ROOT / f).read_bytes()).hexdigest() for f in SCORERS),
            "missing runtime or changed scorer")
    require(digest(recount(record["runs"], record["views"])) == digest(record["result"]), "recount failed")


if __name__ == "__main__":
    raw = ARCHIVE.read_bytes()
    verify(json.loads(raw))
    print("ANCESTOR79 verified", sha256(raw).hexdigest())
