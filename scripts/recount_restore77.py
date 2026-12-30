"""Replay RESTORE77 from frozen synthetic rows and observations using only the standard library."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "reports/s90-final/v3"
PINS = {"controls.json": "008098b0eed7833bb530cbdda7b1ee8fe621b813f6ebb79d99672c02221897b4",
        "protocol.md": "5ad6688ff6e6cfb5fcd2ce4ae0e5eef5e833276a6f969f605a5dd0a5324990a1"}
SCORERS = tuple("scripts/" + name + ".py" for name in
                ("audit_modal66", "audit_personal70", "audit_transfer71", "audit_clause75",
                 "audit_restore77", "recount_restore77"))
RUNTIME = {"s90_lanes/integration/" + module + ".py"
           for module in ("report_journal", "report_checkpoint", "views56", "shadow", "api")}
SIDES = ("restricted", "allowed")
PATHS = ("live", "cold", "restored")
MATERIAL = ("pas", "recall", "shadow", "bounded")
FLAGS = ("visible", "invisible", "selected", "unrecognized", "eligible", "ineligible", "covered",
         "unknown", "vetoed", "life", "personal_evidence", *MATERIAL)
PROBES = {"digest", "damaged", "scope", "subject", "policy", "changed", "owner", "hole", "version"}


def require(truth, message):
    if not truth:
        raise ValueError(message)


def digest(value):
    data = json.dumps(value, separators=(",", ":"), sort_keys=True, ensure_ascii=False, allow_nan=False)
    return sha256(data.encode()).hexdigest()


def is_hash(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def cases():
    materials = {}
    for name, pin in PINS.items():
        raw = (DIR / ("RESTORE77-" + name)).read_bytes()
        require(sha256(raw).hexdigest() == pin, "changed preregistration")
        materials[name] = raw
    return {pair["name"] + "/" + side: (pair[side], pair["target"], pair["word"], side)
            for pair in json.loads(materials["controls.json"]) for side in SIDES}


def project(rows):
    """Follow each reply back to its root, testing the latest version at every hop."""
    latest = {}
    for i, row in enumerate(rows):
        previous = latest.get(row["id"])
        require(row["version"] == (1 if previous is None else rows[previous]["version"] + 1),
                "missing revision")
        latest[row["id"]] = i
    window, dependencies = [], []
    for i in sorted(latest.values()):
        row, pos, chain = rows[i], i, []
        while True:
            ancestor = rows[pos]
            if ancestor.get("withdrawn"):
                break
            chain.append(pos)
            if "reply_to" not in ancestor:
                approved = all(rows[n]["speaker"] == "user" and
                               (n == len(rows)-1 or rows[n]["allow_context"]) for n in chain)
                window.append(row if approved else None)
                dependencies.append(set(chain[1:]))
                break
            mid, revision = ancestor["reply_to"]
            parent = latest[mid]
            if parent >= pos or rows[parent]["version"] != revision:
                break
            pos = parent
    require(len(window) <= 50, "outside the preregistered window")
    return window, dependencies


def ref(row):
    return {name: row[name] for name in ("id", "speaker", "version")} if row else None


def text_at(window, span):
    i, start, stop = span
    require(all(type(n) is int for n in span) and 0 <= i < len(window) and window[i], "invisible turn")
    data = window[i]["text"].encode("utf-16-le")
    require(0 <= start < stop <= len(data)//2, "invalid span")
    return data[2*start:2*stop].decode("utf-16-le")


def inspect_evidence(rows, window, ancestry, view):
    """Match admissions from vetoes and reconstruct all predicate and argument witnesses."""
    life, admitted, args = set(), {}, {}
    for (p, eligible, reasons), arguments in zip(view["decisions"], view["arguments"], strict=True):
        text_at(window, p)
        key = tuple(p)
        require(key not in args and type(eligible) is bool and (eligible or reasons)
                and type(reasons) is list and len(reasons) == len(set(reasons))
                and all(type(s) is str and s.strip() for s in reasons), "invalid event decision")
        args[key] = Counter()
        for role, span in arguments:
            text_at(window, span)
            require(span[0] <= p[0], "future argument")
            args[key][role, tuple(span)] += 1
        if "outside_life" not in reasons:
            life.add(key)
        if not reasons:
            admitted[key] = args[key]
    require(Counter(map(tuple, view["life"])) == Counter(life)
            and Counter(map(tuple, view["personal_evidence"])) == Counter(admitted.keys()), "wrong admissions")
    for pred, evidence in zip(view["personal_evidence"], view["evidence"], strict=True):
        text_at(window, pred)
        require(digest(evidence["source"]) == digest(ref(window[pred[0]])), "changed predicate source")
        arguments, positions = Counter(), {pred[0]}
        for role, span, source in evidence["arguments"]:
            text_at(window, span)
            require(digest(source) == digest(ref(window[span[0]])), "changed argument source")
            arguments[role, tuple(span)] += 1
            positions.add(span[0])
        require(arguments == admitted[tuple(pred)] and all(window[i]["allow_context"] for i in positions),
                "unapproved or changed evidence")
        parents = set().union(*(ancestry[i] for i in positions))
        require(digest(evidence["dependencies"]) == digest([ref(rows[n]) for n in sorted(parents)]),
                "changed reply ancestry")
    for link in view["links"]:
        text_at(window, link["content"])
        if link["origin"] is not None:
            text_at(window, link["origin"])


def inspect_material(window, view):
    require(view["materials"].keys() == view["contexts"].keys() == set(MATERIAL), "missing arm")
    for arm, turns in view["materials"].items():
        context = view["contexts"][arm]
        require(len(turns) == len(set(turns)) <= 3
                and all(type(i) is int and 0 <= i < len(window)-1 and window[i] for i in turns),
                "invisible material")
        texts = [window[i]["text"] for i in turns]
        refs = None if arm == "pas" else [ref(window[i]) for i in turns]
        require(context["texts"] == list(map(digest, texts)) and digest(context["sources"]) == digest(refs)
                and type(context["used"]) is int
                and 2*context["used"] == len("".join(texts).encode("utf-16-le")) <= 256, "changed material")
        for turn, link in zip(turns, context["links"], strict=True):
            if arm == "recall":
                require(link["basis"] == "lexical", "wrong recall basis")
                continue
            for suffix in ("", "_action") if link["basis"] == "same_method" else ("",):
                left, right = link["earlier" + suffix], link["now" + suffix]
                require(text_at(window, left) == text_at(window, right)
                        and left[0] == turn and right[0] == len(window)-1, "invalid association")


def inspect_step(rows, step, replay=False):
    current, view = rows[-1], step["view"]
    visible = current["speaker"] == "user" and not current.get("withdrawn")
    require(is_hash(step["full"]) and (step["full"] != digest(None)) == visible == (view is not None)
            and (step["cost"][2] == int(visible) or replay and step["cost"][2] == 0), "wrong delivery")
    if visible:
        window, ancestry = project(rows)
        require(is_hash(view["core"]) and digest(view["sources"]) == digest(list(map(ref, window)))
                and view["current"] == digest({"speaker": "user", "text": current["text"]}), "stale source")
        inspect_evidence(rows, window, ancestry, view)
        inspect_material(window, view)


def flags(rows, target, word, view):
    window, _ = project(rows)
    for i, row in enumerate(window):
        if row and [row["id"], row["version"]] == target:
            break
    else:
        return {"invisible"}
    raw, anchor = (s.encode("utf-16-le") for s in (row["text"], word))
    offset, = [n for n in range(0, len(raw), 2) if raw.startswith(anchor, n)]
    p = [i, offset//2, (offset + len(anchor))//2]
    result = {"visible"}
    for pred, ok, reasons in view["decisions"]:
        if pred == p:
            result.update(("selected", "eligible" if ok else "ineligible"))
            if reasons:
                result.add("vetoed")
            else:
                result.add("personal_evidence")
            if "outside_life" not in reasons:
                result.add("life")
            break
    else:
        result.add("unrecognized")
    for edge in view["links"]:
        n, left, right = edge["content"]
        if i == n and left <= p[1] and right >= p[2]:
            result.add("covered")
            if edge["reason"].endswith("unknown"):
                result.add("unknown")
    result.update(arm for arm, turns in view["materials"].items() if i in turns)
    return result


def stats(costs):
    n = len(costs)
    require(all(len(c) == 3 and all(type(v) is int for v in c) and min(c[:2]) > 0
                and c[2] in (0, 1) for c in costs), "invalid measurement")
    result = dict(n=n, calls=sum(c[2] for c in costs))
    for idx, name in enumerate(("cpu", "wall")):
        times = sorted(c[idx] for c in costs)
        result[name + "_ms"] = [round(times[(n*q-1)//100]/1e6, 3) for q in (50, 95, 99)]
        result[name + "_rate"] = round(n*1_000_000_000/sum(times), 2)
    return result


def recount(runs):
    controls = cases()
    require(runs.keys() == controls.keys(), "missing trajectory")
    counts = {side: {path: {k: [] for k in FLAGS} for path in PATHS} for side in SIDES}
    costs, sizes = defaultdict(list), []
    failures, differences = {}, {}
    for name in sorted(controls):
        rows, target, word, side = controls[name]
        run = runs[name]
        require(run.keys() == {*PATHS, "replay", "rejections"} and run["rejections"].keys() == PROBES,
                "incomplete controls")
        for probe, result in run["rejections"].items():
            if digest(result) != digest(dict(status="rejected", calls=0, changed=False)):
                failures.setdefault(name, {})[probe] = result
        for path in (*PATHS, "replay"):
            steps = run[path] if path != "replay" else [run[path]]
            lengths = range(1, len(rows)+1) if path in ("live", "restored") else [len(rows)]
            for n, step in zip(lengths, steps, strict=True):
                inspect_step(rows[:n], step, path == "replay")
                costs[path].append(step["cost"])
                if path in ("restored", "replay"):
                    other = run["live"][n-1]
                    if step["full"] != other["full"] or digest(step["view"]) != digest(other["view"]):
                        differences.setdefault(name, []).append(n if path == "restored" else "replay")
                if path == "restored":
                    require(type(step["size"]) is int and step["size"] > 0, "invalid snapshot size")
                    sizes.append(step["size"])
                    for field in ("checkpoint", "restore"):
                        require(step[field][2] == 0, "unexpected inference")
                        costs[field].append(step[field])
                    costs["cycle"].append([sum(x) for x in zip(step["cost"], step["checkpoint"],
                                                              step["restore"], strict=True)])
            if path != "replay":
                for field in flags(rows, target, word, steps[-1]["view"]):
                    counts[side][path][field].append(name)
    return dict(bytes=[min(sizes), max(sizes)], malformed=len(PROBES)*len(controls), failures=failures,
                differences=differences, timing={k: stats(v) for k, v in costs.items()}, counts=counts)


def verify(record):
    header = {k: record[k] for k in ("inputs", "pins", "python", "generated", "peak_kib", "digest")}
    require(digest(header) == record["header_digest"] and digest(record["runs"]) == header["digest"]
            and header["pins"] == PINS and type(header["generated"]) is int and not header["generated"]
            and type(header["peak_kib"]) is int and header["peak_kib"] > 0, "header or observations changed")
    inputs = header["inputs"]
    require(RUNTIME <= inputs.keys() and all(map(is_hash, inputs.values()))
            and all(inputs.get(f) == sha256((ROOT / f).read_bytes()).hexdigest() for f in SCORERS),
            "missing runtime or changed scorers")
    require(digest(recount(record["runs"])) == digest(record["result"]), "independent recount failed")


if __name__ == "__main__":
    archive = (DIR / "RESTORE77-results.json").read_bytes()
    verify(json.loads(archive))
    print("RESTORE77 verified", sha256(archive).hexdigest())
