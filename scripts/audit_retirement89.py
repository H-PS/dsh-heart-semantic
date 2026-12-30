"""Independent prefix audit for report/Life edit retention. Run via python -B -m."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from s90_lanes.affect.session import LivingSession
from s90_lanes.integration import association
from s90_lanes.integration.report_journal import ReportSession


PROTOCOL = Path(__file__).resolve().parents[1] / "reports/s90-final/v3/RETIREMENT89-protocol.md"
DIGEST = "9963b41d652426bc8dc1c9c7ccdaf9c2046f63992eb0866cc56ca71e32e073fa"


def scenarios():
    raw = PROTOCOL.read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("protocol drift")
    for line in raw.decode().splitlines():
        if not line.startswith("|") or line.startswith(("|组", "|-")):
            continue
        group, first, retire, keep, final, target = line.strip("|").split("|")
        for action, cue in (("retire", retire), ("keep", keep)):
            peer = action == "keep" and group == "身份"
            for change in ("withdraw", "amend"):
                for renew in (False, True):
                    def row(key, text, speaker="A", version=1):
                        return dict(scope="room", speaker=speaker, text=text, id=key,
                                    version=version, allow_context=True)
                    author = "B" if peer else "A"
                    edit = (dict(scope="room", speaker=author, id="cue", version=2, withdrawn=True)
                            if change == "withdraw" else row("cue", "稍后再聊。", author, 2))
                    rows = [row("start", first), row("cue", cue, author), edit]
                    if renew:
                        rows.append(row("start", first + "我确认过了。", version=2))
                    rows.append(row("end", final))
                    yield dict(group=group, action=action, change=change, renew=renew,
                               target=target, rows=rows)


def locate(text, word):
    left = len(text[:text.index(word)].encode("utf-16-le")) // 2
    return [left, left + len(word.encode("utf-16-le")) // 2]


def project(out, rows, target):
    if not out or not out.get("authorized", True) or not out.get("healthy", True):
        return None
    # These fixtures have neither reply dependencies nor expiry. Rebuild the
    # host window independently. Superseded and withdrawn versions disappear,
    # whereas a peer still takes one slot with a masked source.
    heads = {row["id"]: row for row in rows}
    visible = [row for row in rows if heads[row["id"]] is row and not row.get("withdrawn")][-50:]
    slot, current = next((i, row) for i, row in enumerate(visible) if row["id"] == "start")
    source = {field: current[field] for field in ("id", "version", "speaker")}
    if len(out["sources"]) != len(visible) or out["sources"][slot] != source:
        raise ValueError("unbound host coordinates")
    span = [slot, *locate(current["text"], target)]
    views = out["consumer_views"]
    selected = any(e["predicate"] == span and e["source"] == source
                   for e in views["core"]["personal_evidence"])
    life = any(e["predicate"] == span for e in views["life"]["events"])
    return [int(selected), int(life)]


def trace(case, policy):
    options = dict(scope="room", self_speaker="A", modal_policy="clausal", ancestor_policy=policy)
    report = ReportSession(**options)
    living = LivingSession(agent="helper", zone="UTC", **options)
    copies, path, local = [], [], []
    counts = Counter()
    for i in range(1, len(case["rows"]) + 1):
        rows = case["rows"][:i]
        result = report.begin(rows)
        mirror = living.begin(rows, activities=[], now_utc=1700000000+i)
        for out in (result, mirror):
            if out:
                counts["current_checks"] += 1
                counts["current_errors"] += out["pas"]["current"]["text"] != rows[-1].get("text")
        for copy in copies:
            counts["tail_checks"] += 1
            counts["tail_drift"] += copy.begin(rows) != result
        payload = report.checkpoint()
        restored = ReportSession.restore(rows, **options, checkpoint=payload,
                                         expected_sha256=sha256(payload).hexdigest())
        counts["checkpoint_checks"] += 1
        counts["checkpoint_drift"] += restored.checkpoint() != payload
        copies.append(restored)

        def readings(word):
            return [project(out, rows, word) for out in (result, mirror)]

        path.append(readings(case["target"]))
        if case["group"] == "局部":
            local.append(readings("买"))
    return dict(**{k: v for k, v in case.items() if k != "rows"},
                target_path=path, companion_path=local, checks=dict(counts))


def summarize(records):
    tally = Counter()
    for row in records:
        tally.update(row["checks"])
        key = ("new" if row["renew"] else "old") + "_" + row["action"]
        tally[key] += 1
        path = row["target_path"]
        for j, endpoint in enumerate(("report", "living")):
            for k, field in enumerate(("evidence", "life")):
                def value(frame):
                    return None if frame[j] is None else frame[j][k]
                label = f"{key}_{endpoint}_{field}"
                first, active, final = value(path[0]), value(path[1]), value(path[-1])
                tally[label + "_initial"] += first == 1
                tally[label + "_final"] += final == 1
                tally[label + "_missing"] += final is None
                if not row["renew"] and row["action"] == "retire":
                    tally[label + "_revival"] += first == 1 and active == 0 and final == 1
                    tally[label + "_continuous"] += first == active == final == 1
                if row["companion_path"]:
                    tally[f"companion_{endpoint}_{field}"] += value(row["companion_path"][-1]) == 1
    return dict(tally)


def run():
    result = {}
    with patch.object(association, "monotonic", return_value=100.0):
        for policy in ("guarded", "revision"):
            records = [trace(case, policy) for case in scenarios()]
            result[policy] = dict(totals=summarize(records), records=records)
    return dict(protocol_sha256=DIGEST, arms=result)


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, sort_keys=True))
