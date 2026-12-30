"""Revalidate explicit personal grants before publishing a semantic result."""
from itertools import groupby

from .attribution38 import in_report, report_ranges
from .views import _SUBJECTS, _personal


def _baseline_reports(turns):
    """Scope adjacent deliveries without invoking any candidate decoder."""
    from .report_journal import ReportBook
    from .report_scope import _ranges

    for speaker, group in groupby(turns, key=lambda row: row["speaker"]):
        # This snapshot has no edits or host identifiers. Temporary positions
        # are local to this speaker run and never replace the semantic spans.
        rows = [dict(row, id=i, version=1) for i, row in enumerate(group)]
        edges = ReportBook(provenance=True).project(rows, rows, speaker)
        ranges = _ranges(edges)
        for i in range(len(rows)):
            yield ranges.get(i, ())


def _review_baseline(turns, result):
    """Only veto grants. Preserve all baseline decisions and source coordinates."""
    events = result["events"]
    info = result["diagnostics"]
    reports = None
    for event in events:
        if event.get("memory_eligible") is not True:
            event["memory_eligible"] = False
            continue
        if reports is None:
            reports = list(_baseline_reports(turns))
        t = event["predicate"][0]
        args = event["arguments"]
        if (info.get("errors") or event.get("unresolved") is not False
                or not any(a["role"] in _SUBJECTS for a in args)
                or any(a["span"][0] != t or in_report(a["span"], reports) for a in args)
                or not _personal(event, turns, turns[t]["speaker"], reports)):
            event["memory_eligible"] = False
    if "memory_eligible_events" in info:
        info["memory_eligible_events"] = sum(e["memory_eligible"] for e in events)


def _review_claims(turns, result, upstream, reported):
    """Preserve only explicit, text-backed grants for the same local frame.

    The adapter supplies defaults and proposition rewrites argument statuses.
    Check the original decisions as well as the newly scoped evidence. Neither
    a repaired role nor an inferred assertion can establish permission.
    """
    if (result["diagnostics"]["upstream"].get("errors")
            or not any(e.get("memory_eligible") is True for e in upstream)):
        return

    # A pending same-speaker reference leaves the specific borrowed argument
    # unsettled. A competing role from a reported turn has a different owner.
    pending = {tuple(a["span"]) for e in upstream if e.get("unresolved") is True
               for a in e.get("arguments", ()) if a["span"][0] < e["predicate"][0]
               and turns[a["span"][0]]["speaker"] == turns[e["predicate"][0]]["speaker"]}
    competing = {(tuple(a["predicate"]), a["role"]) for a in result["argument_candidates"]
                 if a["span"][0] in reported and a["span"][0] < a["predicate"][0]}
    ranges = {}
    for prior, event in zip(upstream, result["events"], strict=True):
        p = tuple(event["predicate"])
        t = p[0]
        if (prior.get("memory_eligible") is not True or prior.get("unresolved") is not False
                or prior.get("source") != "speaker" or t in reported
                or any(prior.get(flag) is not False for flag in ("quoted", "negated", "hypothetical"))):
            continue
        support = event["support"]
        subject = support["subject"]
        if (event["status"] != "asserted" or event["source"] != "speaker"
                or support["stance"] != "affirmed" or support["polarity"] != "positive"
                or support["modality"] != "actual" or support["sources"] or support["alternatives"]
                or subject["relation"] != "self" or subject["basis"] != "role"):
            continue
        # This is the checked copy, including any verbatim aspect recovery.
        claim = event["upstream"].get("attribution")
        aspect = support["evidence"].get("aspect")
        if (not aspect or not isinstance(claim, dict) or not isinstance(claim.get("evidence"), dict)
                or claim["evidence"].get("aspect") != aspect):
            continue
        if t not in ranges:
            ranges[t] = report_ranges(turns[t]["text"])
        args = prior.get("arguments", ())
        if any(a["span"][0] != t or a.get("status") != "asserted" or tuple(a["span"]) in pending
               or (p, a["role"]) in competing or in_report(a["span"], ranges) for a in args):
            continue
        subjects = [list(a["span"]) for a in args if a["role"] in _SUBJECTS]
        if subjects != [subject["span"]]:
            continue
        if _personal(dict(prior, attribution=claim), turns, turns[t]["speaker"], ranges):
            event.update(memory_eligible=True, unresolved=False)
