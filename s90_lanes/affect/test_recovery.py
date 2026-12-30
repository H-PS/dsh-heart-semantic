"""Public, synthetic controls for failed Life journal updates and redelivery."""
from collections import Counter
from math import ceil
from time import process_time_ns
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.integration import shadow
from .test_api import observed, phase, turn
from .test_session import project, session


def controls():
    for change, revision in (
            ("withdraw", phase("withdrawn", 2)),
            ("private", observed(2, allow_context=False)),
            ("neutral", observed(2, impact=0)),
            ("edited", observed(2, mood="松了口气。"))):
        for label, tail, clock in (
                ("bad-type", [None], 5400),
                ("bad-field", [observed(id="b", extra=True)], 5400),
                ("wrong-binding", [observed(agent="other", id="b")], 5400),
                ("conflict", [observed(mood="不是原来那条。")], 5400),
                ("future", [observed(id="b", at_utc=5401)], 5400),
                ("gap", [observed(id="b", version=2)], 5400),
                ("too-large", [observed()] * 255, 5400),
                ("clock-regressed", [], 5399),
                ("clock-type", [], False)):
            yield change, revision, label, tail, clock


def exercise(revision, tail, clock):
    live = session()
    # No pair has been consumed during the peer's delivery. Deduplication
    # alone cannot conceal an obsolete version on the subsequent user turn.
    peer = [dict(turn("other", "早。"), speaker="peer")]
    rows = [*peer, turn("answer", "早！")]
    initial = [observed()]
    valid = [*initial, revision]
    if project(live, peer, initial) is not None:
        raise RuntimeError("peer initiated a response")
    try:
        project(live, peer, [*valid, *tail], now=clock)
    except ContractError:
        pass
    else:
        raise RuntimeError("malformed delivery accepted")
    try:
        obsolete = project(live, rows, initial)
    except ContractError:
        obsolete = None
    else:
        return "stale" if obsolete and obsolete["pas"]["living"] else "acknowledged"
    fresh = project(live, rows, valid)
    expected = revision["version"] if revision.get("allow_context") and revision.get("impact") else None
    if not fresh or not fresh["authorized"] or not fresh["healthy"]:
        return "unavailable"
    pair = fresh["pas"]["living"]
    if (pair and pair["source"]["version"]) != expected:
        return "wrong-version"
    if pair and (pair["mood"], pair["life"]) != (revision["mood"], revision["life"]):
        return "mixed"
    return "recovered"


class Recovery(TestCase):
    def test_bad_tail_never_hides_a_valid_change(self):
        for kind, revision, label, tail, clock in controls():
            with self.subTest(change=kind, tail=label):
                self.assertEqual(exercise(revision, tail, clock), "recovered")

    def test_no_acceptance_across_gap_or_conflicting_prefix(self):
        live, rows, item = session(), [turn("one", "你好")], observed()
        self.assertTrue(project(live, rows, [item])["pas"]["living"])
        for invalid in ([item, None, phase("withdrawn", 2)],
                        [dict(item, mood="改过了。"), phase("withdrawn", 2), None]):
            with self.assertRaises(ContractError):
                project(live, rows, invalid)
        rows.append(turn("two", "嗯"))
        correct = observed(2, mood="终于放松了。")
        self.assertEqual(project(live, rows, [item, correct])["pas"]["living"]["mood"], correct["mood"])

    def test_equal_json_numbers_cannot_block_a_withdrawal(self):
        for first, later in ((1, 1.0), (-1.0, -1), (-0.0, 0)):
            live = session()
            rows = [dict(turn("other", "早。"), speaker="peer")]
            self.assertIsNone(project(live, rows, [observed(impact=first)]))
            gone = [observed(impact=later), phase("withdrawn", 2)]
            self.assertIsNone(project(live, rows, gone))
            rows.append(turn("reply", "早！"))
            with self.assertRaises(ContractError):
                project(live, rows, [observed(impact=first)])
            self.assertIsNone(project(live, rows, gone)["pas"]["living"])

    def test_revalidation_after_decode_preserves_prefix_despite_invalid_tail(self):
        actual = shadow.analyze_dialogue
        for fail in (True, False):
            rows, journal, live = [turn("one", "你好")], [observed()], session()

            def change(*args, **kwargs):
                journal.extend([phase("withdrawn", 2), None])
                if fail:
                    raise RuntimeError("interrupted inference")
                return actual(*args, **kwargs)

            with patch.object(shadow, "analyze_dialogue", side_effect=change), self.assertRaises(ContractError):
                project(live, rows, journal)
            with self.assertRaises(ContractError):
                project(live, rows, journal[:1])
            self.assertIsNone(project(live, rows, journal[:2])["pas"]["living"])


if __name__ == "__main__":
    import resource
    # One unmeasured warmup. Timings are for the complete failure-recovery
    # trajectory, including the real decoder on the first successful turn.
    project(session(), [turn("warmup", "早！")], [])
    counts, times = Counter(), []
    with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decode:
        for _, revision, _, tail, clock in controls():
            start = process_time_ns()
            counts[exercise(revision, tail, clock)] += 1
            times.append((process_time_ns() - start) / 1e6)
    print(dict(counts=counts, decodes=decode.call_count,
               cpu_ms={p: sorted(times)[ceil(len(times)*p/100)-1] for p in (50, 95, 99)},
               per_cpu_second=round(1000*len(times)/sum(times), 2),
               peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
