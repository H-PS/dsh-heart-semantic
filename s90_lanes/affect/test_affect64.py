"""Local paired journal controls. Never replay rejected text as a live message."""
from collections import Counter
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from time import process_time_ns
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.integration import shadow
from .test_api import example, observed, phase, turn
from .test_session import project, session


def withdraw(row):
    return dict(scope=row["scope"], speaker=row["speaker"], id=row["id"],
                version=row["version"] + 1, withdrawn=True)


def controls():
    old = example()[0]
    for kind, change in (
            ("withdraw", withdraw(old)),
            ("private", dict(old, version=2, allow_context=False)),
            ("edit", dict(old, version=2, text="今天在煮茶。"))):
        for fault, tail in (
                ("record", [None]),
                ("gap", [dict(turn("gap", "午安"), version=2)]),
                ("binding", [dict(turn("bad", "午安"), scope="elsewhere")]),
                ("owner", [dict(old, speaker="peer", version=3)]),
                ("dependency", [turn("child", "嗯", reply_to=["one", 1])]),
                ("conflict", [dict(old, text="不同的重投。")]),
                ("unicode", [turn("\ud800", "晚安")]),
                ("unknown-field", [turn("bad", "晚安", unexpected=True)]),
                ("overflow", [old] * 255),
                ("duplicate-then-gap", [old, change, None])):
            yield kind, change, fault, tail


def trajectory(change, tail):
    live, (old, question), journal = session(), example(), [observed()]
    project(live, [old], [])
    try:
        project(live, [old, change, *tail], [])
    except (ContractError, UnicodeError):
        pass
    else:
        return "invalid_accepted"
    try:
        stale = project(live, [old, question], journal)
    except ContractError:
        pass
    else:
        stale_pas = stale and any(item["text"] == old["text"] for item in stale["pas"]["context"])
        return "stale_pas" if stale_pas else "stale_admitted"

    project(live, [old, change], journal)
    rows = [old, change, question]
    out = project(live, rows, journal)
    if not out or not out["healthy"] or not out["authorized"]:
        return "unavailable"
    if out["pas"]["current"]["text"] != question["text"] or any(
            item["text"] == old["text"] for item in out["pas"]["context"]) or any(
            ref and ref["id"] == "one" and ref["version"] == 1 for ref in out["sources"]):
        return "bad_projection"
    if bool(out["pas"]["living"]) != bool(change.get("withdrawn")):
        return "pair_replayed_or_lost"
    if project(live, rows, journal) is not None:
        return "repeated"
    return "recovered"


class JournalRecovery(TestCase):
    def test_valid_update_precedes_invalid_tail(self):
        for kind, change, fault, tail in controls():
            with self.subTest(change=kind, fault=fault):
                self.assertEqual(trajectory(change, tail), "recovered")

    def test_only_a_verified_contiguous_extension_advances(self):
        old, question = example()
        drop = withdraw(old)
        for broken in ([dict(old, text="换了原文。"), drop, None],
                       [old, dict(drop, speaker="peer"), drop],
                       [old, None, drop],
                       [old, dict(drop, version=3), drop]):
            live = session()
            project(live, [old], [])
            with self.assertRaises(ContractError):
                project(live, broken, [])
            out = project(live, [old, question], [observed()])
            self.assertEqual(out["pas"]["context"][0]["text"], old["text"])

    def test_missing_turns_cannot_make_revoked_context_live(self):
        old, question = example()
        drop = withdraw(old)
        for tail in ([], [None]):
            live = session()
            project(live, [old], [])
            rows = [old, drop, question]
            with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decode:
                for bad in ([*rows, *tail], [old, question], [old, drop], [old, question, drop]):
                    with self.assertRaises(ContractError):
                        project(live, bad, [])
                decode.assert_not_called()
                fresh = project(live, rows, [observed()])
                self.assertTrue(fresh["pas"]["living"])
                self.assertEqual(fresh["pas"]["context"], [])
                self.assertEqual(fresh["pas"]["current"]["text"], question["text"])
                self.assertIsNone(project(live, rows, [observed()]))
                decode.assert_called_once()

    def test_lost_caption_is_never_treated_as_a_new_personal_claim(self):
        old, question = example()
        caption = turn("credit", "这是她的留言。", allow_context=True)
        live = session()
        project(live, [old], [])
        rows = [old, caption, question]
        with self.assertRaises(ContractError):
            project(live, rows, [])
        fresh = project(live, rows, [observed()])
        self.assertTrue(fresh["healthy"] and fresh["authorized"])
        self.assertTrue(fresh["pas"]["living"])
        self.assertEqual(fresh["pas"]["context"], [])
        self.assertTrue(any(not link["origin"] and link["reason"] == "caption_unavailable"
                            for link in fresh["report_links"]))

    def test_two_journals_advance_even_if_both_tails_fail_during_inference(self):
        actual = shadow.analyze_dialogue
        for interrupted in (False, True):
            live, rows, journal = session(), example(), [observed()]
            project(live, rows[:1], [])

            def change(*args, **kwargs):
                rows.extend([withdraw(rows[0]), None])
                journal.extend([phase("withdrawn", 2), None])
                if interrupted:
                    raise RuntimeError("interrupted")
                return actual(*args, **kwargs)

            with patch.object(shadow, "analyze_dialogue", side_effect=change), self.assertRaises(ContractError):
                project(live, rows, journal)
            for messages, life in ((rows[:2], journal[:2]), (rows[:3], journal[:1])):
                with self.assertRaises(ContractError):
                    project(live, messages, life)
            self.assertIsNone(project(live, rows[:3], journal[:2]))
            out = project(live, [*rows[:3], turn("end", "午安！")], journal[:2])
            self.assertIsNone(out["pas"]["living"])
            self.assertTrue(all(not s or s["id"] != "one" for s in out["sources"]))


def measure():
    import resource
    project(session(), [turn("warm", "你好")], [])
    cases, samples, counts = list(controls()), [], Counter()
    with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decode:
        for _, update, _, tail in cases:
            start = process_time_ns()
            counts[trajectory(update, tail)] += 1
            samples.append((process_time_ns() - start) / 1e6)
    root = Path(__file__).parent
    hashes = {name: sha256((root / name).read_bytes()).hexdigest()
              for name in ("session.py", "api.py", "test_affect64.py")}
    return dict(counts=counts, hashes=hashes, inputs=sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(),
                decodes=decode.call_count, warmup=1, generated=0, trajectories=len(samples),
                cpu_ms={str(p): sorted(samples)[ceil(len(samples)*p/100)-1] for p in (50, 95, 99)},
                per_cpu_second=round(1000*len(samples)/sum(samples), 2),
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2, sort_keys=True, allow_nan=False))
