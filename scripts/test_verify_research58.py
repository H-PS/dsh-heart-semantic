"""Triples, version pins and clause witnesses in the independent recount."""
import json
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from scripts import verify_research58 as verify
from s90_integrated.schema import ContractError


class Recount(TestCase):
    def test_archive_pin_precedes_inference(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "archive.json"
            file.write_bytes(verify.REPORT.read_bytes() + b" ")
            with patch.object(verify, "REPORT", file), patch.object(verify, "analyze_dialogue") as engine:
                with self.assertRaisesRegex(ValueError, "unexpected report"):
                    verify.verify()
                engine.assert_not_called()
        with self.assertRaisesRegex(ValueError, "mismatch"):
            verify.check("nested flag", {"allowed": [1]}, {"allowed": [True]})

    def test_utf16_colon_and_nontransitive_overlap(self):
        turns = [dict(speaker="A", text="🧩12:30到：约见他")]
        self.assertEqual(verify.clause(turns, (0, 7, 8)), (0, -1))
        self.assertEqual(verify.clause(turns, (0, 9, 10)), (0, 7))
        with self.assertRaises(ContractError):
            verify.clause(turns, (0, 1, 2))
        self.assertFalse(verify.intersects((0, 4, 9), (0, 9, 10)))
        self.assertFalse(verify.intersects((1, 3, 6), (0, 3, 6)))

    def test_forged_triple_or_count(self):
        row = dict(predicate=[0, 1, 2], role="theme", span=[0, 2, 3])
        expected = {verify.edge(row)}
        verify.check_edges(expected, [row])
        for items in ([], [row, row], [dict(row, span=[0, 3, 4])]):
            with self.assertRaisesRegex(ValueError, "triple"):
                verify.check_edges(expected, items)

    def test_retracted_witness_and_writable_outer(self):
        turns = [dict(speaker="A", text="我害怕打针。")]
        data = verify.analyze_dialogue(turns, verify.study.BASE)
        frames = verify.validate(data, turns, json.loads(verify.REPORT.read_bytes())["engine"])
        outer, inner = frames
        decisions = verify.decisions(turns, frames)
        self.assertNotIn(outer, decisions["live"])
        self.assertIn(outer, decisions["subsumed_claim"])
        frames[inner]["retracted"] = True
        new = verify.decisions(turns, frames)
        self.assertIn(outer, new["live"])
        self.assertNotIn(outer, new["shape_only"])
