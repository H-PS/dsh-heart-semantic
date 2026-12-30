"""Negative tests for the public, single-target modality and replay audit."""
from copy import deepcopy
import json
from unittest import TestCase

from s90_lanes.integration import association, views56
from scripts import audit_modal66 as audit


class ModalAudit(TestCase):
    def setUp(self):
        self.data = {c.name: c for c in audit.corpus()}

    def result(self, name, policy="journal"):
        c = self.data[name]
        with audit.patch.object(association, "monotonic", lambda: 99 + len(c.rows)):
            raw = views56.build_journal(c.rows, modal_policy=policy, compare=True, **audit.SCOPE)
        return c, json.loads(json.dumps(raw))

    def test_annotations_and_simple_holes(self):
        self.assertEqual(len(self.data), len(audit.corpus()))
        for c in self.data.values():
            self.assertEqual(c.rows[c.target]["text"].count(c.word), 1)
            if c.origin is not None:
                row = c.rows[c.origin]
                self.assertEqual(row["text"].count(audit.expected_cue(row)), 1)
        for a, b in (("withdrawn", "withdrawn_chat"), ("withdrawn_open", "withdrawn_chat_open"),
                     ("withdrawn_reply", "withdrawn_chat_reply")):
            self.assertEqual(audit.visible(self.data[a].rows), audit.visible(self.data[b].rows))
        self.assertIsNone(audit.visible(self.data["expired_parent"].rows)[1])
        self.assertEqual(len(audit.visible(self.data["256_window"].rows)), 50)

    def test_gate_and_source_errors(self):
        c, raw = self.result("P2")
        for update in (dict(authorized=False), dict(selected="shadow"), dict(healthy=False),
                       dict(sources=[]), dict(arms={}), dict(errors={"stage": "missing"}),
                       dict(engine_version="wrong"), dict(consumer_version="wrong")):
            with self.assertRaises(ValueError):
                audit.inspect(c, dict(raw, **update), "journal")

    def test_pas_inputs_and_context(self):
        c, raw = self.result("P2")
        obs = audit.inspect(c, raw, "journal")
        self.assertTrue(obs["pas"] and obs["life"])
        for field in ("current", "context", "source", "budget"):
            r = deepcopy(raw)
            if field == "current":
                r["pas"]["current"]["text"] += "。"
            elif field == "context":
                r["pas"]["context"][0]["text"] = "改写"
            elif field == "source":
                r["arms"]["bounded"]["sources"][0]["version"] += 1
            else:
                r["pas"]["used_utf16"] += 1
            with self.assertRaises(ValueError):
                audit.inspect(c, r, "journal")

    def test_coordinates_and_target_matching(self):
        c, raw = self.result("emoji_front")
        self.assertTrue(audit.inspect(c, raw, "journal")["links"][0]["matches"])
        origin = raw["report_links"][0]["origin"]
        origin[2] -= 1
        self.assertFalse(audit.inspect(c, raw, "journal")["links"][0]["matches"])
        origin[1] = 1
        with self.assertRaises(UnicodeDecodeError):
            audit.inspect(c, raw, "journal")
        for value in (True, -1, 9999):
            origin[0] = value
            with self.assertRaises(ValueError):
                audit.inspect(c, raw, "journal")

    def test_same_engine_and_unmarked_changes(self):
        row = {k: False for k in audit.FIELDS}
        row.update(visible=True, core="a", others={k: [] for k in audit.FIELDS})
        with self.assertRaises(ValueError):
            audit.compare(row, dict(row, core="b"))
        v = dict(row, life=True, others=dict(row["others"], own=[[0, 0, 1]], pas=[2]))
        self.assertEqual(audit.compare(v, row), {"removed_life": 1, "extra_removed_own": 1,
                                                  "extra_removed_pas": 1})

    def test_calls_and_holes(self):
        metrics = {k: [] for k in audit.PATHS}
        r = audit.sample(self.data["withdrawn"], "journal", metrics)
        self.assertFalse(r["live"]["life"])
        self.assertTrue(r["live"]["links"][0]["hidden"])
        self.assertFalse(r["live"]["links"][0]["matches"])
        self.assertEqual(audit.latency(metrics["cold"])["calls"], 1)
        self.assertEqual([x[2] for x in metrics["living"]], [1, 1, 0, 1])
        with self.assertRaises(ValueError):
            audit.summarize({"missing": r})
