"""Public controls for opting a versioned message journal into scoped modality."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.affect.session import LivingSession
from s90_lanes.integration import shadow, views56
from .test_views56 import messages, personal

OPTIONS = dict(scope="local", self_speaker="A")


class Route(TestCase):
    def test_local_is_opt_in_and_each_projection_uses_one_pass(self):
        rows = messages("我应该很失望。")
        original = deepcopy(rows)
        default = views56.build_journal(rows, **OPTIONS)
        self.assertEqual(default, views56.build_journal(rows, **OPTIONS, modal_policy="off"))
        self.assertTrue(personal(default, "emotion"))
        self.assertEqual("report-continuity/4", default["consumer_version"])
        opts = dict(OPTIONS, modal_policy="local")
        with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as run:
            cold = views56.build_journal(rows, **opts, compare=True)
            live = views56.ReportSession(**opts).begin(rows, compare=True)
            living = LivingSession(**opts, agent="helper", zone="UTC")
            shadowed = living.begin(rows, activities=[], now_utc=1900000000)
            self.assertIsNone(living.begin(rows, activities=[], now_utc=1900000001))
            self.assertEqual(3, run.call_count)
        self.assertEqual(rows, original)
        self.assertEqual(cold, live)
        self.assertEqual(cold["consumer_views"], shadowed["consumer_views"])
        self.assertEqual("report-continuity/5", cold["consumer_version"])
        self.assertEqual("s90-engine/1.16.0", cold["engine_version"])
        self.assertTrue(cold["healthy"] and cold["authorized"])
        self.assertFalse(personal(cold) or personal(cold, "emotion"))
        self.assertTrue(cold["consumer_views"]["emotion"]["events"])

    def test_denies_stale_and_partial_policies_even_when_version_is_correct(self):
        rows = messages("我喝了咖啡。", "我又喝了咖啡。")
        actual = shadow.analyze_dialogue
        for field in ("engine_version", "route_mode", "stages", "input_mutations", "missing_modules",
                      "segment_consensus", "state_subjects", "subject_types", "history_transfer",
                      "contrastive_negation", "modality", "policy", "selected"):
            def degrade(turns, config):
                result = actual(turns, config)
                diag = result["diagnostics"]
                if field == "engine_version":
                    result[field] = "s90-engine/1.15.0"
                elif field == "policy":
                    diag["modality"]["policy"] = "bridge"
                elif field == "selected":
                    diag[field] = "s90_integrated"
                else:
                    diag[field] = None
                return result

            with self.subTest(field=field), patch.object(shadow, "analyze_dialogue", side_effect=degrade):
                out = views56.build_journal(rows, **OPTIONS, compare=True, modal_policy="local")
                self.assertFalse(out["healthy"] or out["authorized"])
                self.assertEqual(out["errors"]["modal_policy"], "unverified")
                self.assertFalse(any(out["sources"]) or out["report_links"])
                self.assertFalse(any(s for v in out["consumer_views"].values() for s in v.values()))
                self.assertEqual(out["pas"]["current"]["text"], rows[-1]["text"])
                for arm in (out["pas"], *out["arms"].values()):
                    self.assertFalse(arm["context"])

    def test_illegal_modes_rejected_before_inference(self):
        with patch.object(shadow, "analyze_dialogue", side_effect=AssertionError):
            for mode in (False, 1, None, "scoped", "shadow", []):
                with self.assertRaises(ContractError):
                    views56.build_journal(messages("我很失望。"), **OPTIONS, modal_policy=mode)
                with self.assertRaises(ContractError):
                    views56.ReportSession(**OPTIONS, modal_policy=mode)
                with self.assertRaises(ContractError):
                    LivingSession(**OPTIONS, agent="helper", zone="UTC", modal_policy=mode)
