"""Keep the original R44 evidence and check the R58 test extension separately."""
import json
from unittest import TestCase

from scripts import replay_self_history as replay


class HistoryContinuity(TestCase):
    def test_full_replay_matches_r44_with_only_the_expiry_test_updated(self):
        path = replay.OUT.with_name("SELF-HISTORY-r59.json")
        self.assertTrue(path.is_file(), "missing current full history measurement")
        archived = json.loads(replay.OUT.read_bytes())
        current = json.loads(path.read_bytes())
        self.assertTrue(current["source_commit"].startswith("bd084a8"))
        self.assertTrue(path.read_bytes() == replay.encoded(current))
        replay.verify(current, False)
        self.assertEqual(archived["sources"].keys(), current["sources"].keys())
        self.assertEqual(len(current["sources"]), 12)
        self.assertEqual([name for name, sha in archived["sources"].items()
                          if sha != current["sources"][name]], ["s90_lanes/test_self_model.py"])
        for prior, observed in zip(archived["runs"], current["runs"], strict=True):
            self.assertEqual(prior["seed"], observed["seed"])
            self.assertTrue(replay.encoded(prior["evidence"]) == replay.encoded(observed["evidence"]),
                            "changed outcomes or per-case traces")
            self.assertEqual(observed["evidence"]["stale"], dict(fresh=36, position=32, pinned=0))
            self.assertEqual(observed["evidence"]["legal"], 112)
            self.assertEqual(observed["evidence"]["races_rejected"], 112)
