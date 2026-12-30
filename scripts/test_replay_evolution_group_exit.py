"""Hard exits must leave the volatile review unpublished and recoverable."""
import json
from pathlib import Path
import subprocess
from unittest import TestCase


class GroupExitReplayTests(TestCase):
    def test_all_four_exit_positions_recover_without_hidden_publication(self):
        from scripts import replay_evolution_group_exit as replay

        rows = replay.paired()
        self.assertEqual([row["stage"] for row in rows], list(replay.STAGES))
        self.assertEqual([row["exit_code"] for row in rows], [81, 82, 83, 84])
        self.assertEqual([row["group"]["after_exit_revision"] for row in rows], [1] * 4)
        self.assertEqual([row["group"]["recovered_revision"] for row in rows], [2] * 4)
        self.assertEqual([row["private_control"] for row in rows], [2] * 4)
        self.assertEqual([row["group_control"] for row in rows], [2] * 4)

    def test_archived_exit_evidence_is_canonical(self):
        from scripts import replay_evolution_group_exit as replay

        path = Path(replay.OUTPUT)
        self.assertTrue(path.exists())
        archived = json.loads(path.read_bytes())
        self.assertEqual(path.read_bytes(), replay._encode({
            "schema": "s90.evolution.group.exit.v1",
            "source_commit": archived["source_commit"],
            "inputs": replay._inputs(),
            "stages": archived["stages"],
        }))
