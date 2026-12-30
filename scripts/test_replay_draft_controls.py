from copy import deepcopy
from unittest import TestCase
import json

from scripts import replay_draft_controls as controls


class DraftControlTests(TestCase):
    def test_previous_inputs_only_changed_in_the_local_runtime(self):
        for module, key in controls.PANELS:
            with self.subTest(panel=module.OUTPUT.name):
                old = json.loads(module.OUTPUT.read_bytes())
                new = dict(old, **{key: module.inputs()})
                controls.check_pair(module, key, new)
                changed = deepcopy(new)
                changed[key]["unrelated.py"] = "unexpected"
                with self.assertRaises(ValueError):
                    controls.check_pair(module, key, changed)
                with self.assertRaises(ValueError):
                    controls.check_pair(module, key, old)

    def test_a_single_changed_process_or_missing_repetition_fails(self):
        for module, key in controls.PANELS:
            old = json.loads(module.OUTPUT.read_bytes())
            new = dict(old, **{key: module.inputs()})
            new["runs"][-1]["evidence"]["extra"] = False
            with self.assertRaises(ValueError):
                controls.check_pair(module, key, new)
            new["runs"].pop()
            with self.assertRaises(ValueError):
                controls.check_pair(module, key, new)
