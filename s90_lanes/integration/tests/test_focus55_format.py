"""Only ordered writers that persisted the decision may resume a published stream."""
from hashlib import sha256
import json
from unittest import TestCase
from unittest.mock import patch

from scripts.verify_focus49 import OWNER, SCOPE, post
from s90_integrated.schema import ContractError
from s90_lanes.integration import focus, focus_host, shadow
from s90_lanes.integration.tests.test_focus50_host import Store


class PublicationFormatTests(TestCase):
    def test_pinned_disposable_checkpoint_is_not_proof_of_ordered_publication(self):
        opts = dict(scope=SCOPE, self_speaker=OWNER, clock=lambda: 1)
        store = Store()
        rows = [post("drink", "我订了茶。", True)]
        live = focus_host.create(**opts, publish=store.save)
        live.begin(rows)
        disposable = focus.FocusSession(**opts, mode="candidate")
        disposable.begin(rows)
        legacy = disposable.checkpoint()
        self.assertEqual(json.loads(legacy)["schema"], "heart.focus.restrictions.v1")
        with patch.object(shadow, "analyze_dialogue", side_effect=AssertionError):
            with self.assertRaises(ContractError):
                focus_host.resume(prefix=rows, **opts, publish=store.save,
                                  checkpoint=legacy, checkpoint_sha256=sha256(legacy).hexdigest())
            with self.assertRaises(ContractError):
                focus.FocusSession(**opts, **store.options())
            current = focus_host.resume(prefix=rows, **opts, publish=store.save, **store.options())
            self.assertIsNone(current.begin(rows))
        self.assertEqual(store.writes, 1)
        self.assertEqual(json.loads(store.latest)["schema"], "heart.focus.published.v2")
