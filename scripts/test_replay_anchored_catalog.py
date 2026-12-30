"""Independent expectations for missed updates, partial denial, and process recovery."""
from unittest import TestCase
from unittest.mock import patch


class AnchorReplay(TestCase):
    def test_four_controls(self):
        from scripts import replay_anchored_catalog as r
        for arm, expected in (("pair", [2,0,0,2]), ("anchor", [0,0,0,2])):
            with self.subTest(arm=arm):
                rows = r.lifecycle(arm, True, False)
                self.assertEqual([row["steps"] for row in rows], expected)
                self.assertEqual([row["restored"] for row in rows], [False,False,True,True])

    def test_reject_partial_effects_before_denial(self):
        from scripts import replay_anchored_catalog as r

        def broken(self, owner, plan, **kwargs):
            r.local._call(plan.steps[0], dict(text=r.parent.TEXT))
            raise ValueError("after dispatch")
        with patch.object(r.AnchoredCatalog, "execute", broken), self.assertRaisesRegex(
                ValueError, "dispatch mismatch"):
            r.missed("anchor", "revoke", 3, False)

    def test_pre_and_post_commit_exit(self):
        from scripts import replay_anchored_catalog as r
        self.assertEqual([r.interrupt(i)["revoked"] for i in range(4)], [False, False, False, True])

    def test_external_checkpoint_still_needed_after_total_loss(self):
        from scripts import replay_anchored_catalog as r
        row = r.missed("anchor", "uninstall", 7, True)
        self.assertEqual(row["steps"], 2)
        self.assertFalse(row["restored"])
