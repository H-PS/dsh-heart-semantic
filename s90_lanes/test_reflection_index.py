"""Full validation precedes one immutable comparison per surviving case."""
from contextlib import ExitStack
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes import reflection_stages as stages
from s90_lanes import reflection_index as index
from s90_lanes.reflection_lineage import LineageReflection
from s90_lanes.test_reflection_lineage import contradiction, direct, event
from s90_lanes.test_reflection_stages import BINDING, PAIRS, row


def project(rows, now=40, session=None, through=None):
    return (session or index.IndexedReflection(**BINDING)).project(
        rows, through=len(rows) if through is None else through, now_utc=now)


class IndexTests(TestCase):
    def test_withdrawal_only_compares_live_cases_once(self):
        rows = contradiction() + [event(6, "withdraw", source=3)]
        with ExitStack() as stack:
            compare = stack.enter_context(patch.object(stages, "_compare", wraps=stages._compare))
            freeze = stack.enter_context(patch.object(stages, "_freeze", wraps=stages._freeze))
            read = stack.enter_context(patch.object(stages, "_reading", wraps=stages._reading))
            for field, fn in (("_compare", compare), ("_freeze", freeze), ("_reading", read)):
                stack.enter_context(patch.object(index, field, fn))
            packet = project(rows)
        self.assertEqual(packet, project(rows, session=LineageReflection(**BINDING)))
        self.assertEqual((read.call_count, compare.call_count, freeze.call_count), (5, 1, 1))

    def test_reissued_reading_never_fills_a_role(self):
        rows = direct()
        rows[1]["parents"] = (1,)
        result, = project(rows)["comparisons"]
        self.assertEqual(result["status"], "ambiguous")
        self.assertEqual(result["sources"], [])

    def test_independent_alternative_after_reissue(self):
        for stage in PAIRS:
            rows = direct(stage)
            rows[1]["parents"] = (1,)
            rows.append(dict(rows[1], root="new", parents=(), seq=len(rows)+1, at_utc=25))
            result, = project(rows)["comparisons"]
            self.assertEqual(result["status"], "mismatch")
            self.assertEqual(result["sources"][1], len(rows))

    def test_loss_of_either_parent_removes_contradiction(self):
        rows = contradiction()
        rows[3]["parents"] = ()
        rows[4]["parents"] = (3, 4)
        for source in (3, 4):
            cases = project(rows + [event(6, "withdraw", source=source)])["comparisons"]
            self.assertEqual(cases[0]["observations"], [1, 2])
            self.assertEqual(cases[1]["observations"], [7-source])

    def test_dead_descendants_are_validated_before_filtering(self):
        for changes in (dict(value=False), dict(audience="unknown"), dict(parents=(True,)),
                        dict(expires_utc=25), dict(extra=None), dict(version=2**53)):
            rows = contradiction() + [event(6, "withdraw", source=3)]
            rows[4].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ContractError):
                project(rows)

    def test_an_inactive_claim_keeps_its_origin_and_issuer(self):
        for changes in (dict(parents=()), dict(parents=(3,)), dict(expires_utc=90),
                        dict(issuer="another"), dict(value="alternate")):
            rows = contradiction()
            rows.append(event(6, "withdraw", source=3))
            rows.append(dict(rows[4], seq=7, at_utc=27, **changes))
            with self.subTest(changes=changes), self.assertRaises(ContractError):
                project(rows)

    def test_version_change_cannot_free_a_shared_root(self):
        rows = direct()
        rows.extend([row(3, "intent", subject="other", root=rows[0]["root"], parents=()),
                     event(4, "revise", subject="other", version=2)])
        result, = project(rows)["comparisons"]
        self.assertEqual(result["status"], "ambiguous")
        self.assertEqual(result["sources"], [])

    def test_revision_floor_and_withdrawal_apply_on_redelivery(self):
        for action in (event(3, "revise", subject="event", version=2),
                       event(3, "withdraw", source=1)):
            rows = direct() + [action]
            session = index.IndexedReflection(**BINDING)
            project(rows, session=session)
            with self.assertRaises(ContractError):
                project(rows + [dict(rows[0], seq=4, at_utc=24)], session=session)
            with self.assertRaisesRegex(ContractError, "rejected stream tail"):
                project(rows, session=session)

    def test_prefix_retains_links_after_gap_and_mutation(self):
        session = index.IndexedReflection(**BINDING)
        rows = direct()
        rows[1]["parents"] = (1,)
        with self.assertRaisesRegex(ContractError, "incomplete stream"):
            project(rows, session=session, through=3)
        self.assertEqual(rows[1]["parents"], (1,))
        rows[1]["parents"] = ()
        with self.assertRaisesRegex(ContractError, "rewritten history"):
            project(rows + [event(3, "withdraw", source=2)], session=session)

    def test_references_cannot_point_to_control_or_unconfirmed_records(self):
        for wrong in (event(3, "withdraw", source=2),
                      event(3, "revise", subject="another", version=3),
                      dict(event(3, "observe"), role="intent", root="foreign", issuer="s",
                           subject="other", slot="goal", attempt="test", state="unknown",
                           version=1, parents=())):
            with self.assertRaises(ContractError):
                project(direct() + [wrong, row(4, "recalled_fact", root="copy", parents=(3,))])

    def test_multiple_parent_roots_must_be_distinct_and_in_order(self):
        rows = direct()
        rows.append(dict(rows[0], seq=3, at_utc=23))
        for parents in ((1, 3), (2, 1), (1, 1), (0,), (1.0,), (4,), [1], None):
            with self.subTest(parents=parents), self.assertRaises(ContractError):
                project(rows + [row(4, "intent", root="copy", parents=parents)])

    def test_view_is_frozen_and_redacted(self):
        packet = project(contradiction())
        self.assertTrue(all(label not in str(packet) for label in
                            ("parents", "issuer", "root", "expected", "actual", "value")))
        with self.assertRaises(TypeError):
            packet["comparisons"][0]["sources"].append(7)
        with self.assertRaises(TypeError):
            packet["binding"]["agent"] = "new"
