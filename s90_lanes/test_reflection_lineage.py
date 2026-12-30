"""Eligibility and loss propagation are separate properties of a derived receipt."""
from unittest import TestCase

from s90_integrated.schema import ContractError
from s90_lanes.reflection_lineage import LineageReflection
from s90_lanes.test_reflection_stages import BINDING, PAIRS, row, trace, view


def direct(stage="memory"):
    return [dict(r, parents=()) for r in trace(stage)]


def review(rows, **opts):
    opts.setdefault("session", LineageReflection(**BINDING))
    return view(rows, **opts)["comparisons"]


def event(n, action, **fields):
    return dict(BINDING, seq=n, at_utc=20+n, action=action, **fields)


def contradiction():
    return direct() + [
        row(3, "stored_fact", root="first", parents=(), subject="other"),
        row(4, "stored_fact", root="second", parents=(3,), subject="other"),
        row(5, "recalled_fact", root="derivative", parents=(4,), value="expected")]


class LineageTests(TestCase):
    def test_reissued_report_is_not_an_independent_reading(self):
        rows = direct()
        rows[1]["parents"] = (1,)
        result, = review(rows)
        self.assertEqual(result["status"], "ambiguous")
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["observations"], [1, 2])

    def test_all_six_stages_require_direct_inputs_including_guards(self):
        for stage in PAIRS:
            rows = direct(stage)
            self.assertEqual(review(rows), view(trace(stage))["comparisons"])
            for index in range(1, len(rows)):
                with self.subTest(stage=stage, role=index):
                    derived = rows.copy()
                    derived[index] = dict(rows[index], parents=(1,))
                    self.assertEqual(review(derived)[0]["status"], "ambiguous")

    def test_replacement_can_fill_the_same_role_without_relying_on_the_copy(self):
        rows = direct("execution")
        rows[2]["parents"] = (1, 2)
        rows.append(dict(rows[2], seq=4, at_utc=24, root="direct", parents=()))
        result, = review(rows)
        self.assertEqual(result["sources"], [1, 2, 4])
        self.assertEqual(result["status"], "mismatch")

    def test_withdrawal_reaches_grandchild_conflict(self):
        rows = contradiction()
        book = LineageReflection(**BINDING)
        self.assertEqual(review(rows, session=book)[0]["status"], "disputed")
        rows.append(event(6, "withdraw", source=3))
        result, = review(rows, session=book)
        self.assertEqual(result["status"], "mismatch")
        self.assertEqual(result["observations"], [1, 2])
        with self.assertRaises(ContractError):
            review(rows[:-1], session=book)

    def test_revision_and_expiry_remove_every_dependent_value(self):
        revised = contradiction() + [event(6, "revise", subject="other", version=2)]
        self.assertEqual(review(revised), review(direct()))
        rows = contradiction()
        rows[2]["expires_utc"] = 40
        book = LineageReflection(**BINDING)
        self.assertEqual(review(rows, now=39, session=book)[0]["status"], "disputed")
        self.assertEqual(review(rows, session=book), review(direct()))
        with self.assertRaises(ContractError):
            review(rows, now=39, session=book)

    def test_loss_of_either_parent_removes_the_dependent(self):
        rows = contradiction()
        rows[3]["parents"] = ()
        rows[4]["parents"] = (3, 4)
        for source in (3, 4):
            cases = review(rows + [event(6, "withdraw", source=source)])
            self.assertEqual(cases[0]["observations"], [1, 2])
            self.assertEqual(cases[1]["observations"], [7-source])

    def test_a_root_cannot_change_its_parent_even_when_reissued(self):
        rows = direct()
        for parents in ((1,), (2,)):
            with self.assertRaises(ContractError):
                review(rows + [dict(rows[1], seq=3, at_utc=23, parents=parents)])

    def test_repeated_parent_root_is_not_two_origins(self):
        rows = direct()
        rows.append(dict(rows[0], seq=3, at_utc=23))
        rows.append(row(4, "recalled_fact", root="derived", parents=(1, 3)))
        with self.assertRaises(ContractError):
            review(rows)

    def test_invalid_or_missing_links_fail_closed(self):
        for parents in (None, [1], (True,), (1.0,), (0,), (2,), (9,), (1, 1), ("1",)):
            rows = direct()
            if parents is None:
                del rows[1]["parents"]
            else:
                rows[1]["parents"] = parents
            with self.subTest(parents=parents), self.assertRaises(ContractError):
                review(rows)
        for parents in ((2, 1), (1, 1)):
            rows = direct("expression")
            rows[2]["parents"] = parents
            with self.assertRaises(ContractError):
                review(rows)

    def test_only_confirmed_observations_can_be_parents(self):
        for state in ("missing", "unknown"):
            rows = direct()
            rows[0]["state"] = state
            del rows[0]["value"]
            rows[1]["parents"] = (1,)
            with self.assertRaises(ContractError):
                review(rows)
        with self.assertRaises(ContractError):
            review(direct() + [event(3, "withdraw", source=1),
                               row(4, "stored_fact", root="alt", parents=(3,))])

    def test_dependency_rewrite_after_incomplete_delivery_is_rejected(self):
        rows = direct()
        book = LineageReflection(**BINDING)
        rows[1]["parents"] = (1,)
        with self.assertRaises(ContractError):
            review(rows, session=book, through=3)
        tail = event(3, "withdraw", source=2)
        with self.assertRaisesRegex(ContractError, "rewritten"):
            review(direct() + [tail], session=book)
        with self.assertRaisesRegex(ContractError, "rejected stream tail"):
            review(rows + [tail], session=book)
        # A matching extension on a separate uncontested delivery can recover.
        control = LineageReflection(**BINDING)
        with self.assertRaisesRegex(ContractError, "incomplete stream"):
            review(rows, session=control, through=3)
        self.assertEqual(review(rows + [tail], session=control)[0]["status"], "missing")

    def test_alias_key_cannot_hide_a_non_scalar_header(self):
        class Alias(str):
            pass

        rows = direct()
        parents = rows[1].pop("parents")
        rows[1][Alias("parents")] = parents
        with self.assertRaises(ContractError):
            review(rows)


    def test_wrong_audience_and_unrecognized_fields_never_bypass_validation(self):
        for changes in (dict(audience="another"), dict(permission=True), dict(seq=False)):
            rows = direct()
            rows[1].update(parents=(1,), **changes)
            with self.assertRaises(ContractError):
                review(rows)
        with self.assertRaises(ContractError):
            review(direct() + [event(3, "withdraw", source=1, parents=())])

    def test_shared_history_is_still_reserved_and_output_redacted(self):
        rows = direct() + [row(3, "reference_speech", parents=(), root="root-stored_fact"),
                           row(4, "transcript", parents=(3,))]
        results = review(rows)
        self.assertEqual([r["status"] for r in results], ["ambiguous", "ambiguous"])
        for field in ("parents", "issuer", "root-stored_fact", "expected"):
            self.assertNotIn(field, str(results))
        with self.assertRaises(TypeError):
            results[0]["sources"].append(1)

    def test_capacity_chain_loses_all_descendants_without_recursion(self):
        rows = direct()
        for n in range(3, 256):
            rows.append(row(n, "recalled_fact", root=f"derived-{n}", parents=(n - 1,)))
        rows.append(event(256, "withdraw", source=2))
        result, = review(rows, now=300)
        self.assertEqual(result["observations"], [1])
        self.assertEqual(result["status"], "missing")
        with self.assertRaises(ContractError):
            review(rows + [event(257, "withdraw", source=1)], now=300)
