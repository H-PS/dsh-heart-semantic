"""A difference needs independently grounded observations of the same slot."""
from unittest import TestCase

from s90_integrated.schema import ContractError
from s90_lanes.reflection_stages import StageReflection

BINDING = dict(stream="review", scope="thread", agent="voice", audience="owner")
PAIRS = {
    "listening": ("reference_speech", "transcript"),
    "memory": ("stored_fact", "recalled_fact"),
    "understanding": ("intent", "interpretation", "verified_input"),
    "expression": ("planned_meaning", "displayed_meaning", "localized_feedback"),
    "timing": ("window", "occurrence"),
    "execution": ("postcondition", "verified_effect", "authorized_request"),
}


def row(n, role, **changes):
    base = dict(BINDING, action="observe", seq=n, at_utc=n + 20, role=role,
                issuer="issuer-" + role, root="root-" + role, state="confirmed",
                subject="event", version=1, attempt="trial", slot="target")
    if role == "window":
        base.update(start_utc=8, end_utc=12)
    elif role == "occurrence":
        base.update(value=13)
    elif role not in ("verified_input", "localized_feedback", "authorized_request"):
        base.update(value="expected" if n == 1 else "actual")
    base.update(changes)
    return base


def trace(kind):
    return [row(i, role) for i, role in enumerate(PAIRS[kind], 1)]


def view(rows, now=40, session=None, **opts):
    return (session or StageReflection(**BINDING)).project(
        rows, now_utc=now, through=opts.get("through", len(rows)))


def only(rows, **opts):
    result, = view(rows, **opts)["comparisons"]
    return result


class StageTests(TestCase):
    def test_six_distinct_stage_pairs_and_equal_controls(self):
        for kind in PAIRS:
            with self.subTest(kind=kind):
                rows = trace(kind)
                result = only(rows)
                self.assertEqual((result["error_type"], result["status"]), (kind, "mismatch"))
                self.assertEqual(result["sources"], list(range(1, len(rows)+1)))
                rows[1]["value"] = 9 if kind == "timing" else "expected"
                self.assertEqual(only(rows)["status"], "match")

    def test_one_receipt_cannot_locate_any_stage(self):
        for kind in PAIRS:
            rows = trace(kind)
            self.assertEqual(only(rows[:1])["status"], "missing")
            for field in ("root", "issuer"):
                copies = [dict(r, **{field: "same"}) for r in rows]
                self.assertEqual(only(copies)["status"], "ambiguous")

    def test_preconditions_are_required(self):
        for kind in ("execution", "expression", "understanding"):
            rows = trace(kind)
            self.assertEqual(only(rows[:2])["status"], "missing")
            rows[-1]["state"] = "unknown"
            self.assertEqual(only(rows)["status"], "unknown")

    def test_detect_mixed_objects_and_versions(self):
        for field, value in (("subject", "other"), ("attempt", "again"),
                             ("version", 2), ("slot", "next")):
            rows = trace("memory")
            rows[1][field] = value
            self.assertEqual([c["status"] for c in view(rows)["comparisons"]], ["missing"] * 2)

    def test_relabeling_a_copy_cannot_supply_an_independent_issuer(self):
        rows = trace("memory")
        rows[0]["issuer"] = rows[1]["issuer"]
        self.assertEqual(only(rows)["status"], "ambiguous")
        for changes in ({"issuer": "other"}, {"value": "changed"}, {"state": "unknown"}):
            duplicate = dict(rows[0], seq=3, at_utc=23, **changes)
            if duplicate["state"] == "unknown":
                del duplicate["value"]
            with self.subTest(changes=changes), self.assertRaises(ContractError):
                view(rows + [duplicate])

    def test_copy_is_inert_and_independent_alternative_can_reassign_first_issuer(self):
        rows = trace("memory")
        rows[0]["issuer"] = rows[1]["issuer"]
        rows.append(dict(rows[0], seq=3, at_utc=23))
        self.assertEqual(only(rows)["status"], "ambiguous")
        rows.append(dict(rows[0], seq=4, at_utc=24, issuer="second", root="original-2"))
        self.assertEqual(only(rows)["sources"], [4, 2])
        self.assertEqual(only(rows)["status"], "mismatch")

    def test_withdrawal_is_root_wide_and_cannot_be_replaced_after_gap(self):
        rows = trace("memory")
        rows.extend([dict(rows[0], seq=3, at_utc=23),
                     dict(BINDING, action="withdraw", source=3, seq=4, at_utc=24)])
        live = StageReflection(**BINDING)
        self.assertEqual(only(rows[:3], session=live)["status"], "mismatch")
        with self.assertRaises(ContractError):
            view(rows, session=live, through=5)
        with self.assertRaises(ContractError):
            view(rows[:3], session=live)
        full = rows + [row(5, "recalled_fact", root="independent")]
        self.assertEqual(only(full, session=live)["status"], "missing")
        with self.assertRaises(ContractError):
            view(rows + [dict(rows[0], seq=5, at_utc=25)])

    def test_same_source_cannot_back_distinct_diagnoses_even_after_withdrawal(self):
        rows = trace("memory")
        rows += [row(3, "reference_speech", root=rows[0]["root"]), row(4, "transcript")]
        self.assertEqual([x["status"] for x in view(rows)["comparisons"]], ["ambiguous"] * 2)
        rows.append(dict(BINDING, action="withdraw", source=3, seq=5, at_utc=25))
        self.assertEqual([x["status"] for x in view(rows)["comparisons"]], ["missing"] * 2)

    def test_clock_window_inclusive_and_uses_event_not_collection(self):
        rows = trace("timing")
        for occurrence in (7, 8, 10, 12, 13):
            rows[1]["value"] = occurrence
            expected = "match" if 8 <= occurrence <= 12 else "mismatch"
            self.assertEqual(only(rows)["status"], expected)
        for occurrence in (True, 8., 23, "8"):
            with self.assertRaises(ContractError):
                view([rows[0], dict(rows[1], value=occurrence)])

    def test_disagreement_and_expiry_restore_only_current_evidence(self):
        rows = trace("memory")
        rows[1]["expires_utc"] = 41
        rows.append(row(3, "recalled_fact", value="expected", root="second", expires_utc=40))
        self.assertEqual(only(rows, now=39)["status"], "disputed")
        self.assertEqual(only(rows, now=40)["status"], "mismatch")
        self.assertEqual(only(rows, now=41)["status"], "missing")

    def test_input_labels_grants_and_wrong_identity_cannot_supply_evidence(self):
        rows = trace("execution")
        for key, bad in (("audience", "other"), ("stream", "elsewhere"), ("agent", "other"),
                         ("scope", "outside"), ("seq", True), ("version", True),
                         ("role", "execution"), ("state", "verified"), ("issuer", ""),
                         ("grant", True), ("error_type", "execution"), ("polarity", "supports"),
                         ("root", []), ("expires_utc", 21), ("value", 123)):
            with self.subTest(key=key), self.assertRaises(ContractError):
                view([dict(rows[0], **{key: bad}), *rows[1:]])
        with self.assertRaises(ContractError):
            StageReflection(**dict(BINDING, audience="voice"))
        with self.assertRaises(ContractError):
            view(rows[:-1] + [dict(rows[-1], value=True)])

    def test_read_only_non_disclosure_and_clock_rollback(self):
        rows = trace("expression")
        rows[2]["expires_utc"] = 41
        live = StageReflection(**BINDING)
        packet = view(rows, session=live)
        self.assertEqual(set(packet), {"binding", "schema", "through", "as_of_utc", "comparisons"})
        for r in rows:
            for field in ("value", "issuer", "root"):
                if field in r:
                    self.assertNotIn(r[field], str(packet))
        with self.assertRaises(TypeError):
            packet["comparisons"][0]["sources"].clear()
        self.assertEqual(only(rows, session=live, now=41)["status"], "missing")
        with self.assertRaises(ContractError):
            view(rows, session=live, now=40)

    def test_missing_and_unknown_receipts_have_no_inferred_outcome(self):
        for kind in PAIRS:
            for state in ("missing", "unknown"):
                rows = trace(kind)
                del rows[1]["value"]
                rows[1]["state"] = state
                self.assertEqual(only(rows)["status"], state)
                self.assertEqual(only(rows)["sources"], [])
                rows[1]["value"] = 7 if kind == "timing" else "actual"
                with self.assertRaises(ContractError):
                    view(rows)

    def test_assignment_requires_three_distinct_issuers_and_preserves_comparable_input(self):
        rows = trace("execution")
        rows[1]["issuer"] = rows[0]["issuer"]
        rows.append(dict(rows[1], issuer=rows[2]["issuer"], seq=4, at_utc=24, root="copy2"))
        self.assertEqual(only(rows)["status"], "ambiguous")
        rows.append(dict(rows[2], issuer="third", seq=5, at_utc=25, root="grant2"))
        self.assertEqual(only(rows)["sources"], [1, 4, 5])

    def test_limit_and_invalid_tail_cannot_hide_a_withdrawal(self):
        rows = trace("memory")
        live = StageReflection(**BINDING)
        self.assertEqual(only(rows, session=live)["status"], "mismatch")
        tail = [dict(BINDING, action="withdraw", source=2, seq=3, at_utc=23), {}]
        with self.assertRaises(ContractError):
            view(rows+tail, session=live)
        with self.assertRaises(ContractError):
            view(rows, session=live)
        rows += [dict(rows[0], seq=n, at_utc=23) for n in range(3, 258)]
        self.assertEqual(only(rows[:-1])["sources"], [1, 2])
        with self.assertRaises(ContractError):
            view(rows)

    def test_version_is_safe_to_return_to_json_consumers(self):
        rows = trace("memory")
        highest = 2**53-1
        self.assertEqual(only([dict(r, version=highest) for r in rows])["version"], highest)
        for version in (2**53, 2**53+1, 10**5000):
            with self.assertRaises(ContractError):
                view([dict(r, version=version) for r in rows])

    def test_explicit_revision_removes_older_evidence_only_for_its_subject(self):
        rows = trace("memory")
        rows += [dict(r, seq=i, at_utc=i+20, version=2, root="v2-" + r["root"])
                 for i, r in enumerate(trace("memory"), 3)]
        rows += [dict(r, seq=i, at_utc=i+20, subject="peer", root="other-" + r["root"])
                 for i, r in enumerate(trace("listening"), 5)]
        session = StageReflection(**BINDING)
        self.assertEqual(len(view(rows, session=session)["comparisons"]), 3)
        revision = dict(BINDING, action="revise", seq=7, at_utc=27, subject="event", version=2)
        rows.append(revision)
        current = view(rows, session=session)["comparisons"]
        self.assertEqual([(c["subject"], c["version"], c["sources"]) for c in current],
                         [("event", 2, [3, 4]), ("peer", 1, [5, 6])])
        with self.assertRaises(ContractError):
            view(rows[:-1], session=session)
        for bad in (dict(revision, version=1), dict(revision, version=True),
                    dict(revision, version=2**53), dict(rows[0], root="reaffirm")):
            with self.assertRaises(ContractError):
                view(rows + [dict(bad, seq=8, at_utc=28)])
