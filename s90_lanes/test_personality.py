"""End-to-end read-only checks for fixed basis, edition retirement and per-turn style."""
from copy import deepcopy
from unittest import TestCase

from s90_integrated.schema import ContractError
from scripts.replay_personality98 import BASIS, decision, publication, run, session, step


class PersonalityTest(TestCase):
    def setUp(self):
        self.live, self.messages, self.rows = session(), [], []

    def send(self, row):
        return step(self.live, self.messages, self.rows, row)

    def read(self, now, **overrides):
        args = dict(decisions=self.rows, through=len(self.rows), now_utc=now, activities=[])
        return self.live.begin(self.messages, **dict(args, **overrides))

    def test_replayed_packets(self):
        self.assertEqual(run()["packets"], 64)

    def test_catalog_is_frozen_and_must_be_published_for_this_binding(self):
        p = publication()
        live = session(publication=p)
        p["basis"] = "changed"
        p["styles"][0]["expression"] = "changed"
        out = step(live, [], [], decision(1))
        profile = out["shadow"]["pas"]["profiles"]["personality"]
        self.assertTrue(profile["text"].startswith(BASIS))
        self.assertNotIn("changed", profile["text"])
        with self.assertRaises(TypeError):
            out["selected"]["sources"]["tone"] = "changed"
        for key in ("agent", "audience", "origin", "scope"):
            with self.assertRaises(ContractError):
                session(publication=dict(publication(), **{key: "other"}))
        for styles in ([], p["styles"] + [p["styles"][0]], p["styles"][1:]):
            with self.assertRaises(ContractError):
                session(publication=dict(p, styles=styles))

    def test_unreviewed_text_and_invalid_combinations_cannot_enter_profile(self):
        for change in (dict(occasion="unknown"), dict(tone="text"), dict(occasion="work", tone="warm"),
                       dict(extra="text"), dict(text="changed"), dict(scope="other"), dict(edition="old"),
                       dict(revision=True), dict(agent="other"), dict(audience="other"), dict(version=True),
                       dict(action="inference"), dict(seq=True), dict(expires_utc=1)):
            row = dict(decision(1), **change)
            with self.subTest(change=change), self.assertRaises(ContractError):
                step(session(), [], [], row)
        with self.assertRaises(ContractError):
            self.send(decision(1, "review"))

    def test_revoke_replacement_never_rolls_back_to_old_preference(self):
        self.send(decision(1, "review", length="brief"))
        self.send(decision(2, "review", tone="plain"))
        view = self.send(decision(3))["selected"]
        self.assertEqual(view["sources"], dict(tone=2, length="edition"))
        self.send(decision(4, "revoke", review=2))
        self.assertEqual(self.send(decision(5))["selected"]["sources"],
                         dict(tone="edition", length="edition"))
        with self.assertRaises(ContractError):
            self.send(decision(6, "revoke", review=1))

    def test_current_turn_only_including_revisions(self):
        self.send(decision(1, length="brief"))
        view = self.send(decision(2, id="1", version=2))["selected"]
        self.assertEqual((view["id"], view["version"], view["length"]), ("1", 2, "normal"))
        with self.assertRaises(ContractError):
            self.send(decision(3, id="1", version=1))

    def test_reject_wrong_message_and_nonconversation(self):
        for change in (dict(id="other"), dict(speaker="peer"), dict(world="fiction"),
                       dict(world="unknown"), dict(scope="other"), dict(version=2)):
            row = dict(dict(scope="local-room", id="1", version=1, text="天气", speaker="reader"), **change)
            with self.assertRaises(ContractError):
                session().begin([row], decisions=[decision(1)], through=1, now_utc=1, activities=[])

    def test_selected_decision_requires_a_current_message(self):
        with self.assertRaises(ContractError):
            session().begin([], decisions=[decision(1)], through=1, now_utc=1, activities=[])

    def test_expiration_and_unpacked_profiles_do_not_claim_selection(self):
        for live in (session(budget_utf16=1), session(budget_tokens=1)):
            view = step(live, [], [], decision(1))
            self.assertIsNone(view["selected"])
            self.assertFalse(view["shadow"]["pas"]["profiles"])
        self.rows.append(decision(1, expires_utc=2))
        self.messages.append(dict(scope="local-room", speaker="reader", id="1", version=1, text="原句"))
        self.assertIsNone(self.read(2)["selected"])

    def test_complete_prefix_and_no_rewrite(self):
        self.send(decision(1))
        before = deepcopy(self.rows)
        self.rows[0]["tone"] = "plain"
        with self.assertRaises(ContractError):
            self.read(2)
        self.assertIsNone(self.read(2, decisions=before))
        with self.assertRaises(ContractError):
            self.read(2, decisions=before, through=2)
        with self.assertRaises(ContractError):
            self.read(2, decisions=before)
        with self.assertRaises(ContractError):
            self.read(2, decisions=before, through=257)
        with self.assertRaises(ContractError):
            self.read(2, decisions=before+[decision(2)], through=2)

    def test_retirement_is_terminal_and_prevents_reply(self):
        self.send(decision(1))
        self.assertIsNone(self.send(decision(2, "retire")))
        with self.assertRaises(ContractError):
            self.send(decision(3))

    def test_clock_regression_cannot_hide_known_retirement(self):
        self.send(decision(1))
        with self.assertRaises(ContractError):
            self.read(0, decisions=self.rows + [decision(2, "retire", at_utc=1)], through=2)
        with self.assertRaises(ContractError):
            self.send(decision(2))

    def test_retirement_precedes_bad_or_missing_tail(self):
        for suffix in ([], [None], [decision(3)]):
            with self.subTest(suffix=suffix):
                live, messages, rows = session(), [], []
                step(live, messages, rows, decision(1))
                with self.assertRaises(ContractError):
                    live.begin(messages, decisions=rows+[decision(2, "retire")]+suffix,
                               through=3, now_utc=3, activities=[])
                with self.assertRaises(ContractError):
                    step(live, messages, rows+[decision(2, "review", tone="plain")], decision(3))

    def test_missing_decision_suffix_can_be_supplied(self):
        self.send(decision(1))
        self.rows.append(decision(2, "review", tone="plain"))
        with self.assertRaises(ContractError):
            self.read(3, through=3)
        self.assertEqual(self.send(decision(3))["selected"]["sources"]["tone"], 2)

    def test_decisions_rechecked_during_token_count(self):
        decisions = []
        def alter(data):
            decisions.append(decision(2, "retire", at_utc=1))
            return len(data)
        live, messages = session(count_tokens=alter), []
        with self.assertRaises(ContractError):
            step(live, messages, decisions, decision(1))
        with self.assertRaisesRegex(ContractError, "rejected stream tail"):
            step(live, messages, decisions[:1], decision(2))

    def test_counter_failure_cannot_erase_retirement(self):
        messages, rows = [], []

        def fail_once(data):
            if len(rows) == 1:
                rows.append(decision(2, "retire", at_utc=1))
                raise ContractError("counter unavailable")
            return len(data)

        live = session(count_tokens=fail_once)
        with self.assertRaises(ContractError):
            step(live, messages, rows, decision(1))
        self.assertEqual(rows[-1]["action"], "retire")
        with self.assertRaisesRegex(ContractError, "rejected stream tail"):
            step(live, messages, rows[:1], decision(2))

    def test_counter_cannot_rewrite_integer_as_boolean(self):
        messages, rows = [], []

        def rewrite(data):
            rows[0]["seq"] = True
            return len(data)

        live = session(count_tokens=rewrite)
        with self.assertRaisesRegex(ContractError, "decisions changed"):
            step(live, messages, rows, decision(1))
        with self.assertRaisesRegex(ContractError, "rejected stream tail"):
            step(live, messages, [decision(1)], decision(2))

    def test_counter_failure_with_intact_decisions_can_retry(self):
        calls = []

        def retryable(data):
            if not calls:
                calls.append(1)
                raise ValueError("local count failed")
            return len(data)

        self.live = session(count_tokens=retryable)
        with self.assertRaisesRegex(ValueError, "local count failed"):
            self.send(decision(1))
        self.assertEqual(self.read(1)["selected"]["receipt"], 1)
        self.assertIsNone(self.read(1))
