from unittest import TestCase
from time import monotonic
from unittest.mock import Mock, patch

from s90_integrated.schema import ContractError
from s90_lanes.personality_preference import Approval, PreferenceSession, binding
from scripts.replay_personality98 import BINDING, decision, publication, session


def message(key, **changes):
    row = dict(scope=BINDING["scope"], speaker=BINDING["audience"], text="这次简短些。",
               id=str(key), version=1, allow_context=True)
    return dict(row, **changes)


def project(live, messages, rows, *, now=None):
    return live.begin(messages, decisions=rows, through=len(rows),
                      now_utc=now if now is not None else rows[-1]["at_utc"], activities=[])


def prime(live, source, review, turn):
    rows = [decision(1), review, turn]
    project(live, [source], rows[:1])
    project(live, [source], rows[:2])
    return [source, message(turn["id"], text="再聊聊。")], rows


def guarded(latest, **options):
    settings = dict(scope=BINDING["scope"], agent=BINDING["agent"], audience=BINDING["audience"],
                    publication=publication(), zone="UTC", tokenizer="chars", count_tokens=len,
                    budget_tokens=1024)
    return PreferenceSession(latest=latest, **dict(settings, **options))


def approved(source, review, **changes):
    stamp = Approval(1, 1, binding(publication(), source, decision(1), review))
    return stamp._replace(**changes)


class PreferenceTests(TestCase):
    def setUp(self):
        self.latest = Mock()
        self.live = guarded(self.latest)
        self.shared = message(1, long_term_intent=True, text="以后尽量简短些。")
        self.review = decision(2, "review", length="brief")
        self.turn = decision(3)
        self.latest.return_value = approved(self.shared, self.review)

    def test_temporary_request_cannot_be_promoted(self):
        review = decision(2, "review", length="brief")
        source = message(1)
        turn = decision(3)
        self.latest.return_value = approved(source, review)
        messages, rows = prime(self.live, source, review, turn)
        with self.assertRaisesRegex(ContractError, "explicit long-term"):
            project(self.live, messages, rows)

    def test_valid_review_keeps_the_packet(self):
        messages, rows = prime(self.live, self.shared, self.review, self.turn)
        old = session(tokenizer="chars")
        prime(old, self.shared, self.review, self.turn)
        actual = project(self.live, messages, rows)
        self.assertEqual(actual, project(old, messages, rows))
        self.assertEqual(actual["selected"]["sources"]["length"], 2)
        self.assertEqual(self.latest.call_count, 2)
        self.latest.assert_called_with(2)

    def test_binding_checks_source_decision_and_review(self):
        for source, review in [(dict(self.shared, text="别改。"), self.review),
                               (self.shared, dict(self.review, length="normal")),
                               (self.shared, dict(self.review, expires_utc=401))]:
            with self.subTest(source=source, review=review):
                live = guarded(self.latest)
                messages, rows = prime(live, source, review, self.turn)
                with self.assertRaisesRegex(ContractError, "preference binding"):
                    project(live, messages, rows)

    def test_withdrawal_and_identical_redelivery_retire_the_source(self):
        for replacement in (dict(self.shared, version=2),
                            dict(scope=BINDING["scope"], speaker=BINDING["audience"],
                                 id="1", version=2, withdrawn=True)):
            with self.subTest(withdrawn=replacement.get("withdrawn")):
                live = guarded(self.latest)
                messages, rows = prime(live, self.shared, self.review, self.turn)
                messages[1:1] = [replacement, self.shared]
                self.assertIsNone(project(live, messages[:-1], rows[:2]))
                with self.assertRaisesRegex(ContractError, "explicit long-term"):
                    project(live, messages, rows)

    def test_no_authority_from_intent_or_malformed_receipt(self):
        stamp = self.latest.return_value
        for invalid in (None, tuple(stamp), stamp._replace(turn=True), stamp._replace(turn=2),
                        stamp._replace(revision=True), stamp._replace(revision=0),
                        stamp._replace(digest=bytearray(stamp.digest))):
            live = guarded(lambda seq: invalid)
            messages, rows = prime(live, self.shared, self.review, self.turn)
            with self.assertRaisesRegex(ContractError, "invalid preference approval"):
                project(live, messages, rows)

    def test_approval_changed_during_assembly(self):
        messages, rows = prime(self.live, self.shared, self.review, self.turn)
        first = self.latest.return_value
        self.latest.side_effect = (first, first._replace(revision=2))
        with self.assertRaisesRegex(ContractError, "preference approval changed"):
            project(self.live, messages, rows)

    def test_revoking_review_restores_edition(self):
        messages, rows = prime(self.live, self.shared, self.review, self.turn)
        rows[2:] = [decision(3, "revoke", review=2)]
        self.assertIsNone(project(self.live, messages[:1], rows))
        result = project(self.live, messages, rows + [decision(4, id="3")])
        self.assertEqual(result["selected"]["sources"]["length"], "edition")
        self.latest.assert_not_called()

    def test_turn_overrides_only_the_requested_axis(self):
        turn = dict(self.turn, length="normal")
        messages, rows = prime(self.live, self.shared, self.review, turn)
        self.assertEqual(project(self.live, messages, rows)["selected"]["sources"]["length"], "turn")
        self.latest.assert_not_called()
        extra = dict(self.review, tone="plain")
        live = guarded(self.latest)
        messages, rows = prime(live, self.shared, extra, turn)
        self.latest.return_value = None
        with self.assertRaisesRegex(ContractError, "invalid preference approval"):
            project(live, messages, rows)

    def test_source_deadline_checked_again_at_release(self):
        deadline = monotonic() + 60
        source = dict(self.shared, expires_at=deadline)
        self.latest.return_value = approved(source, self.review)
        messages, rows = prime(self.live, source, self.review, self.turn)
        with patch("s90_lanes.personality_preference.monotonic", side_effect=[deadline-1, deadline]):
            with self.assertRaisesRegex(ContractError, "expired preference source"):
                project(self.live, messages, rows)
        self.assertEqual(self.latest.call_count, 2)

    def test_mutating_journals_during_either_read(self):
        for read in (1, 2):
            latest = Mock()
            live = guarded(latest)
            messages, rows = prime(live, self.shared, self.review, self.turn)

            def replace(seq):
                if latest.call_count == read:
                    messages[-1]["text"] = "不同内容。"
                return self.latest.return_value

            latest.side_effect = replace
            with self.assertRaisesRegex(ContractError, "preference inputs changed"):
                project(live, messages, rows)

    def test_published_text_and_source_turn_are_bound(self):
        changed = publication()
        changed["basis"] = "另一套基础。"
        live = guarded(self.latest, publication=changed)
        messages, rows = prime(live, self.shared, self.review, self.turn)
        with self.assertRaisesRegex(ContractError, "preference binding"):
            project(live, messages, rows)
        self.latest.return_value = self.latest.return_value._replace(
            digest=binding(publication(), self.shared, decision(1, tone="plain"), self.review))
        messages, rows = prime(self.live, self.shared, self.review, self.turn)
        with self.assertRaisesRegex(ContractError, "preference binding"):
            project(self.live, messages, rows)

    def test_old_approval_cannot_return_on_another_turn(self):
        messages, rows = prime(self.live, self.shared, self.review, self.turn)
        old = self.latest.return_value
        self.latest.return_value = old._replace(revision=2)
        self.assertIsNotNone(project(self.live, messages, rows))
        self.latest.return_value = old
        with self.assertRaisesRegex(ContractError, "stale preference approval"):
            project(self.live, messages + [message(4)], rows + [decision(4)])

    def test_seen_withdrawal_stops_replay_of_an_earlier_approval(self):
        messages, rows = prime(self.live, self.shared, self.review, self.turn)
        old = self.latest.return_value
        self.assertIsNotNone(project(self.live, messages, rows))
        self.latest.return_value = None
        messages.append(message(4))
        rows.append(decision(4))
        with self.assertRaisesRegex(ContractError, "invalid preference approval"):
            project(self.live, messages, rows)
        self.latest.return_value = old
        with self.assertRaisesRegex(ContractError, "stale preference approval"):
            project(self.live, messages + [message(5)], rows + [decision(5)])

    def test_late_higher_revision_is_remembered_after_refusal(self):
        messages, rows = prime(self.live, self.shared, self.review, self.turn)
        old = self.latest.return_value
        self.latest.side_effect = (old, old._replace(revision=2))
        with self.assertRaisesRegex(ContractError, "preference approval changed"):
            project(self.live, messages, rows)
        self.latest.side_effect = None
        with self.assertRaisesRegex(ContractError, "stale preference approval"):
            project(self.live, messages + [message(4)], rows + [decision(4)])

    def test_absent_approval_stops_before_counting(self):
        counter = Mock(side_effect=len)
        live = guarded(self.latest, count_tokens=counter)
        messages, rows = prime(live, self.shared, self.review, self.turn)
        counter.reset_mock()
        self.latest.return_value = None
        with self.assertRaisesRegex(ContractError, "invalid preference approval"):
            project(live, messages, rows)
        counter.assert_not_called()

    def test_expired_review_and_different_occasion_need_no_approval(self):
        for review in (dict(self.review, expires_utc=3), dict(self.review, occasion="work")):
            live = guarded(self.latest)
            messages, rows = prime(live, self.shared, review, self.turn)
            result = project(live, messages, rows)
            self.assertEqual(result["selected"]["length"], "normal")
            self.assertEqual(result["selected"]["sources"]["length"], "edition")
        self.latest.assert_not_called()

    def test_occasion_and_audience_cannot_be_rebound(self):
        for review in (dict(self.review, audience="peer"), dict(self.review, occasion="work")):
            live = guarded(self.latest)
            messages, rows = prime(live, self.shared, self.review, self.turn)
            self.latest.return_value = approved(self.shared, review)
            with self.assertRaisesRegex(ContractError, "wrong preference binding"):
                project(live, messages, rows)

    def test_approval_denial_is_local_to_one_review(self):
        messages, rows = prime(self.live, self.shared, self.review, self.turn)
        self.latest.return_value = None
        with self.assertRaisesRegex(ContractError, "invalid preference approval"):
            project(self.live, messages, rows)
        fresh = decision(4, "review", tone="plain")
        self.assertIsNone(project(self.live, messages, rows + [fresh]))
        self.latest.return_value = approved(self.shared, fresh)
        view = project(self.live, messages + [message(5)], rows + [fresh, decision(5)])
        self.assertEqual(view["selected"]["sources"], {"length": "edition", "tone": 4})
