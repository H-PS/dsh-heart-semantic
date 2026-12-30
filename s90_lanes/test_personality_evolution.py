from copy import deepcopy
from unittest import TestCase

from s90_integrated.schema import ContractError
from s90_lanes.personality_evolution import PersonalityEvolution


DAY = 86400
NOW = DAY + 20


def evidence(identifier, context, source, *, value="warm", status="confirmed", at_utc=10):
    return dict(id=identifier, scope="private", actor="owner", audience="voice",
                context=context, trait="tone", value=value, at_utc=at_utc,
                status=status, source_kind="feedback", source_id=source, expires_utc=10*DAY)


class PersonalityEvolutionTests(TestCase):
    def setUp(self):
        self.evolution = self.ledger()

    def ledger(self, **options):
        return PersonalityEvolution(scope="private", actor="owner", audience="voice", reviewer="host",
                                    initial_traits={"tone": "plain", "length": "normal"}, **options)

    def test_single_feedback_stays_out_and_two_contexts_create_pending_candidate(self):
        one = self.evolution.propose([evidence("e1", "work", "s1")], audience="voice", now_utc=NOW)
        self.assertFalse(one["candidates"])
        before = self.evolution.snapshot()
        two = self.evolution.propose([
            evidence("e1", "work", "s1"), evidence("e2", "home", "s2", at_utc=DAY + 10)],
            audience="voice", now_utc=NOW)
        self.assertEqual(len(two["candidates"]), 1)
        candidate = two["candidates"][0]
        self.assertEqual(candidate["status"], "pending_review")
        self.assertFalse(candidate["published"])
        self.assertEqual(self.evolution.snapshot()["current"], before["current"])

    def test_publish_requires_approval_and_changes_one_immutable_edition(self):
        candidate = self.evolution.propose([
            evidence("e1", "work", "s1"), evidence("e2", "home", "s2", at_utc=DAY + 10)],
            audience="voice", now_utc=NOW)["candidates"][0]
        with self.assertRaises(ContractError):
            self.evolution.publish(candidate["id"], at_utc=NOW + 1)
        review = self.evolution.review(candidate["id"], reviewer="host", decision="approve", at_utc=NOW + 1)
        self.assertEqual(review["decision"], "approve")
        edition = self.evolution.publish(candidate["id"], at_utc=NOW + 2)
        self.assertEqual(edition["traits"]["tone"], "warm")
        self.assertEqual(edition["revision"], 2)
        self.assertEqual(self.evolution.snapshot()["current"]["edition"], "edition-2")
        self.assertEqual(len(self.evolution.snapshot()["editions"]), 2)

    def test_rejected_candidate_cannot_publish_and_actor_cannot_review(self):
        candidate = self.evolution.propose([
            evidence("e1", "work", "s1", value="direct"), evidence("e2", "home", "s2", value="direct", at_utc=DAY + 10)],
            audience="voice", now_utc=NOW)["candidates"][0]
        with self.assertRaises(ContractError):
            self.evolution.review(candidate["id"], reviewer="owner", decision="approve", at_utc=NOW + 1)
        self.evolution.review(candidate["id"], reviewer="host", decision="reject", at_utc=NOW + 1)
        with self.assertRaises(ContractError):
            self.evolution.publish(candidate["id"], at_utc=NOW + 2)

    def test_rollback_is_additive_and_keeps_prior_editions(self):
        candidate = self.evolution.propose([
            evidence("e1", "work", "s1"), evidence("e2", "home", "s2", at_utc=DAY + 10)],
            audience="voice", now_utc=NOW)["candidates"][0]
        self.evolution.review(candidate["id"], reviewer="host", decision="approve", at_utc=NOW + 1)
        published = self.evolution.publish(candidate["id"], at_utc=NOW + 2)
        rolled = self.evolution.rollback("edition-1", reviewer="host", at_utc=NOW + 3)
        self.assertEqual(rolled["traits"], {"tone": "plain", "length": "normal"})
        self.assertEqual(rolled["rollback_of"], published["edition"])
        snapshot = self.evolution.snapshot()
        self.assertEqual([item["edition"] for item in snapshot["editions"]],
                         ["edition-1", "edition-2", "edition-3"])

    def test_withdrawn_foreign_or_unstable_evidence_is_rejected(self):
        cases = [
            [evidence("e1", "work", "s1", status="withdrawn"), evidence("e2", "home", "s2", at_utc=DAY + 10)],
            [evidence("e1", "work", "s1"), dict(evidence("e2", "home", "s2", at_utc=DAY + 10), actor="other")],
            [evidence("e1", "work", "s1"), evidence("e2", "work", "s1")],
        ]
        for rows in cases:
            with self.subTest(rows=rows), self.assertRaises(ContractError):
                self.evolution.propose(rows, audience="voice", now_utc=NOW)

    def test_snapshot_is_read_only_and_evidence_input_is_not_mutated(self):
        rows = [evidence("e1", "work", "s1"), evidence("e2", "home", "s2", at_utc=DAY + 10)]
        original = deepcopy(rows)
        self.evolution.propose(rows, audience="voice", now_utc=NOW)
        self.assertEqual(rows, original)
        snapshot = self.evolution.snapshot()
        with self.assertRaises(TypeError):
            snapshot["editions"].append({})

    def propose(self, *rows, now=NOW):
        return self.evolution.propose(list(rows), audience="voice", now_utc=now)["candidates"]

    def test_time_and_context_must_be_independent_on_the_same_pair(self):
        early = evidence("a", "home", "r1")
        late = evidence("b", "work", "r2", at_utc=DAY + 10)
        for delta in (0, 1, DAY - 1):
            with self.subTest(delta=delta):
                self.evolution = self.ledger()
                self.assertFalse(self.propose(early, dict(late, at_utc=10 + delta)))
        self.evolution = self.ledger()
        middle = evidence("c", "away", "r3", at_utc=DAY // 2)
        self.assertFalse(self.propose(early, middle, dict(late, context="home")))
        self.evolution = self.ledger()
        self.assertEqual(len(self.propose(early, late)), 1)

    def test_counterevidence_and_aliases_cannot_inflate_support(self):
        early = evidence("a", "home", "r1")
        late = evidence("b", "work", "r2", at_utc=DAY + 10)
        opposite = evidence("c", "park", "r3", value="direct")
        self.assertFalse(self.propose(early, late, opposite))
        with self.assertRaises(ContractError):
            self.propose(early, late, dict(opposite, value="warm", source_id="r2"))
        self.assertFalse(self.evolution.snapshot()["proposals"])

    def test_conflicting_suffix_retires_approved_candidate(self):
        early = evidence("a", "home", "r1")
        late = evidence("b", "work", "r2", at_utc=DAY + 10)
        proposal = self.propose(early, late)[0]["id"]
        self.evolution.review(proposal, reviewer="host", decision="approve", at_utc=NOW)
        self.assertFalse(self.propose(evidence("c", "away", "r3", value="direct")))
        with self.assertRaises(ContractError):
            self.evolution.publish(proposal, at_utc=NOW + 1)
        self.assertFalse(self.propose(early, late, now=NOW + 1))

    def test_no_partial_candidate_from_invalid_second_group(self):
        before = self.evolution.snapshot()
        with self.assertRaises(ContractError):
            self.propose(dict(evidence("a", "home", "r1"), trait="length", value="brief"),
                         dict(evidence("b", "work", "r2", at_utc=DAY+10), trait="length", value="brief"),
                         evidence("c", "home", "r3"), evidence("d", "home", "r4"))
        self.assertEqual(self.evolution.snapshot(), before)

    def test_evidence_identity_pinned_across_calls_and_order_independent(self):
        a = evidence("a", "home", "r1")
        b = evidence("b", "work", "r2", at_utc=DAY + 10)
        self.assertFalse(self.propose(a))
        self.assertEqual(self.propose(b), self.propose(b, a))
        self.assertEqual(len(self.evolution.snapshot()["proposals"]), 1)
        for changed in (dict(a, source_kind="review"), dict(a, id="renamed"),
                        dict(b, at_utc=DAY+9), dict(a, value="direct")):
            with self.subTest(changed=changed), self.assertRaises(ContractError):
                self.propose(changed)

    def test_untyped_and_noncanonical_fields_are_contract_errors(self):
        for change in (dict(trait=[]), dict(value={}), dict(source_kind=[]),
                       dict(context="home "), dict(at_utc=True), dict(status="reported")):
            with self.subTest(change=change), self.assertRaises(ContractError):
                self.propose(dict(evidence("a", "home", "r1"), **change))

    def pending(self):
        return self.propose(evidence("a", "home", "r1"),
                            evidence("b", "work", "r2", at_utc=DAY+10))[0]["id"]

    def approve(self, proposal, at=NOW+1):
        self.evolution.review(proposal, reviewer="host", decision="approve", at_utc=at)

    def test_non_owner_is_not_necessarily_the_bound_reviewer(self):
        proposal = self.pending()
        with self.assertRaises(ContractError):
            self.evolution.review(proposal, reviewer="peer", decision="approve", at_utc=NOW)
        self.approve(proposal)
        self.evolution.publish(proposal, at_utc=NOW+2)
        with self.assertRaises(ContractError):
            self.evolution.rollback("edition-1", reviewer="peer", at_utc=NOW+3)

    def test_scope_cannot_change_audience_even_with_matching_evidence(self):
        self.pending()
        rows = [dict(evidence("other", "work", "other"), audience="public")]
        with self.assertRaises(ContractError):
            self.evolution.propose(rows, audience="public", now_utc=NOW)

    def test_review_publication_and_rollback_require_monotonic_clock(self):
        proposal = self.pending()
        with self.assertRaises(ContractError):
            self.approve(proposal, NOW-1)
        self.approve(proposal)
        with self.assertRaises(ContractError):
            self.evolution.publish(proposal, at_utc=NOW)
        self.evolution.publish(proposal, at_utc=NOW+2)
        with self.assertRaises(ContractError):
            self.evolution.rollback("edition-1", reviewer="host", at_utc=NOW+1)
        with self.assertRaises(ContractError):
            self.evolution.rollback("edition-2", reviewer="host", at_utc=NOW+2)
        self.assertEqual(len(self.evolution.snapshot()["editions"]), 2)

    def test_inconsistent_initial_edition_cannot_overwrite_first_version(self):
        with self.assertRaises(ContractError):
            self.ledger(edition="edition-2", revision=1)

    def publish_tone(self):
        key = self.pending()
        self.approve(key)
        return self.evolution.publish(key, at_utc=NOW+2)

    def publish_length(self):
        pair = [dict(evidence(i, ctx, root, at_utc=at), trait="length", value="brief")
                for i, ctx, root, at in (("c", "park", "r3", 11), ("d", "work", "r4", DAY+11))]
        key = self.propose(*pair, now=NOW+3)[0]["id"]
        self.approve(key, NOW+4)
        return self.evolution.publish(key, at_utc=NOW+5)

    def test_withdrawal_cannot_be_hidden_by_malformed_suffix(self):
        p = self.pending()
        self.approve(p)
        with self.assertRaises(ContractError):
            self.propose(evidence("a", "home", "r1", status="withdrawn"), None, now=NOW+2)
        with self.assertRaises(ContractError):
            self.evolution.publish(p, at_utc=NOW+3)
        with self.assertRaises(ContractError):
            self.propose(evidence("a", "home", "r1"), now=NOW+4)
        self.assertEqual(self.evolution.snapshot()["proposals"][0]["status"], "retired")

    def test_withdraw_parent_retires_descendant_and_never_resurrects(self):
        tone = self.publish_tone()
        child = self.publish_length()
        self.evolution.withdraw("r1", reviewer="host", at_utc=NOW+6)
        snap = self.evolution.snapshot()
        self.assertEqual(snap["current"]["traits"], {"tone": "plain", "length": "normal"})
        self.assertEqual(snap["current"]["rollback_of"], child["edition"])
        self.assertEqual(snap["current"]["rollback_to"], "edition-1")
        self.assertEqual(snap["retired_editions"], ["edition-2", "edition-3"])
        self.assertEqual(snap["editions"][1:3], [tone, child])
        self.evolution.withdraw("r1", reviewer="host", at_utc=NOW+7)
        for invalid in ("edition-2", "edition-3"):
            with self.assertRaises(ContractError):
                self.evolution.rollback(invalid, reviewer="host", at_utc=NOW+8)
        self.assertEqual(len(self.evolution.snapshot()["editions"]), 4)

    def test_withdraw_child_then_parent_follows_selected_branch(self):
        self.publish_tone()
        self.publish_length()
        with self.assertRaises(ContractError):
            self.evolution.withdraw("r4", reviewer="peer", at_utc=NOW+6)
        self.evolution.withdraw("r4", reviewer="host", at_utc=NOW+6)
        current = self.evolution.snapshot()["current"]
        self.assertEqual((current["revision"], current["traits"]), (4, {"tone": "warm", "length": "normal"}))
        self.evolution.withdraw("r2", reviewer="host", at_utc=NOW+7)
        self.assertEqual(self.evolution.snapshot()["current"]["rollback_to"], "edition-1")
        self.assertEqual(self.evolution.snapshot()["retired_editions"], ["edition-2", "edition-3", "edition-4"])

    def test_manual_rollback_cannot_reopen_an_abandoned_branch(self):
        self.publish_tone()
        self.evolution.rollback("edition-1", reviewer="host", at_utc=NOW+3)
        for target in ("edition-1", "edition-2"):
            with self.subTest(target=target), self.assertRaises(ContractError):
                self.evolution.rollback(target, reviewer="host", at_utc=NOW+4)
        self.evolution.withdraw("r2", reviewer="host", at_utc=NOW+5)
        self.assertEqual(self.evolution.snapshot()["current"]["revision"], 3)

    def test_expiry_is_exclusive_for_review_publish_and_current(self):
        for phase in ("review", "publish", "current"):
            with self.subTest(phase=phase):
                self.evolution = self.ledger()
                key = self.propose(dict(evidence("a", "home", "r1"), expires_utc=NOW+3),
                                   evidence("b", "work", "r2", at_utc=DAY+10))[0]["id"]
                if phase == "review":
                    with self.assertRaises(ContractError):
                        self.approve(key, NOW+3)
                else:
                    self.approve(key)
                    if phase == "publish":
                        with self.assertRaises(ContractError):
                            self.evolution.publish(key, at_utc=NOW+3)
                    else:
                        self.evolution.publish(key, at_utc=NOW+2)
                snap = self.evolution.snapshot(now_utc=NOW+3)
                self.assertEqual(snap["current"]["traits"]["tone"], "plain")
                self.assertEqual(snap["current"]["revision"], 3 if phase == "current" else 1)
                with self.assertRaises(ContractError):
                    self.evolution.snapshot(now_utc=NOW+2)

    def test_repeated_review_publish_and_stale_sibling_are_rejected(self):
        p = self.pending()
        q = self.propose(dict(evidence("c", "home", "r3"), trait="length", value="brief"),
                         dict(evidence("d", "work", "r4", at_utc=DAY+10), trait="length", value="brief"))[0]["id"]
        self.approve(p)
        self.approve(q)
        with self.assertRaises(ContractError):
            self.approve(p)
        self.evolution.publish(p, at_utc=NOW+2)
        for key in (p, q):
            with self.assertRaises(ContractError):
                self.evolution.publish(key, at_utc=NOW+2)
        self.assertEqual(self.evolution.snapshot()["proposals"][1]["status"], "superseded")

    def test_repeated_exact_withdrawal_has_a_receipt_and_no_new_edition(self):
        self.publish_tone()
        control = evidence("a", "home", "r1", status="withdrawn")
        for now in (NOW+3, NOW+4):
            packet = self.evolution.propose([control], audience="voice", now_utc=now)
            self.assertFalse(packet["candidates"])
            self.assertEqual(packet["retired_sources"], ["r1"])
        self.assertEqual(len(self.evolution.snapshot()["editions"]), 3)
        self.assertEqual(len(self.evolution.snapshot()["retirements"]), 1)

    def test_unbound_withdrawal_cannot_retire_another_scope(self):
        p = self.pending()
        for change in (dict(scope="other"), dict(at_utc=2), dict(actor="peer"),
                       dict(audience="public"), dict(source_kind="review")):
            with self.assertRaises(ContractError):
                self.propose(dict(evidence("a", "home", "r1", status="withdrawn"), **change))
        self.approve(p)
        self.assertEqual(self.evolution.publish(p, at_utc=NOW+2)["revision"], 2)

    def test_known_revocation_before_first_ingest_blocks_replay(self):
        self.evolution.withdraw("r1", reviewer="host", at_utc=1)
        with self.assertRaises(ContractError):
            self.pending()
        self.assertFalse(self.evolution.snapshot()["proposals"])

    def test_published_evidence_can_only_be_reused_after_rollback_with_fresh_support(self):
        self.publish_tone()
        self.evolution.rollback("edition-1", reviewer="host", at_utc=NOW+3)
        self.assertFalse(self.propose(evidence("a", "home", "r1"), now=NOW+4))
        self.assertFalse(self.propose(evidence("c", "play", "r3", at_utc=NOW+4), now=NOW+4))
        self.assertEqual(len(self.propose(evidence("d", "park", "r4", at_utc=NOW+4+DAY),
                                          now=NOW+4+DAY)), 1)

    def recover(self, raw, at=NOW+8, **changes):
        from hashlib import sha256
        options = dict(scope="private", actor="owner", reviewer="host", audience="voice",
                       expected_sha256=sha256(raw).hexdigest(), now_utc=at)
        return PersonalityEvolution.restore(raw, **dict(options, **changes))

    def test_replay_preserves_retirement_even_on_rejected_tail(self):
        self.publish_tone()
        self.publish_length()
        with self.assertRaises(ContractError):
            self.propose(None, evidence("a", "home", "r1", status="withdrawn"), now=NOW+8)
        raw = self.evolution.checkpoint()
        restored = self.recover(raw)
        self.assertEqual(restored.snapshot(), self.evolution.snapshot())
        self.assertEqual(restored.checkpoint(), raw)
        with self.assertRaises(ContractError):
            restored.rollback("edition-3", reviewer="host", at_utc=NOW+9)
        self.assertEqual(restored.snapshot()["current"]["revision"], 4)

    def test_checkpoint_requires_pinned_identity_clock_and_digest(self):
        from hashlib import sha256
        self.publish_tone()
        old = self.evolution.checkpoint()
        self.evolution.withdraw("r2", reviewer="host", at_utc=NOW+4)
        pinned = sha256(self.evolution.checkpoint()).hexdigest()
        for changes in (dict(scope="else"), dict(actor="else"), dict(reviewer="else"),
                        dict(audience="else"), dict(at=NOW), dict(expected_sha256=pinned)):
            with self.subTest(changes=changes), self.assertRaises(ContractError):
                self.recover(old, **changes)
        for bad in (old[:-5], b"null", b'{"schema":true}', old + b" "):
            with self.assertRaises(ContractError):
                self.recover(bad)

    def test_replay_rechecks_decisions_and_applies_elapsed_expiry(self):
        import json
        self.publish_tone()
        raw = self.evolution.checkpoint()
        data = json.loads(raw)
        data["commands"].pop(1)
        with self.assertRaises(ContractError):
            self.recover(json.dumps(data, sort_keys=True, separators=(",", ":")).encode())
        restored = self.recover(raw, at=10*DAY)
        self.assertEqual(restored.snapshot()["current"]["revision"], 3)
        self.assertEqual(restored.snapshot()["current"]["traits"]["tone"], "plain")
        self.assertEqual(restored.snapshot(), self.evolution.snapshot(now_utc=10*DAY))

    def test_replay_preserves_pending_then_rejected_and_manual_rollback(self):
        p = self.pending()
        old = self.evolution.checkpoint()
        self.evolution = self.recover(old, at=NOW)
        self.evolution.review(p, reviewer="host", decision="reject", at_utc=NOW)
        self.publish_length()
        self.evolution.rollback("edition-1", reviewer="host", at_utc=NOW+7)
        restored = self.recover(self.evolution.checkpoint())
        self.assertEqual(restored.snapshot(), self.evolution.snapshot())
        with self.assertRaises(ContractError):
            restored.publish(p, at_utc=NOW+9)

    def test_timeline_redacts_private_fields_and_replays_in_command_order(self):
        self.publish_tone()
        self.evolution.withdraw("r1", reviewer="host", at_utc=NOW+2)
        expected = [dict(at=at, version=version, kind=kind, evidence=index)
                    for at, version, kind, index in (
                        (NOW, 1, "candidate", 1), (NOW+1, 1, "review", 2),
                        (NOW+2, 2, "publish", 3), (NOW+2, 2, "retire", 4), (NOW+2, 3, "rollback", 4))]
        timeline = self.evolution.timeline(now_utc=NOW+3)
        self.assertEqual(timeline, expected)
        with self.assertRaises(TypeError):
            timeline[0]["version"] = 10
        self.assertEqual(self.recover(self.evolution.checkpoint()).timeline(now_utc=NOW+9), expected)
