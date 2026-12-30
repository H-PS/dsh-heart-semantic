from dataclasses import asdict
import os
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from checks import s90_refresh as refresh
from checks import s90_suite as suite


class InventoryTests(TestCase):
    def setUp(self):
        self.probe = suite.PROBES["anchor"]
        self.name = self.probe.target
        self.record = dict(**asdict(self.probe), command="python -B -m unittest " + self.name,
                           caught=self.name, runs=[dict(seed=seed, wall_ms=1, tests_ms={self.name: .5})
                                                   for seed in (11, 23, 47)])
        self.tests = [self.name, suite.FROZEN + "a", suite.FROZEN + "b", "fresh.T.test_missing"]

    def index(self):
        with patch.object(suite, "PROBES", {"anchor": self.probe}):
            return suite.inventory({"anchor": self.record}, [("file", "digest", self.tests)])

    def test_unknowns_are_not_waived(self):
        self.assertEqual(self.index()["counts"], dict(core=1, affected=0, release=2,
                                                       unclassified=1, historical=0, retired=0))
        self.tests.remove(self.name)
        with self.assertRaises(ValueError):
            self.index()

    def test_wrong_witness_or_skipped_replay(self):
        for key, value in (("caught", "other"), ("runs", self.record["runs"][:2]), ("command", "")):
            with patch.dict(self.record, {key: value}), self.assertRaises(ValueError):
                self.index()
        self.record["runs"][1]["tests_ms"].clear()
        with self.assertRaises(ValueError):
            self.index()

    def test_ambiguous_mutation_site_rejected(self):
        from dataclasses import replace
        with self.assertRaises(ValueError):
            suite.mutate(replace(self.probe, before="matches"))

    def test_direct_implementation_change_alters_input_even_with_unchanged_tests(self):
        original = suite.inputs()
        path = "s90_lanes/gateway.py"
        read = Path.read_bytes

        def edited(file):
            data = read(file)
            return data + b"\n" if file == suite.ROOT / path else data

        with patch.object(Path, "read_bytes", edited):
            changed = suite.inputs()
        self.assertEqual([name for name in original if original[name] != changed[name]], [path])
        for probe in suite.PROBES.values():
            module = probe.function.split(":")[0].replace(".", "/") + ".py"
            self.assertEqual(original[module], suite.digest((suite.ROOT / module).read_bytes()))

    def test_repeated_seed_and_invalid_costs_are_not_three_valid_runs(self):
        second = self.record["runs"][1]
        for values in (dict(seed=11), dict(seed=23.0), dict(wall_ms=float("inf")), dict(wall_ms=True),
                       dict(tests_ms={self.name: float("inf")}), dict(tests_ms={self.name: False})):
            with self.subTest(values=values), patch.dict(second, values), self.assertRaises(ValueError):
                self.index()

    def test_static_method_fault_hits_only_the_intended_witness(self):
        probe = suite.PROBES["draft"]
        result = suite.run(["draft"], fault=True)
        self.assertEqual(list(result["tests_ms"]), [probe.target + "." + probe.witness])

    def test_dreaming_and_evolution_faults_have_distinct_witnesses(self):
        for name in ("dreaming", "evolution"):
            with self.subTest(name=name):
                probe = suite.PROBES[name]
                self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]),
                                 [probe.target + "." + probe.witness])

    def test_catalog_mutations_hit_writer_and_argument_assertions(self):
        for name in ("catalog", "catalog_fields", "catalog_watermark", "catalog_approval"):
            with self.subTest(name=name):
                self.assertIn(name, suite.PROBES)
                probe = suite.PROBES[name]
                self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]),
                                 [probe.target + "." + probe.witness])

    def test_short_window_voice_withdrawal_and_outstanding_approval_are_observed(self):
        cases = {
            "deadline": "test_older_long_window_cannot_consume_only_short_slot",
            "reviewed_voice": "test_counting_race_blocks_delivery_and_old_pins_cannot_reopen",
            "catalog_immediate": "test_separate_approval_cannot_be_spent_by_immediate_path",
        }
        for name, method in cases.items():
            with self.subTest(name=name):
                self.assertTrue(name in suite.PROBES)
                probe = suite.PROBES[name]
                self.assertEqual(probe.layer, "affected")
                self.assertEqual(probe.witness.split(".")[-1], method)
                self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]),
                                 [probe.target + "." + probe.witness])

    def test_self_history_cannot_skip_final_host_read(self):
        self.assertTrue("self_history" in suite.PROBES)
        probe = suite.PROBES["self_history"]
        self.assertEqual(probe.layer, "affected")
        self.assertEqual(probe.witness, "SelfHistoryTests.test_pin_changes_while_reading")
        self.assertEqual(list(suite.run(["self_history"], fault=True)["tests_ms"]),
                         [probe.target + "." + probe.witness])

    def test_personality_epoch_cannot_migrate_a_message_deadline(self):
        self.assertIn("person_epoch", suite.PROBES.keys())
        probe = suite.PROBES["person_epoch"]
        self.assertEqual(probe.layer, "affected")
        self.assertEqual(probe.witness,
                         "EpochRecovery.test_higher_clock_never_imports_a_finite_grant_even_outside_the_window")
        self.assertEqual(list(suite.run(["person_epoch"], fault=True)["tests_ms"]),
                         [probe.target + "." + probe.witness])

    def test_person_journal_rejects_numeric_aliases(self):
        self.assertIn("person_journal", suite.PROBES.keys())
        probe = suite.PROBES["person_journal"]
        self.assertEqual(probe.layer, "affected")
        self.assertEqual(probe.witness, "JournalTests.test_equal_scalars_can_change_canonical_bytes")
        self.assertEqual(list(suite.run(["person_journal"], fault=True)["tests_ms"]),
                         [probe.target + "." + probe.witness])

    def test_draft_relay_cannot_lose_the_final_application_guard(self):
        self.assertIn("draft_relay", suite.PROBES.keys())
        probe = suite.PROBES["draft_relay"]
        self.assertEqual(probe.layer, "affected")
        self.assertEqual(probe.witness,
                         "DraftRelayTests.test_drain_interruption_after_claim_does_not_leave_a_writable_reservation")
        self.assertEqual(list(suite.run(["draft_relay"], fault=True)["tests_ms"]),
                         [probe.target + "." + probe.witness])

    def test_preference_handoff_cannot_forget_a_denied_head(self):
        name = "person_preference_handoff"
        self.assertTrue(name in suite.PROBES)
        probe = suite.PROBES[name]
        self.assertEqual((probe.layer, probe.target), ("affected", "s90_lanes.test_preference_recovery"))
        self.assertEqual(probe.witness, "RecoveryTests.test_late_denial_survives_reconnection")
        self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]), [probe.target + "." + probe.witness])

    def test_preference_retry_and_relay_reexport_have_distinct_witnesses(self):
        cases = (
            ("person_preference_retry", "scripts.test_preference_history.PreferenceHistoryTests."
             "test_late_authoritative_change_cannot_be_undone_by_replay"),
            ("relay_crash_clock", "scripts.test_relay_crash.CrashTests."
             "test_reexport_requires_exact_current_clock_and_original_evidence"),
        )
        for group, target in cases:
            with self.subTest(group=group):
                self.assertIn(group, suite.PROBES.keys())
                probe = suite.PROBES[group]
                self.assertEqual((probe.layer, probe.target, probe.witness), ("affected", target, ""))
                for fault in (False, True):
                    self.assertEqual(list(suite.run([group], fault=fault)["tests_ms"]), [target])

    def test_relay_history_cannot_ignore_a_profile_withdrawal(self):
        self.assertIn("relay_history", suite.PROBES)
        probe = suite.PROBES["relay_history"]
        self.assertEqual(probe.layer, "affected")
        self.assertEqual(probe.function, "s90_lanes.draft_relay:_profile_digest")
        self.assertEqual(list(suite.run(["relay_history"], fault=True)["tests_ms"]),
                         [probe.target + "." + probe.witness])

    def test_person_delivery_requires_commit_readback(self):
        self.assertIn("person_delivery", suite.PROBES.keys())
        probe = suite.PROBES["person_delivery"]
        self.assertEqual(probe.layer, "affected")
        self.assertEqual(probe.witness, "DeliveryTests.test_read_back_the_new_pin_even_after_true")
        self.assertEqual(list(suite.run(["person_delivery"], fault=True)["tests_ms"]),
                         [probe.target + "." + probe.witness])

    def test_self_origin_rejects_copied_observations(self):
        self.assertIn("self_origin", suite.PROBES.keys())
        probe = suite.PROBES["self_origin"]
        self.assertEqual(probe.layer, "affected")
        self.assertEqual(probe.witness, "OriginTests.test_derived_return_is_not_an_observation")
        self.assertEqual(list(suite.run(["self_origin"], fault=True)["tests_ms"]),
                         [probe.target + "." + probe.witness])

    def test_self_direction_rejects_late_copies(self):
        self.assertIn("self_direction", suite.PROBES.keys())
        probe = suite.PROBES["self_direction"]
        self.assertEqual(probe.layer, "affected")
        self.assertEqual(probe.witness, "DirectionTests.test_sequence_is_not_a_dependency")
        self.assertEqual(list(suite.run(["self_direction"], fault=True)["tests_ms"]),
                         [probe.target + "." + probe.witness])

    def test_preference_rechecks_approval_after_assembly(self):
        self.assertIn("person_preference", suite.PROBES.keys())
        probe = suite.PROBES["person_preference"]
        self.assertEqual(probe.layer, "affected")
        self.assertEqual(probe.witness, "PreferenceTests.test_approval_changed_during_assembly")
        self.assertEqual(list(suite.run(["person_preference"], fault=True)["tests_ms"]),
                         [probe.target + "." + probe.witness])

    def test_refresh_group_order_and_bounded_parallelism(self):
        from threading import Barrier

        names = list(suite.PROBES)[:3]
        rendezvous = Barrier(3, timeout=10)

        def overlap(name):
            rendezvous.wait()
            return name

        with patch.object(suite, "exercise", side_effect=overlap) as called:
            result = refresh.exercise_groups(names, 3)
            self.assertEqual(called.call_count, 3)
            self.assertEqual(list(result.items()), [(n, n) for n in names])
        with patch.object(suite, "exercise", side_effect=lambda n: n):
            self.assertEqual(refresh.exercise_groups(names, 1), result)
        for invalid in (0, True, 1.0, 4):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                refresh.exercise_groups(names, invalid)

    def test_parallel_refresh_propagates_a_failed_group(self):
        with patch.object(suite, "exercise", side_effect=ValueError("mutation escaped")):
            with self.assertRaisesRegex(ValueError, "mutation escaped"):
                refresh.exercise_groups(list(suite.PROBES)[:3], 2)

    def test_parallel_refresh_keeps_every_serial_publication_check(self):
        import ast
        import inspect

        serial = ast.parse(inspect.getsource(suite.refresh)).body[0].body
        parallel = ast.parse(inspect.getsource(refresh.refresh)).body[0].body
        self.assertEqual(ast.unparse(parallel[0]), "split_runner(Path(suite.__file__).read_bytes())")
        self.assertEqual(len(serial) + 1, len(parallel))
        for original, scheduled in zip(serial, parallel[1:], strict=True):
            if ast.unparse(original) == "groups = {name: exercise(name) for name in PROBES}":
                self.assertEqual(ast.unparse(scheduled), "groups = exercise_groups(PROBES, workers)")
            else:
                self.assertEqual(ast.dump(original), ast.dump(scheduled))

    def test_feedback_delivery_requires_the_last_progress_read(self):
        self.assertTrue("feedback_watermark" in suite.PROBES)
        probe = suite.PROBES["feedback_watermark"]
        self.assertEqual(probe.layer, "affected")
        self.assertEqual(probe.witness, "WatermarkTests.test_replay_in_flight_loses_to_later_undo")
        self.assertEqual(list(suite.run(["feedback_watermark"], fault=True)["tests_ms"]),
                         [probe.target + "." + probe.witness])

    def test_group_review_cannot_publish_if_another_reader_advanced(self):
        self.assertIn("group_review", suite.PROBES)
        probe = suite.PROBES["group_review"]
        self.assertEqual(probe.layer, "affected")
        self.assertEqual(probe.witness, "ReviewTests.test_peer_progress_during_validation_prevents_publication")
        self.assertEqual(list(suite.run(["group_review"], fault=True)["tests_ms"]),
                         [probe.target + "." + probe.witness])

    def test_reissued_receipt_cannot_supply_stage_independence(self):
        self.assertIn("reflection_lineage", suite.PROBES)
        probe = suite.PROBES["reflection_lineage"]
        self.assertEqual(probe.layer, "affected")
        self.assertEqual(probe.witness, "LineageTests.test_reissued_report_is_not_an_independent_reading")
        self.assertEqual(list(suite.run(["reflection_lineage"], fault=True)["tests_ms"]),
                         [probe.target + "." + probe.witness])

    def test_reopened_lineage_verifies_the_committed_parent_edges(self):
        name = "reflection_authority"
        self.assertIn(name, suite.PROBES)
        probe = suite.PROBES[name]
        self.assertEqual(probe.layer, "affected")
        self.assertEqual(probe.witness, "AuthorityTests.test_equal_length_cannot_erase_a_parent")
        self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]),
                         [probe.target + "." + probe.witness])

    def test_catchup_must_preserve_the_next_known_wake(self):
        name = "agenda_catchup"
        self.assertIn(name, list(suite.PROBES))
        probe = suite.PROBES[name]
        self.assertEqual((probe.layer, probe.target), ("affected", "s90_lanes.test_catchup_agenda"))
        self.assertEqual(probe.witness,
                         "CatchUpTests.test_optional_slow_observer_must_not_displace_a_known_future_trigger")
        self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]), [probe.target + "." + probe.witness])

    def test_wake_policy_and_replay_detect_lost_deadlines(self):
        cases = {
            "agenda_wake": ("s90_lanes.test_agenda_wake",
                            "WakeTests.test_peer_due_on_return_is_sampled_before_expiry"),
            "agenda_wake_replay": ("scripts.test_replay_agenda_wake",
                                   "WakeReplayTests.test_no_duplicate_observation_or_fabricated_wait"),
        }
        for name, (target, witness) in cases.items():
            with self.subTest(group=name):
                self.assertIn(name, list(suite.PROBES))
                probe = suite.PROBES[name]
                self.assertEqual((probe.layer, probe.target, probe.witness), ("affected", target, witness))
                self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]), [target + "." + witness])

    def test_transition_requires_the_original_generation(self):
        name = "draft_transition"
        self.assertIn(name, list(suite.PROBES))
        probe = suite.PROBES[name]
        self.assertEqual((probe.layer, probe.target), ("affected", "s90_lanes.capability.test_draft_transition"))
        self.assertEqual(probe.witness, "TransitionTests.test_matching_target_in_another_generation_cannot_settle")
        self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]), [probe.target + "." + probe.witness])

    def test_cost_acceptance_requires_fresh_progress(self):
        name = "gateway_cost_acceptance"
        self.assertIn(name, suite.PROBES)
        probe = suite.PROBES[name]
        self.assertEqual(probe.layer, "affected")
        self.assertEqual(probe.witness, "AcceptanceTests.test_withdrawal_fences_pending_reply")
        self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]),
                         [probe.target + "." + probe.witness])

    def test_compact_comparison_and_cost_export_mutations(self):
        for name, witness in (
                ("reflection_index", "IndexTests.test_reissued_reading_never_fills_a_role"),
                ("gateway_cost_json", "CostExportTests.test_sum_of_two_safe_charges_stays_exact")):
            with self.subTest(name=name):
                self.assertIn(name, suite.PROBES)
                probe = suite.PROBES[name]
                self.assertEqual(probe.layer, "affected")
                self.assertEqual(probe.witness, witness)
                self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]),
                                 [probe.target + "." + witness])

    def test_reflection_cannot_treat_a_shared_root_as_independent_or_private(self):
        for name, witness in (
                ("reflection_stages", "StageTests.test_one_receipt_cannot_locate_any_stage"),
                ("reflection_journal", "JournalTests.test_retired_private_source_stays_reserved_across_audiences")):
            with self.subTest(name=name):
                self.assertTrue(name in suite.PROBES)
                probe = suite.PROBES[name]
                self.assertEqual(probe.layer, "affected")
                self.assertEqual(probe.witness, witness)
                self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]),
                                 [probe.target + "." + witness])

    def test_gateway_needs_bound_prices_and_persistent_withdrawals(self):
        for name, witness in (
                ("gateway_invoice", "PriceTests.test_only_exact_unpriced_attempt_can_receive_an_invoice"),
                ("gateway_billing", "JournalTests.test_missing_withdrawal_blocks_old_head_across_reopen")):
            with self.subTest(name=name):
                self.assertTrue(name in suite.PROBES)
                probe = suite.PROBES[name]
                self.assertEqual((probe.layer, probe.witness), ("affected", witness))
                self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]),
                                 [probe.target + "." + witness])

    def test_relay_operation_is_bound_even_at_the_same_ordinal(self):
        self.assertTrue("pinned_relay" in suite.PROBES)
        probe = suite.PROBES["pinned_relay"]
        self.assertEqual(probe.witness, "PinnedRelayTests.test_mutated_same_ordinal_must_fail")
        self.assertEqual(list(suite.run(["pinned_relay"], fault=True)["tests_ms"]),
                         [probe.target + "." + probe.witness])

    def test_early_stop_registration_is_exercised_during_restore(self):
        self.assertTrue("agenda_settlement" in suite.PROBES)
        probe = suite.PROBES["agenda_settlement"]
        self.assertEqual((probe.layer, probe.witness),
                         ("affected", "SettlementTests.test_revoke_during_gap_survives_queue_catchup"))
        self.assertEqual(list(suite.run(["agenda_settlement"], fault=True)["tests_ms"]),
                         [probe.target + "." + probe.witness])

    def test_interrupted_review_and_host_position_have_independent_faults(self):
        for name, witness in (
                ("indexed_review", "IndexedEvolutionTests.test_interrupted_approval_never_revives"),
                ("catalog_anchor", "AnchoredTests.test_already_approved_missed_revoke_then_pair_rollback")):
            with self.subTest(name=name):
                self.assertIn(name, suite.PROBES.keys())
                probe = suite.PROBES[name]
                self.assertEqual((probe.layer, probe.witness), ("affected", witness))
                self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]),
                                 [probe.target + "." + witness])

    def test_dense_evidence_and_host_confirmation_are_required(self):
        for name, witness in (
                ("dense_review", "BatchTests.test_many_claims_before_second_root_form_one_candidate"),
                ("host_reader", "PinnedReaderTests.test_preapproved_plan_cannot_outlive_three_file_restore")):
            with self.subTest(name=name):
                self.assertIn(name, suite.PROBES.keys())
                probe = suite.PROBES[name]
                self.assertEqual((probe.layer, probe.witness), ("affected", witness))
                self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]),
                                 [probe.target + "." + witness])

    def test_unconfirmed_catalog_write_must_retire_preexisting_approval(self):
        name = "host_writer"
        self.assertIn(name, suite.PROBES.keys())
        probe = suite.PROBES[name]
        self.assertEqual(probe.layer, "affected")
        self.assertEqual(probe.witness, "HostWriterTests.test_approval_after_interrupted_confirmation")
        self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]),
                         [probe.target + "." + probe.witness])

    def test_device_simulations_have_separate_witnesses(self):
        for name in ("sim_device", "sim_invariants", "sim_lifecycle", "sim_window", "sim_position"):
            with self.subTest(name=name):
                self.assertTrue(name in suite.PROBES)
                probe = suite.PROBES[name]
                self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]),
                                 [probe.target + "." + probe.witness])

    def test_simulated_settlement_probe_detects_lost_readback(self):
        name = "sim_receipt"
        self.assertIn(name, tuple(suite.PROBES))
        probe = suite.PROBES[name]
        self.assertEqual(probe.layer, "affected")
        self.assertEqual(probe.witness, "Recorded.test_settlement_must_read_back_actual_row")
        self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]),
                         [probe.target + "." + probe.witness])

    def test_independent_host_reservation_survives_local_rollback(self):
        name = "sim_host_reservation"
        self.assertIn(name, tuple(suite.PROBES))
        probe = suite.PROBES[name]
        self.assertEqual(probe.layer, "affected")
        self.assertEqual(probe.witness, "HostReservedTests.test_interrupt_and_restore_cannot_reissue")
        self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]),
                         [probe.target + "." + probe.witness])

    def test_stale_host_rebinding_is_caught_by_the_rejected_retry(self):
        name = "sim_host_rebinding"
        self.assertIn(name, tuple(suite.PROBES))
        probe = suite.PROBES[name]
        self.assertEqual(probe.layer, "affected")
        self.assertEqual(probe.witness, "OrderedTests.test_rejected_retry_must_not_repair_or_rebind_host")
        self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]),
                         [probe.target + "." + probe.witness])

    def test_empty_output_does_not_replace_prior(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "suite.txt"
            suite.publish(path, b"before")
            with self.assertRaises(ValueError):
                suite.publish(path, b"")
            self.assertEqual(path.read_bytes(), b"before")
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_publication_recovery_and_pas_mutations_reach_their_own_witness(self):
        for name in ("person_recovery", "pas", "life", "report_resume"):
            with self.subTest(name=name):
                self.assertIn(name, suite.PROBES)
                probe = suite.PROBES[name]
                self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]),
                                 [probe.target + "." + probe.witness])

    def test_behavior_and_draft_fences_have_distinct_witnesses(self):
        for name in ("behavior", "draft_behavior"):
            with self.subTest(name=name):
                self.assertTrue(name in suite.PROBES)
                probe = suite.PROBES[name]
                self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]),
                                 [probe.target + "." + probe.witness])

    def test_process_scope_lost_step_and_stale_response_have_separate_witnesses(self):
        observed = set()
        for name in ("process_scope", "replan", "receipts"):
            with self.subTest(name=name):
                self.assertIn(name, suite.PROBES.keys())
                probe = suite.PROBES[name]
                target = probe.target + "." + probe.witness
                self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]), [target])
                self.assertNotIn(target, observed)
                observed.add(target)

    def test_feedback_restore_and_late_evidence_have_distinct_witnesses(self):
        for name in ("feedback_restore", "feedback_receipts"):
            with self.subTest(name=name):
                self.assertTrue(name in suite.PROBES)
                probe = suite.PROBES[name]
                self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]),
                                 [probe.target + "." + probe.witness])

    def test_cross_audience_ownership_recovery_and_blind_panel_have_distinct_witnesses(self):
        seen = set()
        for name in ("group_owner", "group_restore", "custodian_panel"):
            with self.subTest(group=name):
                self.assertIn(name, suite.PROBES.keys())
                probe = suite.PROBES[name]
                target = probe.target + "." + probe.witness
                self.assertNotIn(target, seen)
                self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]), [target])
                seen.add(target)

    def test_reflection_restart_checks_the_history_not_just_position(self):
        name = "reflection_restart"
        self.assertTrue(name in suite.PROBES)
        self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]), [
            "s90_lanes.test_reflection_recovery.ReflectionRecovery."
            "test_same_length_withdrawal_rewrite_rejected_after_restart"])

    def test_shared_reflection_root_has_a_witness(self):
        name = "reflection_sources"
        self.assertTrue(name in suite.PROBES)
        probe = suite.PROBES[name]
        self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]),
                         [probe.target + "." + probe.witness])

    def test_condition_expiry_is_checked_at_admission(self):
        self.assertIn("condition_window", suite.PROBES.keys())
        self.assertEqual(list(suite.run(["condition_window"], fault=True)["tests_ms"]), [
            "s90_lanes.test_agenda_runner.AgendaRunnerTests.test_expired_sample_rechecked_before_commit"])

    def test_dream_support_and_review_successor_have_distinct_witnesses(self):
        for group in ("dream_support", "reconsider"):
            with self.subTest(group=group):
                self.assertIn(group, suite.PROBES)
                probe = suite.PROBES[group]
                self.assertEqual(list(suite.run([group], fault=True)["tests_ms"]),
                                 [probe.target + "." + probe.witness])

    def test_dream_worker_rejects_old_grants_and_tracks_person_changes(self):
        for group, witness in (
            ("dream_worker", "WorkerTests.test_invalid_read_clock_invalidates_its_revision"),
            ("dream_people", "PeopleTests.test_alternate_person_and_time_track_separate_supports"),
        ):
            with self.subTest(group=group):
                self.assertTrue(group in suite.PROBES)
                probe = suite.PROBES[group]
                self.assertEqual(probe.witness, witness)
                self.assertEqual(list(suite.run([group], fault=True)["tests_ms"]),
                                 [probe.target + "." + witness])

    def test_same_reply_tree_is_not_independent_evolution_history(self):
        name = "evolution_feedback"
        self.assertTrue(name in suite.PROBES)
        self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]), [
            "s90_lanes.test_evolution_feedback.EvolutionFeedbackTests.test_independent_originals_only"])

    def test_baselines_require_real_upstream_and_current_weight_bytes(self):
        for name in ("reviewed_baselines", "baseline_weights", "baseline_replay"):
            with self.subTest(name=name):
                self.assertIn(name, suite.PROBES.keys())
                probe = suite.PROBES[name]
                self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]),
                                 [probe.target + "." + probe.witness])

    def test_baseline_dependencies_are_pinned_individually(self):
        paths = {"artifacts/baselines_s90/pred89/model.json", "artifacts/baselines_s90/link87.json",
                 "artifacts/baselines_s90/fit88.json", "joint89/run.py", "joint88/run.py",
                 "link87/core.py", "mention88/mentions.py", "attribution87/annotate.py",
                 "pred89/features.py", "pred89/propose.py", "s90_lanes/eval/data/train/rows.jsonl"}
        self.assertEqual(set(suite.file_hashes(paths)), paths)
        with self.assertRaisesRegex(ValueError, "unexpected input"):
            suite.file_hashes({"artifacts/baselines_s90/unreviewed.json"})
        observed = suite.run(["reviewed_baselines", "baseline_weights", "baseline_replay"])
        self.assertTrue(paths.issubset(observed["read_paths"]))

    def test_worker_observes_helper_source_and_decoder_data(self):
        run = suite.run(["dreaming", "decode"])
        paths = run["read_paths"]
        self.assertIn("s90_lanes/affect/api.py", paths)
        self.assertIn("s90_lanes/integration/views.py", paths)
        self.assertIn("s90_lanes/argument/weights.json", paths)
        self.assertIn("baselines/s89_b/lexicon.txt", paths)
        self.assertFalse(any("__pycache__" in path for path in paths))
        self.assertEqual(paths, sorted(set(paths)))
        before = suite.inputs(paths)
        read = Path.read_bytes
        for helper in ("s90_lanes/integration/views.py", "s90_lanes/argument/weights.json"):
            def edited(path):
                return read(path) + (b" " if path == suite.ROOT / helper else b"")
            with patch.object(Path, "read_bytes", edited):
                after = suite.inputs(paths)
            self.assertEqual([p for p in before if before[p] != after[p]], [helper])

    def test_changed_digest_missing_path_or_forged_observation_cannot_pass(self):
        group = suite.exercise("dreaming")
        observed = suite.recorded_inputs({"dreaming": group})
        self.assertIn("s90_lanes/integration/views.py", observed)
        with patch.dict(group["runs"][1], read_sha256="0"*64), self.assertRaises(ValueError):
            suite.recorded_inputs({"dreaming": group})
        missing = [path for path in group["read_paths"] if path != "s90_lanes/integration/views.py"]
        for paths in (missing, missing*2, ["../unrelated.py"], ["checks/absent.py"]):
            with self.subTest(count=len(paths)), patch.dict(group, read_paths=paths), self.assertRaises(ValueError):
                suite.recorded_inputs({"dreaming": group})

    def test_window_rollback_and_both_gateway_fences_have_distinct_witnesses(self):
        witnesses = set()
        for name in ("snapshot_window", "gateway", "gateway_stop"):
            with self.subTest(name=name):
                self.assertIn(name, suite.PROBES.keys(), msg=name)
                probe = suite.PROBES[name]
                expected = probe.target + "." + probe.witness
                self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]), [expected])
                self.assertNotIn(expected, witnesses)
                witnesses.add(expected)

    def test_gateway_restart_charges_observed_overrun_above_original_reservation(self):
        name = "gateway_recovery"
        self.assertTrue(name in suite.PROBES)
        self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]), [
            "s90_lanes.test_gateway_recovery.RecoveryTests."
            "test_overrun_survives_reopen_and_exhausts_the_budget"])

    def test_draft_watermark_catches_same_version_cancellation_loss(self):
        name = "draft_watermark"
        self.assertTrue(name in suite.PROBES)
        self.assertEqual(list(suite.run([name], fault=True)["tests_ms"]), [
            "s90_lanes.capability.test_pinned_draft.PinnedDraftTests."
            "test_same_version_cancellation_cannot_be_erased"])


class InputGuardTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.scratch = self.root / "scratch"
        self.scratch.mkdir()
        self.folder = self.root / "data"
        self.folder.mkdir()
        self.target = self.folder / "weights.json"
        self.target.write_bytes(b"one")
        self.start_patch(patch.object(suite, "ROOT", self.root))
        self.start_patch(patch.object(suite, "EXCLUDED", re.compile(r"/excluded/")))
        with patch.object(sys, "addaudithook") as register:
            self.reads = suite.guard(self.scratch)
            self.audit = register.call_args.args[0]

    def start_patch(self, replace):
        replace.start()
        self.addCleanup(replace.stop)

    def observe(self, flags=os.O_RDONLY):
        self.audit("open", (str(self.target), None, flags))

    @skipUnless(hasattr(os, "O_PATH") and Path("/proc/self/fd").is_dir(), "Linux descriptor probe")
    def test_repeated_read_uses_fresh_path_metadata_without_a_second_full_traversal(self):
        self.observe()
        with patch.object(Path, "resolve", side_effect=AssertionError("second full traversal")):
            self.observe()
            self.target.write_bytes(b"two")
            self.observe()
        self.assertEqual(self.target.read_bytes(), b"two")
        self.assertEqual(self.reads, {"data/weights.json"})

    def test_redirected_parent_is_checked_on_the_next_read(self):
        self.observe()
        moved = self.root / "excluded"
        self.folder.rename(moved)
        self.folder.symlink_to(moved, target_is_directory=True)
        with self.assertRaisesRegex(RuntimeError, "excluded input"):
            self.observe()

    def test_repeated_name_cannot_hide_a_new_input_or_a_write(self):
        self.observe()
        for flag in (os.O_RDWR, os.O_WRONLY, os.O_TRUNC, os.O_CREAT):
            with self.subTest(flag=flag), self.assertRaisesRegex(RuntimeError, "unexpected file write"):
                self.observe(flag)
        other = self.root / "replacement.json"
        other.write_bytes(b"other")
        self.target.unlink()
        self.target.symlink_to(other)
        self.observe()
        self.assertEqual(self.reads, {"data/weights.json", "replacement.json"})

    def test_missing_descriptor_support_still_checks_redirection(self):
        self.observe()
        self.target.unlink()
        excluded = self.root / "excluded"
        excluded.mkdir()
        blocked = excluded / "data.json"
        blocked.touch()
        self.target.symlink_to(blocked)
        with patch.object(os, "open", side_effect=OSError("unsupported")):
            with self.assertRaisesRegex(RuntimeError, "excluded input"):
                self.observe()

    @skipUnless(hasattr(os, "O_PATH") and Path("/proc/self/fd").is_dir(), "Linux descriptor probe")
    def test_descriptor_is_closed_even_if_proc_cannot_resolve_it(self):
        self.observe()
        original = os.readlink
        descriptors = []

        def redirect(path, *args, **kwargs):
            if str(path).startswith("/proc/self/fd/"):
                descriptors.append(int(str(path).split("/")[-1]))
                raise OSError("metadata unavailable")
            return original(path, *args, **kwargs)

        with patch.object(os, "readlink", redirect):
            self.observe()
        self.assertEqual(len(descriptors), 1)
        with self.assertRaises(OSError):
            os.fstat(descriptors[0])
        self.assertEqual(self.reads, {"data/weights.json"})
