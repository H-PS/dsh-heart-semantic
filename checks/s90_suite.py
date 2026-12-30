"""Offline S-08 regression selection. Run with python -B -m checks.s90_suite."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import importlib
import inspect
import json
from math import isfinite
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import textwrap
from threading import local
from time import perf_counter
import unittest

ROOT = Path(__file__).resolve().parents[1]
STEM = ROOT / "checks/s90_active_suite"
ROOTS = ("s90_integrated", "s90_lanes", "scripts", "ui", "checks")
SEEDS = (11, 23, 47)
FROZEN = "s90_lanes.eval.test_eval.DatasetTests.test_frozen_"
BLOCKED = ("scripts.test_blind55", "scripts.test_audit_origin56", "scripts.test_blind57",
           "scripts.test_research_slots16")
FIXED = {"baselines/s89_b/models/B.json", "s90_lanes/eval/data/dev/rows.jsonl",
         "reports/s90-final/MATRIX-36.md", "reports/s90-final/matrix-36.json", "checks/s90_suite.py"}
# Only the evaluated S06 files outside the normal suite roots.
FIXED.update({
    "artifacts/baselines_s90/pred89/model.json", "artifacts/baselines_s90/fit88.json",
    "artifacts/baselines_s90/training.json",
    "artifacts/baselines_s90/link87.json", "s90_lanes/eval/data/train/rows.jsonl",
    "pred89/__init__.py", "pred89/features.py", "pred89/propose.py", "mention88/mentions.py",
    "joint88/__init__.py", "joint88/run.py", "joint89/__init__.py", "joint89/run.py",
    "link87/core.py", "attribution87/__init__.py", "attribution87/annotate.py",
})
EXCLUDED = re.compile(r"(?i)(/holdout|/cal/|/source/|/(license|copying|notice)|/config\.toml$)")


@dataclass(frozen=True)
class Probe:
    layer: str
    sections: str
    target: str
    entry: str
    invariant: str
    witness: str
    function: str
    before: str
    after: str
    failure: str


PREFIX = "s90_lanes.attested_prefix:AttestedPrefix.read"
PROBES = {
    "decode": Probe("core", "0A.1/03/04", "s90_integrated.test_contract",
        "decode_dialogue / validate_span", "primary preserved, visible fallback, exact UTF-16 boundaries",
        "S90ContractTests.test_utf16_span_contract", "s90_integrated.schema:validate_span",
        "start not in valid_offsets or end not in valid_offsets", "end not in valid_offsets",
        "ContractError not raised"),
    "scorer": Probe("core", "3.2/3.3", "s90_lanes.eval.test_eval.ScorerTests",
        "score_all", "one-to-one matching, extra roles invalidate strict completion",
        "test_extra_and_missing_roles", "s90_lanes.eval.api:_score_one",
        "- incomplete - wrong", "- incomplete", "!= 0.666667"),
    "anchor": Probe("core", "3.1/03", "s90_lanes.eval.test_eval.DatasetTests.test_utf16_disambiguation",
        "compile_row / check_row", "duplicate anchors need explicit occurrence", "",
        "s90_lanes.eval.author:locate", "len(matches) != 1", "not matches", "ValueError not raised"),
    "focus": Probe("core", "01/05/06/07/10/17", "s90_lanes.integration.tests.test_shadow22",
        "FocusSession / build_shadow", "superseded root cannot publish or fork",
        "PublicationTests.test_append_during_build_supersedes_root_and_cannot_be_forked",
        "s90_lanes.integration.focus:FocusSession._finish_build",
        "self._reserve(rows, history, now)", "pass", "is not None"),
    "relationship": Probe("core", "13/17/24", "s90_lanes.test_relationship",
        "RelationshipBook / PasSession", "same episode cannot vote twice",
        "TestRelationship.test_same_episode_cannot_vote_twice_or_restore_via_alias",
        "s90_lanes.relationship:RelationshipBook._confirm",
        "len(episodes) != len(sources)", "False", "ContractError not raised"),
    "matrix": Probe("core", "4/8", "scripts.test_export_s90_matrix", "export / render / main",
        "exactly 36 ordered unique rows and byte-identical derived JSON",
        "Matrix.test_missing_reordered_duplicate_and_unverified", "scripts.export_s90_matrix:export",
        "len(modules) != 36", "False", "ValueError not raised"),
    "snapshot_window": Probe("affected", "stage 5/8", "ui.test_ui.SnapshotWindowTests",
        "Workspace.read / query", "a rewound clock must not revive an expired snapshot",
        "test_rewound_clock_does_not_reopen_expired_window", "ui.state:Workspace._observe_clock",
        "now < self._observed_utc", "False", "'snapshot' != 'unavailable'"),
    "slots": Probe("affected", "3.1/3.2/04", "checks.test_s90_slots",
        "analyze_dialogue / research_support16.inspect", "miss buckets match live reruns, bad pools rejected",
        "CurrentSlots.test_version_and_nonempty_miss_accounting", "scripts.research_support16:inspect",
        "total.update(detail)", "pass", "(122, 0) != (122, 91)"),
    "reviewed_baselines": Probe("affected", "0A.1/04", "s90_integrated.test_baselines.PinnedBaseline",
        "s88_original / local_s89_fit88 / local_s89_link87", "preserve raw A upstream and private link traces",
        "test_real_upstream_and_full_candidate_pools", "s90_integrated.baselines:_decode",
        'Engine(raw=True).run(turns)[0]["triples"]', "[]", "0 != 3"),
    "baseline_weights": Probe("affected", "0A.1/04", "s90_integrated.test_baselines.PackageInputs",
        "s90_integrated.baselines._read", "changed weight bytes cannot reuse cached parameters",
        "test_changed_head_after_success_never_falls_back", "s90_integrated.baselines:_read",
        "sha256(data).hexdigest() != WEIGHTS[name]", "False", "RouteUnavailable not raised"),
    "baseline_replay": Probe("affected", "0A.1/3.1/04", "scripts.test_audit_s06_controls.ControlProof",
        "audit_s06_controls.prefix_check", "future turns cannot edit earlier losing candidates",
        "test_prefix_compares_losing_candidates_as_well_as_events", "scripts.audit_s06_controls:prefix_check",
        "canonical(truncate(full, length)) == canonical(actual)", "True", "ValueError not raised"),
    "custodian_panel": Probe("affected", "0A.1/3.3/04", "s90_lanes.eval.test_custodian_panel",
        "custodian.load_panel", "only speaker and text can enter predictor turns",
        "PanelTests.test_no_labels_or_metadata_inside_worker_turns",
        "s90_lanes.eval.custodian:_separation",
        'set(t) == {"speaker", "text"}', "True", "ValueError not raised"),
    "group_owner": Probe("affected", "22/23/24", "s90_lanes.test_feedback_group",
        "FeedbackGroup.project", "retired display evidence keeps its original owner",
        "FeedbackGroupTests.test_single_stream_accepts_a_reused_display_even_after_peer_undo",
        "s90_lanes.feedback_group:_reserve",
        "owners.setdefault(key, name) == name", "True", "ContractError not raised"),
    "group_restore": Probe("affected", "22/23/24", "s90_lanes.test_feedback_group_restore",
        "FeedbackGroup.restore_and_project", "a peer undo cannot be replaced during group recovery",
        "GroupRestoreTests.test_unchosen_peer_undo_cannot_be_replaced_on_restart",
        "s90_lanes.feedback_group:FeedbackGroup._checkpoint",
        "session._checkpoint(rows[:n], cutoff)", "session._checkpoint([], cutoff)", "ContractError not raised"),
    "feedback": Probe("affected", "22/23/24", "s90_lanes.test_feedback",
        "FeedbackSession.project", "invalidated display or undone claim cannot reappear",
        "FeedbackTests.test_withdrawn_display_and_undo_never_reappear", "s90_lanes.feedback:_Replay.view",
        "seq in self.undone or now", "now", "!= []"),
    "feedback_restore": Probe("affected", "22/23", "s90_lanes.test_feedback_recovery",
        "FeedbackSession.restore_and_project", "do not replace an undo with a same-length history",
        "FeedbackRecovery.test_same_length_undo_substitution_rejected_on_restart",
        "s90_lanes.feedback:FeedbackSession._checkpoint",
        "records=rows", "records=[]", "ContractError not raised"),
    "feedback_receipts": Probe("affected", "22/23", "s90_lanes.test_feedback_receipts",
        "FeedbackSession.project", "a late observation must identify the exact unknown receipt",
        "FeedbackReceipts.test_wrong_unknown_evidence_cannot_settle_display", "s90_lanes.feedback:_Replay._receipt",
        'row["unknown_evidence"] == self.receipts[chain[-1]]["evidence"]', "True", "ContractError not raised"),
    "self": Probe("affected", "16/24/29", "s90_lanes.test_self_model", "SelfModel.project",
        "cannot rewrite withdrawal after incomplete delivery",
        "SelfTest.test_rejected_batch_cannot_replace_an_observed_withdrawal",
        PREFIX, "if len(rows) > len(self._rows):", "if len(rows) == through:", "ContractError not raised"),
    "personality": Probe("affected", "14/17/29", "s90_lanes.test_personality", "PersonalitySession.begin",
        "cannot replace a retirement with review and turn",
        "PersonalityTest.test_retirement_precedes_bad_or_missing_tail",
        PREFIX, "if len(rows) > len(self._rows):", "if len(rows) == through:", "ContractError not raised"),
    "person_recovery": Probe("affected", "14/15/17/29", "s90_lanes.test_personality_checkpoint",
        "PersonalitySession.checkpoint / restore", "a review must retain concurrent Life withdrawals",
        "PersonalityRecovery.test_review_tail_still_pins_life_withdrawal",
        "s90_lanes.personality:PersonalitySession.begin",
        "self._session._observe_control(messages, activities, now_utc)", "pass", "ContractError not raised"),
    "pas": Probe("affected", "13/14/17", "s90_lanes.affect.test_pas", "PasSession.begin",
        "a later review retires older evidence across every profile slot",
        "PasAssembly.test_evidence_revision_retires_old_use_across_profile_slots",
        "s90_lanes.affect.pas:_Packer.observe",
        'and evidence[row["evidence_id"]] == row["evidence_version"]', "and True", " != "),
    "life": Probe("affected", "12/15/17", "s90_lanes.affect.test_session", "LivingSession.begin",
        "a conversation error cannot undo a Life withdrawal",
        "LiveCases.test_valid_life_revocation_survives_invalid_message",
        "s90_lanes.affect.session:LivingSession._observe_life",
        "if len(accepted) < len(self._activities):", "if False:", "ContractError not raised"),
    "report_resume": Probe("affected", "04/14/17/29", "s90_lanes.integration.tests.test_report_checkpoint",
        "ReportSession.restore", "earlier host pin cannot restore another report",
        "ReportRecovery.test_policy_owner_clock_and_invisible_prefix_are_bound",
        "s90_lanes.integration.report_checkpoint:load",
        "sha256(payload).hexdigest() == expected", "True", "ContractError not raised"),
    "gateway": Probe("affected", "18", "s90_lanes.test_gateway", "Gateway.submit",
        "failure with unknown cost must stop fallback",
        "GatewayTests.test_failed_attempt_with_unknown_cost_cannot_fall_back",
        "s90_lanes.gateway:Gateway._dispatch", "or not result.cost_known:", ":", "'degraded' != 'failed'"),
    "gateway_stop": Probe("affected", "18", "s90_lanes.test_gateway_stop",
        "Gateway.submit / stop_remaining", "stopping a live operation fences every unreserved fallback",
        "GatewayStopTests.test_stop_after_reservation_blocks_only_the_remaining_route",
        "s90_lanes.gateway:Gateway._dispatch", "if self._receipts[operation].blocked_fallbacks:",
        "if False:", "'last'"),
    "gateway_recovery": Probe("affected", "18", "s90_lanes.test_gateway_recovery",
        "DurableGateway._restore", "a reopened provider must still pay for an observed unit overrun",
        "RecoveryTests.test_overrun_survives_reopen_and_exhausts_the_budget",
        "s90_lanes.gateway_recovery:DurableGateway._restore",
        'max(receipt.requested_units, attempt["used_units"] or 0)', "receipt.requested_units", "'units': 5"),
    "behavior": Probe("affected", "04/17/19", "s90_lanes.test_behavior",
        "BehaviorSession.begin", "the next quoted example cannot request a tool observation",
        "BehaviorTest.test_text_only_scope_also_blocks_the_simulator",
        "s90_lanes.behavior:BehaviorSession.begin",
        "if restriction:", "if False:", "['tool_request'] != ['clarify']"),
    "draft_behavior": Probe("affected", "17/19/20", "s90_lanes.test_draft_behavior",
        "DraftBehaviorSession.begin / execute", "a pause retires the current local confirmation",
        "DraftBehaviorTests.test_pause_closes_confirmed_operation_before_delivery",
        "s90_lanes.draft_behavior:DraftBehaviorSession._retire",
        "self._drafts.cancel(self._owner, self._preview.operation)", "None", "'confirmed' != 'cancelled'"),
    "draft": Probe("affected", "20/29", "s90_lanes.capability.test_local_draft",
        "LocalDraftRuntime.execute / reconcile", "prove that the revision belongs to the original operation",
        "LocalDraftTests.test_version_alone_and_matching_text_are_not_proof",
        "s90_lanes.capability.local_draft:LocalDraftRuntime._matches",
        'revision["operation"] == row["operation"]', "True", "'verified_local' != 'unknown'"),
    "draft_watermark": Probe("affected", "20", "s90_lanes.capability.test_pinned_draft",
        "PinnedDraftRuntime._transaction", "a restored confirmation cannot erase peer cancellation",
        "PinnedDraftTests.test_same_version_cancellation_cannot_be_erased",
        "s90_lanes.capability.pinned_draft:_state",
        'db.execute("SELECT * FROM main.calls ORDER BY operation")', "()", "RecoveryError not raised"),
    "process_scope": Probe("affected", "20/31", "s90_lanes.capability.test_runtime",
        "CapabilityManager.discover / ToolRuntime.simulate", "forked managers cannot use parent confirmations",
        "Runtime.test_copied_manager_and_simulation_cannot_run_in_a_child",
        "s90_lanes.capability.api:_ProcessLock.__enter__", "os.getpid() != self._pid", "False",
        "ValueError not raised"),
    "replan": Probe("affected", "20/31", "s90_lanes.capability.test_replan",
        "ToolRuntime.simulate", "a lost step depends on the exact upstream inputs of that step",
        "Replans.test_isolated_plan_pairs", "s90_lanes.capability.runtime:_step_digests",
        "fields[item], sources", "fields[item], {}", "True != False"),
    "receipts": Probe("affected", "20/31", "s90_lanes.capability.test_receipts",
        "CapabilityManager._steps", "a response from a different invocation cannot complete this step",
        "ReceiptPairs.test_stale_responses_stop_the_graph_and_isolate_the_unresolved_step",
        "s90_lanes.capability.api:CapabilityManager._steps", "reply.attempt is not attempt", "False",
        "'simulated_only' != 'unknown'"),
    "reflection": Probe("affected", "24/25", "s90_lanes.test_reflection", "ReflectionSession.project",
        "withdrawal must reach derived evidence", "ReflectionTests.test_parent_evidence_is_transitive",
        "s90_lanes.reflection:_Replay._retire", "pending.extend(self.children.get(current, ()))",
        "pass", "is not false"),
    "reflection_restart": Probe("affected", "24/25", "s90_lanes.test_reflection_recovery",
        "reflection_recovery.advance", "a replacement must not erase a saved root withdrawal",
        "ReflectionRecovery.test_same_length_withdrawal_rewrite_rejected_after_restart",
        "s90_lanes.reflection_recovery:advance",
        "_checkpoint(prefix, count, cutoff) == raw", "True", "ContractError not raised"),
    "reflection_sources": Probe("affected", "23/24/25", "s90_lanes.test_reflection_sources",
        "ReflectionSession.project", "two derivations of one receipt cannot resolve competing causes",
        "ReflectionSources.test_shared_receipt_cannot_locate_two_different_errors",
        "s90_lanes.reflection:_Replay._observe_support",
        "self.ambiguous_roots.add(key)", "pass", "'supported'"),
    "m3_source": Probe("affected", "3.1/04", "scripts.test_m3_graph", "replay / refusal",
        "revoked roots cannot enter the history denominator",
        "GraphTests.test_source_flags_checked_before_competition", "scripts.m3_graph:refusal",
        "start in revoked or end in revoked", "end in revoked", "None != 'revision'"),
    "m3_null": Probe("affected", "3.1/3.2/04", "scripts.test_m3_rank", "choices / project",
        "null and real links compete in the same shared subject slot",
        "RankTests.test_joint_competition_shares_actor_and_experiencer", "scripts.m3_rank:choices",
        "groups[edge.slot]", "groups[edge.key]", "0 != 1"),
    "proactive": Probe("affected", "21/29", "s90_lanes.test_proactive", "LocalAgenda.tick / inspect",
        "a receipt requires the approved body in the local inbox",
        "AgendaTests.test_mismatched_inbox_is_not_success", "s90_lanes.proactive:LocalAgenda._receipt",
        'row["body"] == row["copy"]', "True", "ValueError not raised"),
    "condition_window": Probe("affected", "21", "s90_lanes.test_agenda_runner",
        "LocalAgenda.run_pending", "a sample arriving at its deadline must leave its task undelivered",
        "AgendaRunnerTests.test_expired_sample_rechecked_before_commit",
        "s90_lanes.proactive:ConditionResult.eligible", "now >= self.expires_utc", "now > self.expires_utc",
        "0 != 4"),
    "dreaming": Probe("affected", "26", "s90_lanes.test_dreaming.DreamingTests", "DreamSession.project",
        "hypothetical branches never assert a reality write",
        "test_candidates_are_hypothetical_and_reality_is_not_written",
        "s90_lanes.dreaming:_candidate", "reality_write=False", "reality_write=True", "is not true"),
    "dream_support": Probe("affected", "26", "s90_lanes.test_dreaming.DreamLineageTests",
        "DreamSession.project", "only dependent IDs change on support revision",
        "test_support_revision_changes_only_dependent_identities", "s90_lanes.dreaming:_candidate",
        "supports=supports", "supports=()", "[False, False, False]"),
    "evolution": Probe("affected", "27/29", "s90_lanes.test_personality_evolution",
        "PersonalityEvolution.withdraw / restore", "an invalid parent invalidates every dependent edition",
        "PersonalityEvolutionTests.test_withdraw_parent_retires_descendant_and_never_resurrects",
        "s90_lanes.personality_evolution:PersonalityEvolution._advance",
        'edition["parent"] in self._invalid', "False", "'warm'"),
    "reconsider": Probe("affected", "27/29", "s90_lanes.test_evolution_reconsider",
        "PersonalityEvolution.reconsider", "a superseded review has at most one successor",
        "ReconsiderTests.test_old_approval_cannot_publish_or_reopen_without_a_fresh_review",
        "s90_lanes.personality_evolution:PersonalityEvolution.reconsider",
        "self._latest_review.get(original, original) == proposal_id", "True", "ContractError not raised"),
    "catalog": Probe("affected", "31/29", "s90_lanes.capability.test_local_catalog",
        "LocalCatalog._open / restore / execute", "a writer rejects a pre-commit directory snapshot",
        "CatalogTests.test_writer_rejects_previous_snapshot_immediately_after_commit",
        "s90_lanes.capability.local_catalog:LocalCatalog._snapshot",
        "rev >= max(0, self._revision)", "rev >= 0", "ValueError not raised"),
    "catalog_fields": Probe("affected", "31", "scripts.test_replay_capability31.CapabilityReplayTests",
        "panel / lifecycle / check_arguments", "each provider receives exactly its own fields and dependencies",
        "test_extra_argument_and_wrong_result_are_detected", "scripts.replay_capability31:check_arguments",
        "args == expected[provider]", "True", "ValueError not raised"),
    "catalog_watermark": Probe("affected", "31", "s90_lanes.capability.test_catalog_watermark.WatermarkTests",
        "LocalCatalog._open / _check_watermark", "a reader checks the host watermark even after restore",
        "test_missed_peer_change_cannot_be_hidden_by_restoring_the_directory",
        "s90_lanes.capability.local_catalog:_check_watermark",
        "pinned == current", "True", "ValueError not raised"),
    "catalog_approval": Probe("affected", "31", "s90_lanes.capability.test_catalog_watermark.ApprovalTests",
        "LocalCatalog.approve / execute", "a provider installation does not approve a request",
        "test_installation_alone_cannot_authorize_a_preview",
        "s90_lanes.capability.local_catalog:LocalCatalog.execute",
        "not self._guarded or approval is not None", "True", "ValueError not raised"),
    "sim_device": Probe("affected", "32/33/34/35/36", "s90_lanes.device.test_device",
        "Simulator.forget / confirm", "forgetting a template retires its outstanding steps",
        "Skills.test_forget_after_progress_preserves_receipt_and_stops_suffix",
        "s90_lanes.device.api:Simulator.forget", "if not self._from_skill:", "if True:", "'preview'"),
    "sim_invariants": Probe("affected", "33/35", "s90_lanes.device.test_invariants",
        "Simulator.verify", "a later clean frame cannot erase a missing invariant",
        "Invariants.test_explicit_gap_is_unknown_even_if_restored",
        "s90_lanes.device.api:Simulator.verify", "for key, issue in self._issues.items()",
        "for key, issue in ()", "'progress'"),
    "sim_lifecycle": Probe("affected", "32/34/36", "s90_lanes.device.test_lifecycle",
        "Simulator.reuse", "the grant and the original window must both match",
        "Lifecycle.test_successful_reuse_keeps_original_window_and_requires_another_grant",
        "s90_lanes.device.api:Simulator.reuse", "lease.window == binding.window", "True",
        "ValueError not raised"),
    "sim_window": Probe("affected", "32/33/34/36", "s90_lanes.device.test_panel_identity.WindowContinuity",
        "Simulator.reuse", "a recycled window number cannot identify the learned object",
        "test_rebuilt_window_cannot_inherit_preview_with_recycled_numbers",
        "s90_lanes.device.api:Simulator.reuse", "self._panel._instance is binding.instance", "True",
        "ValueError not raised"),
    "sim_position": Probe("affected", "33/36", "s90_lanes.device.test_panel_identity.TargetPosition",
        "Simulator.reuse", "swapping two targets invalidates the original template",
        "test_switching_two_target_boxes_invalidates_the_template",
        "s90_lanes.device.api:Simulator.reuse", "tuple(boxes[k] for k in keys) == binding.boxes", "True",
        "ValueError not raised"),
    "deadline": Probe("affected", "21", "s90_lanes.test_deadline_agenda",
        "DeadlineAgenda._select", "an older job cannot use up the only slot for a closing window",
        "DeadlineTests.test_older_long_window_cannot_consume_only_short_slot",
        "s90_lanes.deadline_agenda:DeadlineAgenda._select",
        'sorted(ready, key=lambda row: row["expires"])', "ready", "1 != 2"),
    "reviewed_voice": Probe("affected", "14/17/27", "s90_lanes.test_reviewed_voice",
        "ReviewedVoice.begin", "withdrawal during token counting prevents a shadow reply",
        "ReviewedVoiceTests.test_counting_race_blocks_delivery_and_old_pins_cannot_reopen",
        "s90_lanes.reviewed_voice:ReviewedVoice.begin",
        "finally:\n            self._check()", "finally:\n            pass", "ContractError not raised"),
    "catalog_immediate": Probe("affected", "31", "s90_lanes.capability.test_catalog_immediate",
        "LocalCatalog.approve_and_execute", "an outstanding approval cannot be spent by a second caller",
        "ImmediateApprovalTests.test_separate_approval_cannot_be_spent_by_immediate_path",
        "s90_lanes.capability.local_catalog:LocalCatalog._review_locked",
        "item.approval is None and ", "", "ValueError not raised"),
    "self_history": Probe("affected", "16/24/29", "s90_lanes.test_self_history",
        "SelfHistory.project", "the independent digest must still be current when a view is released",
        "SelfHistoryTests.test_pin_changes_while_reading",
        "s90_lanes.self_history:SelfHistory.project",
        "_authenticate(checkpoint, latest())\n    return view", "return view", "ContractError not raised"),
    "person_epoch": Probe("affected", "14/15/17/29", "s90_lanes.test_personality_epoch",
        "personality_epoch.restore", "a new clock domain cannot inherit even a hidden message deadline",
        "EpochRecovery.test_higher_clock_never_imports_a_finite_grant_even_outside_the_window",
        "s90_lanes.personality_epoch:_migrate",
        '"expires_at" not in m', "True", "ContractError not raised"),
    "draft_relay": Probe("affected", "19/20/29", "s90_lanes.test_draft_relay",
        "DraftRelay.advance / LocalDraftRuntime._apply", "receiver exit after reservation vetoes a late edit",
        "DraftRelayTests.test_drain_interruption_after_claim_does_not_leave_a_writable_reservation",
        "s90_lanes.capability.local_draft:LocalDraftRuntime._apply",
        "if current:", "if True:", "'verified_local' != 'unknown'"),
    "feedback_watermark": Probe("affected", "23/29", "s90_lanes.test_feedback_watermark",
        "PinnedFeedbackGroup.project", "newer observed undo prevents delivery of a stale view",
        "WatermarkTests.test_replay_in_flight_loses_to_later_undo",
        "s90_lanes.feedback_watermark:PinnedFeedbackGroup.project",
        "(current, latest) == (when, marks)", "True", "ContractError not raised"),
    "reflection_stages": Probe("affected", "24/25", "s90_lanes.test_reflection_stages",
        "StageReflection.project", "a single root cannot supply independent stage measurements",
        "StageTests.test_one_receipt_cannot_locate_any_stage",
        "s90_lanes.reflection_stages:_compare",
        'row["root"] not in shared', "True", "'mismatch' != 'ambiguous'"),
    "reflection_journal": Probe("affected", "24/25/29", "s90_lanes.test_reflection_journal",
        "StageJournal.project", "retired roots stay reserved for their original private audience",
        "JournalTests.test_retired_private_source_stays_reserved_across_audiences",
        "s90_lanes.reflection_journal:_project_group",
        'owners.setdefault(row["root"], user) == user', "True", "ContractError not raised"),
    "gateway_invoice": Probe("affected", "18", "s90_lanes.test_gateway_invoice",
        "InvoiceJournal.project", "an invoice issued against another call ledger cannot price this attempt",
        "PriceTests.test_only_exact_unpriced_attempt_can_receive_an_invoice",
        "s90_lanes.gateway_invoice:_epochs",
        'row["ledger"] == ledger and', 'True and', "ContractError not raised"),
    "gateway_billing": Probe("affected", "18/29", "s90_lanes.test_gateway_invoice_journal",
        "InvoiceJournal.project", "after a missing withdrawal the previous paid view must stay inaccessible",
        "JournalTests.test_missing_withdrawal_blocks_old_head_across_reopen",
        "s90_lanes.gateway_invoice:InvoiceJournal._advance",
        "_observe(old, pins)", '_observe(b"", pins)', "ContractError not raised"),
    "pinned_relay": Probe("affected", "19/20/29", "s90_lanes.test_pinned_relay",
        "PinnedRelay.advance", "same-ordinal substitution cannot erase an outstanding cancellation",
        "PinnedRelayTests.test_mutated_same_ordinal_must_fail",
        "s90_lanes.pinned_relay:_digest",
        "tuple(row)", "tuple(row[:6])", "RecoveryError not raised"),
    "agenda_settlement": Probe("affected", "21/29", "s90_lanes.test_settled_agenda",
        "SettledAgenda.stop", "a stop received while the queue is incomplete precedes resumed delivery",
        "SettlementTests.test_revoke_during_gap_survives_queue_catchup",
        "s90_lanes.settled_agenda:SettledAgenda.stop",
        "WHERE NOT EXISTS", "WHERE EXISTS", "['first', 'plain'] != ['plain']"),
    "dream_worker": Probe("affected", "26", "s90_lanes.test_dream_worker",
        "DreamWorker.take", "a failed clock read cannot preserve an older grant",
        "WorkerTests.test_invalid_read_clock_invalidates_its_revision",
        "s90_lanes.dream_worker:DreamWorker.take",
        "if revision == self._revision:", "if False:", "ContractError not raised"),
    "dream_people": Probe("affected", "26", "s90_lanes.test_dream_people",
        "propose", "recombination takes the second person's identity without changing the anchor time",
        "PeopleTests.test_alternate_person_and_time_track_separate_supports",
        "s90_lanes.dream_worker:propose",
        'subject=right["subject"]', 'subject=left["subject"]', "Tuples differ"),
    "evolution_feedback": Probe("affected", "23/27", "s90_lanes.test_evolution_feedback",
        "FeedbackEvolution.project", "different occasions on one reply tree cannot make history independent",
        "EvolutionFeedbackTests.test_independent_originals_only",
        "s90_lanes.evolution_feedback:_independent",
        "first != second and", "True and", "1 != 0 : thread"),
    "indexed_review": Probe("affected", "23/27", "s90_lanes.test_indexed_evolution",
        "IndexedFeedbackEvolution.project", "a later undo cannot revive an interrupted approval",
        "IndexedEvolutionTests.test_interrupted_approval_never_revives",
        "s90_lanes.indexed_evolution:_observations",
        "span[0] < bounds[1] and bounds[0] < span[1]", "False", "ContractError not raised"),
    "catalog_anchor": Probe("affected", "31", "s90_lanes.capability.test_anchored_catalog",
        "AnchoredCatalog.execute", "the host position prevents dispatch after both catalog files roll back",
        "AnchoredTests.test_already_approved_missed_revoke_then_pair_rollback",
        "s90_lanes.capability.anchored_catalog:_verified_position",
        "observed == [position] and", "True and", "ValueError not raised"),
    "dense_review": Probe("affected", "23/27", "s90_lanes.test_evolution_batches",
        "BatchedFeedbackEvolution.project", "a late second root retains support from every earlier chunk",
        "BatchTests.test_many_claims_before_second_root_form_one_candidate",
        "s90_lanes.evolution_batches:_BatchedBook._delivery",
        "return pending or evidence[-1:]", "return evidence[-1:]", "0 != 1"),
    "host_reader": Probe("affected", "31", "s90_lanes.capability.test_host_pinned_reader",
        "HostPinnedReader.execute", "a live reader must still check the external restart checkpoint",
        "PinnedReaderTests.test_preapproved_plan_cannot_outlive_three_file_restore",
        "s90_lanes.capability.host_pinned_reader:_verify_checkpoint",
        'value == fingerprint.encode("ascii")', "len(value) == 64", "ValueError not raised"),
    "host_writer": Probe("affected", "31", "s90_lanes.capability.test_host_catalog_writer",
        "HostCatalogWriter.revoke", "a writer exit after commit cannot leave an older approval usable",
        "HostWriterTests.test_approval_after_interrupted_confirmation",
        "s90_lanes.capability.host_catalog_writer:_publish",
        "temp.replace(path)", "if len(value) == 64: temp.replace(path)", "ValueError not raised"),
    "person_journal": Probe("affected", "14/15/17/29", "s90_lanes.test_personality_journal",
        "personality_epoch.restore", "both head reads must detect a canonically different scalar",
        "JournalTests.test_equal_scalars_can_change_canonical_bytes",
        "s90_lanes.personality_epoch:_same_journals",
        "value is not old_value", "value != old_value", "True is not false"),
    "relay_history": Probe("affected", "14/19/20/29", "scripts.test_relay_history",
        "PinnedRelaySession.restore", "profile withdrawal must survive quiet relay restart",
        "RelayHistoryControls.test_two_header_states_and_independent_barriers",
        "s90_lanes.draft_relay:_profile_digest",
        'b"".join(pas._packer.prefix)', 'b""', "[False, False]"),
    "person_delivery": Probe("affected", "14/17/29", "s90_lanes.test_personality_delivery",
        "personality_delivery.resume", "confirmation alone cannot replace the independently read pin",
        "DeliveryTests.test_read_back_the_new_pin_even_after_true",
        "s90_lanes.personality_delivery:_Delivery._commit",
        "self._check(next_pin, journals, saved)", "pass", "ContractError not raised"),
    "sim_receipt": Probe("affected", "35", "s90_lanes.device.test_recorded",
        "RecordedSimulator.verify", "a successful row count cannot replace verdict readback",
        "Recorded.test_settlement_must_read_back_actual_row",
        "s90_lanes.device.recorded:ReceiptJournal._finish",
        "self._row(db, owner, operation) == (verdict.status, verdict.proven_steps)", "True",
        "ValueError not raised"),
    "sim_host_reservation": Probe("affected", "35", "s90_lanes.device.test_reserved",
        "RecordedSimulator.simulate", "an interrupted step remains consumed across local rollback",
        "HostReservedTests.test_interrupt_and_restore_cannot_reissue",
        "s90_lanes.device.reserved:HostReservedJournal._reserve",
        "self._host._reserve(owner, operation)", "pass", "ValueError not raised"),
    "sim_host_rebinding": Probe("affected", "35", "s90_lanes.device.test_ordered",
        "OrderedJournal._reserve", "a rejected retry cannot recreate a rolled-back host claim",
        "OrderedTests.test_rejected_retry_must_not_repair_or_rebind_host",
        "s90_lanes.device.ordered:OrderedJournal._reserve",
        "with self._connection(write=True) as db:",
        "return HostReservedJournal._reserve(self, owner, operation)\n    with self._connection(write=True) as db:",
        "is not None"),
    "self_origin": Probe("affected", "16", "s90_lanes.test_self_origin",
        "OriginHistory.project", "a derived return must not count as an independent observation",
        "OriginTests.test_derived_return_is_not_an_observation",
        "s90_lanes.self_origin:OriginHistory._check_observations",
        "verified.isdisjoint(other)", "True", "ContractError not raised"),
    "self_direction": Probe("affected", "16", "scripts.test_audit_self_origin_direction",
        "OriginHistory.project", "later claims cannot establish independence by append order",
        "DirectionTests.test_sequence_is_not_a_dependency",
        "s90_lanes.self_origin:OriginHistory._check_observations",
        "other.update(lineage)", "if not verified: other.update(lineage)", "false_release"),
    "person_preference": Probe("affected", "14", "s90_lanes.test_personality_preference",
        "PreferenceSession.begin", "a preference needs the same live approval before and after assembly",
        "PreferenceTests.test_approval_changed_during_assembly",
        "s90_lanes.personality_preference:PreferenceSession.begin",
        "_read(live, seq) == stamp", "True", "ContractError not raised"),
    "person_preference_retry": Probe("affected", "14",
        "scripts.test_preference_history.PreferenceHistoryTests.test_late_authoritative_change_cannot_be_undone_by_replay",
        "PreferenceSession.begin", "a late denial must survive replay and leave the work review intact", "",
        "s90_lanes.personality_preference:_read",
        "live.observed[seq] = None", "pass", "consumed"),
    "relay_crash_clock": Probe("affected", "19",
        "scripts.test_relay_crash.CrashTests.test_reexport_requires_exact_current_clock_and_original_evidence",
        "replay_relay_crash.matches", "restored history must reject a backward clock even on exact re-export", "",
        "scripts.replay_relay_crash:matches",
        'report["watermark"] > clock', "False", "True is not false"),
    "person_preference_handoff": Probe("affected", "14", "s90_lanes.test_preference_recovery",
        "preference_recovery.restore", "a reloaded authoritative denial must still refuse the old approval",
        "RecoveryTests.test_late_denial_survives_reconnection",
        "s90_lanes.preference_recovery:_observations", "result[seq] = None", "pass", "ContractError not raised"),
    "group_review": Probe("affected", "23/27/29", "s90_lanes.test_evolution_group",
        "GroupFeedbackEvolution.project", "a newer peer observation must veto an in-flight publication",
        "ReviewTests.test_peer_progress_during_validation_prevents_publication",
        "s90_lanes.evolution_group:GroupFeedbackEvolution.project",
        "(cutoff, latest) == (now_utc, marks)", "True", "ContractError not raised"),
    "reflection_lineage": Probe("affected", "25", "s90_lanes.test_reflection_lineage",
        "LineageReflection.project", "a derived receipt cannot independently establish a stage difference",
        "LineageTests.test_reissued_report_is_not_an_independent_reading",
        "s90_lanes.reflection_lineage:_lineage",
        "if parents or positions.setdefault", "if positions.setdefault", "'mismatch' != 'ambiguous'"),
    "reflection_index": Probe("affected", "25", "s90_lanes.test_reflection_index",
        "IndexedReflection.project", "a reissued observation cannot fill a direct role",
        "IndexTests.test_reissued_reading_never_fills_a_role",
        "s90_lanes.reflection_index:_project",
        "if parents or len(positions)", "if len(positions)", "'mismatch' != 'ambiguous'"),
    "gateway_cost_json": Probe("affected", "18", "s90_lanes.test_gateway_cost_json",
        "export_cost", "the sum of two safe charges must remain exact after a JSON round trip",
        "CostExportTests.test_sum_of_two_safe_charges_stays_exact",
        "s90_lanes.gateway_cost_json:_decimal",
        "return str(value)", "return str(int(float(value)))", "9007199254740992 != 9007199254740993"),
    "reflection_authority": Probe("affected", "25", "s90_lanes.test_reflection_authority",
        "LineageAuthority.project", "a same-length replica must retain all committed parent links",
        "AuthorityTests.test_equal_length_cannot_erase_a_parent",
        "s90_lanes.reflection_authority:LineageAuthority.project",
        "_digest(rows) == prefix", "True", "ContractError not raised"),
    "gateway_cost_acceptance": Probe("affected", "18", "s90_lanes.test_gateway_cost_acceptance",
        "CostOffer.accept", "a later withdrawal fences an already parsed accounting reply",
        "AcceptanceTests.test_withdrawal_fences_pending_reply",
        "s90_lanes.gateway_cost_acceptance:CostOffer.accept",
        "observe_cost(self._journal, pins=list(self._pins), now_utc=now_utc)", "pass",
        "ContractError not raised"),
    "draft_transition": Probe("affected", "20", "s90_lanes.capability.test_draft_transition",
        "reconcile_transition", "a matching target in a different generation cannot settle an unknown write",
        "TransitionTests.test_matching_target_in_another_generation_cannot_settle",
        "s90_lanes.capability.draft_transition:reconcile_transition",
        'generation != doc["generation"]', "False", "ValueError not raised"),
    "agenda_catchup": Probe("affected", "21", "s90_lanes.test_catchup_agenda",
        "CatchUpAgenda.run_pending", "a slow optional sample cannot displace a known later trigger",
        "CatchUpTests.test_optional_slow_observer_must_not_displace_a_known_future_trigger",
        "s90_lanes.catchup_agenda:_last_chance",
        "all(end - now <= delay for _, _, _, end in jobs)", "True", "1 != 2"),
    "agenda_wake": Probe("affected", "21", "s90_lanes.test_agenda_wake",
        "CatchUpAgenda.run_pending", "a peer arriving during catch-up keeps the original wake",
        "WakeTests.test_peer_due_on_return_is_sampled_before_expiry",
        "s90_lanes.catchup_agenda:CatchUpAgenda._delay",
        "if resume_at is not None:", "if False:", "1 != 2"),
    "agenda_wake_replay": Probe("affected", "21", "scripts.test_replay_agenda_wake",
        "replay_agenda_wake.validate", "observation and settlement clocks account for every wait",
        "WakeReplayTests.test_no_duplicate_observation_or_fabricated_wait",
        "scripts.replay_agenda_wake:validate",
        "max(stamp for state, stamp in final.values()) == clock", "True", "ValueError not raised"),
    "dream_contrast": Probe("affected", "26", "s90_lanes.test_dream_contrast",
        "ContrastDreamWorker.submit", "the second event can supply a different time for the same person",
        "ContrastTests.test_same_person_uses_second_time_and_keeps_the_original_pair",
        "s90_lanes.dream_contrast:_contrast",
        'when = right["at_utc"]', 'when = left["at_utc"]', "300 != 200"),
    "dream_contrast_replay": Probe("affected", "26", "scripts.test_replay_dream_contrast",
        "replay_dream_contrast.validate", "a distinguishable pair cannot be scored as resolved at its first time",
        "ContrastReplayTests.test_parent_cannot_be_relabelled_when_a_time_witness_exists",
        "scripts.replay_dream_contrast:validate",
        'and new["at_utc"] == when', "and True", "ValueError not raised"),
    "review_journal": Probe("affected", "27", "s90_lanes.test_review_journal",
        "JournaledReview.project", "a complete older database cannot satisfy a newer external receipt",
        "JournalTests.test_latest_external_receipt_blocks_rollback_of_intact_database",
        "s90_lanes.review_journal:_check_floor",
        "0 <= n <= len(events) and floor == _receipt(identity, events[:n])",
        "True", "ContractError not raised"),
    "review_journal_replay": Probe("affected", "27", "scripts.test_replay_review_journal",
        "replay_review_journal.validate", "compare the entire edition even when the revision matches",
        "ReplayTests.test_replayed_edition_must_match_content_and_not_just_revision",
        "scripts.replay_review_journal:validate",
        'row["journal"]["edition"] == row["steady"]["edition"]', "True", "ValueError not raised"),
    "resident_review": Probe("affected", "27", "s90_lanes.test_resident_review",
        "ResidentReview.project", "a replaced progress file cannot validate a changed peer of equal length",
        "ResidentTests.test_replaced_progress_cannot_substitute_same_length_peer",
        "s90_lanes.review_journal:JournaledReview._resume",
        'events[-1]["cut"] == cut', "True", "ContractError not raised"),
    "resident_review_replay": Probe("affected", "27", "scripts.test_replay_resident_review",
        "replay_resident_review.validate", "compare intermediate review projections at identical event counts",
        "ResidentReplayTests.test_same_final_edition_cannot_hide_intermediate_drift",
        "scripts.replay_resident_review:validate",
        'row["traces"]["resident"] == row["traces"]["journal"]', "True", "ValueError not raised"),
    "closed_plans": Probe("affected", "31/20", "s90_lanes.capability.test_closed_plans",
        "CapabilityManager.preview", "a forced chain must include the transitive upstream steps",
        "ClosedPlans.test_forced_closure_skips_subset_enumeration",
        "s90_lanes.capability.api:_required_steps",
        "pending.append(link.producer)", "pass", "missing transitive steps"),
    "closed_plan_replay": Probe("affected", "31", "scripts.test_replay_closed_plans",
        "replay_closed_plans.validate", "a source substitution cannot pass with the same step count",
        "CoverReplay.test_step_count_does_not_prove_source",
        "scripts.replay_closed_plans:validate",
        "paired.encode(result) == paired.encode(expected(case))", "True", "ValueError not raised"),
    "sim_process_owner": Probe("affected", "32/33/34/35", "s90_lanes.device.test_process_owner",
        "RecordedSimulator.simulate", "an inherited approval cannot reserve a simulated operation",
        "OwnerTests.test_changed_process_rejected_before_reservation",
        "s90_lanes.device.api:Simulator._require_owner",
        "self._pid == os.getpid()", "True", "ValueError not raised"),
    "sim_process_replay": Probe("affected", "32/35", "scripts.test_replay_device_owner",
        "replay_device_owner.validate", "an interrupted child cannot convert pending to complete",
        "ReplayOwnership.test_pending_cannot_be_completed_even_when_access_is_denied",
        "scripts.replay_device_owner:validate",
        "paired.encode(row) == paired.encode(expected)", "True", "ValueError not raised"),
    "governed_runtime": Probe("affected", "30/20/31", "s90_lanes.capability.test_governance",
        "GovernedRuntime.simulate", "exhausted tail budget prevents any calls or upstream charge",
        "Governance.test_tail_budget_blocks_whole_plan_before_first_call",
        "s90_lanes.capability.governance:GovernedRuntime._admit",
        "r.reserved >= r.policy.limit", "False", "ValueError not raised"),
    "governance_replay": Probe("affected", "30", "scripts.test_replay_governance",
        "replay_governance.validate", "denied plans cannot leak budget on an upstream capability",
        "GovernancePanel.test_budget_refusal_cannot_charge_an_upstream_step",
        "scripts.replay_governance:validate",
        "paired.encode(row) == paired.encode(expected(arm, *case))", "True", "ValueError not raised"),
    "shared_policy": Probe("affected", "30/20", "s90_lanes.capability.test_shared_policy",
        "SharedRuntime.simulate", "last slot remains spent after a fresh session attaches",
        "SharedPolicy.test_exhausted_tail_stays_spent_after_reopen",
        "s90_lanes.capability.shared_policy:SharedRuntime._dispatch",
        "spent >= self._releases[slot].policy.limit", "False", "ValueError not raised"),
    "shared_policy_replay": Probe("affected", "30", "scripts.test_replay_shared_policy",
        "replay_shared_policy.validate", "no upstream reservation when the peer exhausted the tail",
        "SharedPanel.test_aborted_plan_cannot_charge_its_prefix",
        "scripts.replay_shared_policy:validate",
        "paired.encode(row) == paired.encode(expected(arm, *case))", "True", "ValueError not raised"),
    "policy_progress": Probe("affected", "30/20", "s90_lanes.capability.test_policy_progress",
        "PolicyStore._open", "rollback cannot refill the spent tail despite same generation",
        "PolicyProgress.test_old_consumption_cannot_refill_the_tail",
        "s90_lanes.capability.shared_policy:_verify_progress",
        "rows != [(1, stamp)]", "False", "RecoveryError not raised"),
    "policy_progress_replay": Probe("affected", "30", "scripts.test_replay_policy_progress",
        "replay_policy_progress.validate", "refusal must leave both stores unchanged",
        "ProgressPanel.test_refused_plan_cannot_change_either_file",
        "scripts.replay_policy_progress:validate",
        "paired.encode(row) == paired.encode(expected(arm, *case))", "True", "ValueError not raised"),
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def declarations():
    """List direct methods, including nonstandard filenames, without importing unknown tests."""
    files = subprocess.check_output(["git", "ls-files", "-z", "--", *ROOTS], cwd=ROOT)
    for name in files.decode().split("\0"):
        if not name.endswith(".py") or re.search(r"(?i)license|notice|copying|holdout|/cal/|/source/", name):
            continue
        path = ROOT / name
        require(not path.is_symlink(), "unexpected symlink")
        raw = path.read_bytes()
        module = name[:-3].replace("/", ".")
        ids = [f"{module}.{c.name}.{n.name}" for c in ast.parse(raw).body if isinstance(c, ast.ClassDef)
               for n in c.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
               and n.name.startswith("test")]
        if ids:
            require(len(ids) == len(set(ids)), f"shadowed declaration in {name}")
            yield name, digest(raw), sorted(ids)


def guard(temp):
    """Audit the selected pure Python tests. This does not sandbox arbitrary code."""
    reads = set()
    observed = set()
    metadata = local()
    path_flag = getattr(os, "O_PATH", 0) if sys.platform == "linux" else 0
    write_flags = os.O_RDWR | os.O_WRONLY | os.O_TRUNC | os.O_CREAT | os.O_APPEND

    def still_canonical(name):
        # Ask the kernel on every repeated read. Resolving each parent in
        # Python is costly on mounted trees. Never reuse an earlier answer.
        try:
            metadata.probing = name
            try:
                fd = os.open(name, path_flag)
            finally:
                metadata.probing = None
            try:
                return (os.readlink(f"/proc/self/fd/{fd}") == name
                        and stat.S_ISREG(os.fstat(fd).st_mode))
            finally:
                os.close(fd)
        except OSError:
            return False

    def hook(event, args):
        if event in {"socket.connect", "socket.bind", "socket.getaddrinfo", "subprocess.Popen",
                     "os.system", "os.exec", "os.posix_spawn"}:
            raise RuntimeError("unexpected external operation")
        if event == "open" and not isinstance(args[0], int):
            name, _, flags = args
            # The O_PATH metadata lookup itself emits a nested audit event.
            if flags & path_flag and getattr(metadata, "probing", None) is name:
                return
            writing = flags & write_flags
            name = os.fsdecode(name)
            if path_flag and not flags & path_flag and not writing and name in observed and still_canonical(name):
                return
            path = Path(name).resolve()
            if EXCLUDED.search(str(path)):
                raise RuntimeError("excluded input")
            if writing and not path.is_relative_to(temp):
                raise RuntimeError("unexpected file write")
            if path.is_relative_to(ROOT) and not path.is_relative_to(temp) and path.is_file():
                reads.add(str(path.relative_to(ROOT)))
                if name == str(path):
                    observed.add(name)
    sys.addaudithook(hook)
    return reads


def mutate(probe):
    module, name = probe.function.split(":")
    func = importlib.import_module(module)
    for field in name.split("."):
        func = getattr(func, field)
    source = textwrap.dedent(inspect.getsource(func))
    require(source.count(probe.before) == 1, "mutation site changed")
    namespace = {}
    exec(compile(source.replace(probe.before, probe.after), "<isolated probe>", "exec"),
         func.__globals__, namespace)
    # Existing imports and bound callers must see this fault too. The worker exits after the test.
    edited = namespace[func.__name__]
    if isinstance(edited, staticmethod):
        edited = edited.__func__
    func.__code__ = edited.__code__


class Timed(unittest.TestResult):
    def __init__(self):
        super().__init__()
        self.times = {}

    def startTest(self, test):
        super().startTest(test)
        self.start = perf_counter()

    def stopTest(self, test):
        require(test.id() not in self.times, "duplicate test")
        self.times[test.id()] = round(1000 * (perf_counter() - self.start), 6)
        super().stopTest(test)


def worker(names, fault):
    reads = guard(Path(os.environ["TMPDIR"]).resolve())
    result = Timed()
    for name in names:
        probe = PROBES[name]
        target = probe.target
        if fault:
            require(len(names) == 1, "one mutation per process")
            mutate(probe)
            target += "." + probe.witness if probe.witness else ""
        suite = unittest.defaultTestLoader.loadTestsFromName(target)
        require(not unittest.defaultTestLoader.errors and suite.countTestCases(), "empty or broken suite")
        suite.run(result)
    require(not (result.skipped or result.errors or result.expectedFailures or result.unexpectedSuccesses),
            f"skip or non-assertion failure in {names}: {[t.id() for t, _ in result.errors]}")
    if fault:
        require(list(result.times) == [target] and result.failures and all(
            getattr(t, "test_case", t).id() == target and "AssertionError:" in detail
            and probe.failure in detail.split("AssertionError:")[-1] for t, detail in result.failures),
            f"mutation escaped intended assertion for {target}")
    else:
        require(result.wasSuccessful(), f"failures: {[t.id() for t, _ in result.failures]}")
    paths = sorted(reads)
    return dict(tests_ms=result.times, read_paths=paths, read_sha256=read_digest(paths, file_hashes(paths)))


def run(names, fault=False, seed=11):
    with tempfile.TemporaryDirectory() as temp:
        # -B alone can still load a stale bytecode cache and hide source reads.
        args = [sys.executable, "-B", "-X", f"pycache_prefix={temp}/cache",
                "-m", "checks.s90_suite", "--worker", *names]
        if fault:
            args.append("--fault")
        env = dict(os.environ, TMPDIR=temp, PYTHONHASHSEED=str(seed))
        start = perf_counter()
        out = subprocess.check_output(args, cwd=ROOT, env=env, timeout=90)
        return dict(seed=seed, wall_ms=round((perf_counter() - start)*1000, 3), **json.loads(out))


def exercise(name):
    runs = [run([name], seed=seed) for seed in SEEDS]
    require(all(r["tests_ms"].keys() == runs[0]["tests_ms"].keys() for r in runs), "ID drift")
    paths = [run_data.pop("read_paths") for run_data in runs]
    require(all(p == paths[0] for p in paths) and all(r["read_sha256"] == runs[0]["read_sha256"]
            for r in runs), "input drift across seeds")
    fault = run([name], fault=True)
    return dict(**asdict(PROBES[name]), command="python -B -m unittest " + PROBES[name].target,
                runs=runs, caught=next(iter(fault["tests_ms"])), read_paths=paths[0])


def inputs(observed=()):
    paths = FIXED.union(observed)
    for probe in PROBES.values():
        module = probe.function.partition(":")[0].split(".")
        require(module[0] in ROOTS and all(part.isidentifier() for part in module), "unexpected probe module")
        paths.add("/".join(module) + ".py")
    return file_hashes(paths)


def file_hashes(paths):
    result = {}
    for name in sorted(paths):
        path = ROOT / name
        parts = Path(name).parts
        require(name in FIXED or (len(parts) > 1 and parts[0] in (*ROOTS, "baselines")
                and path.suffix in (".py", ".json", ".txt") and ".." not in parts
                and not EXCLUDED.search("/" + name)), "unexpected input")
        require(path.resolve() == path and path.is_file(), "missing input or unexpected symlink")
        result[name] = digest(path.read_bytes())
    return result


def read_digest(paths, hashes):
    return digest(json.dumps([(p, hashes[p]) for p in paths], separators=(",", ":")).encode())


def recorded_inputs(groups):
    observed = set()
    for group in groups.values():
        paths = group.get("read_paths")
        require(type(paths) is list and paths and all(type(p) is str for p in paths)
                and paths == sorted(set(paths)), "invalid observed paths")
        observed.update(paths)
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", *ROOTS, "baselines", *sorted(FIXED)],
                                      cwd=ROOT).decode().split("\0")
    require(observed.issubset(tracked), "untracked observed input")
    hashes = inputs(observed)
    for group in groups.values():
        expected = read_digest(group["read_paths"], hashes)
        require(all(run["read_sha256"] == expected for run in group["runs"]), "stale observed inputs")
    return hashes


def valid_measurement(run, seed, methods):
    wall = run["wall_ms"]
    timings = run["tests_ms"]
    return (type(run.get("seed")) is int and run["seed"] == seed
            and type(wall) in (int, float) and isfinite(wall) and wall > 0 and timings.keys() == methods
            and all(type(value) in (int, float) and isfinite(value) and value >= 0 for value in timings.values()))


def inventory(groups, files):
    require(groups.keys() == PROBES.keys(), "group mismatch")
    selected = {}
    for key, group in groups.items():
        probe = PROBES[key]
        expected = probe.target + ("." + probe.witness if probe.witness else "")
        runs = group["runs"]
        require(len(runs) == len(SEEDS) and all(group[k] == v for k, v in asdict(probe).items()),
                "stale group")
        methods = set(runs[0]["tests_ms"])
        require(group["command"] == "python -B -m unittest " + probe.target, "stale command")
        require(expected in methods and group["caught"] == expected and all(
            valid_measurement(run, seed, methods) for run, seed in zip(runs, SEEDS)), "missing replay")
        for test in methods:
            require(test not in selected and (test == probe.target or test.startswith(probe.target + ".")),
                    "unexpected or duplicate method")
            selected[test] = key
    counts = Counter(dict.fromkeys(("core", "affected", "release", "historical", "retired", "unclassified"), 0))
    sources = {}
    for path, sha, methods in files:
        layers = {}
        for test in methods:
            if test in selected:
                group = selected.pop(test)
                layer = PROBES[group].layer
            else:
                group = layer = "release" if test.startswith(FROZEN) else "unclassified"
            counts[layer] += 1
            layers.setdefault(group, []).append(test)
        sources[path] = dict(sha256=sha, groups=layers)
    require(not selected and counts["release"] == 2, "declaration and execution mismatch")
    return dict(counts=counts, sources=sources)


def render(doc):
    lines = ["# S-08 | python -B -m checks.s90_suite | last pass " + doc["commit"],
             "# " + json.dumps(doc["counts"], sort_keys=True),
             "# Every row inherits group contract, source digest and measured ms from the paired JSON.",
             "# release = restricted. unclassified = pending, no waiver. No automatic historical retirement.",
             "# layer group test_id"]
    for file in doc["sources"].values():
        for group, ids in file["groups"].items():
            layer = doc["groups"].get(group, {}).get("layer", group)
            lines.extend(f"{layer} {group} {test}" for test in ids)
    return ("\n".join(lines) + "\n").encode()


def publish(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(data)
        temp = Path(stream.name)
    try:
        require(data and temp.read_bytes() == data, "incomplete write")
        temp.chmod(0o644)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def current():
    doc = json.loads(STEM.with_suffix(".json").read_bytes())
    require(doc["schema"] == "s90.suite.v1" and doc["inputs"] == recorded_inputs(doc["groups"])
            and re.fullmatch(r"[0-9a-f]{40}", doc["commit"])
            and doc["pending_pins"] == list(BLOCKED) and doc["hash_seeds"] == list(SEEDS), "stale inputs")
    require(all(doc[k] == v for k, v in inventory(doc["groups"], declarations()).items()),
            "stale coverage inventory")
    require(STEM.with_suffix(".txt").read_bytes() == render(doc), "stale text listing")
    return doc


def refresh():
    git = lambda *args: subprocess.check_output(["git", *args], cwd=ROOT).decode().strip()
    scope = (*ROOTS, "baselines/s89_b", "baselines/__init__.py", *sorted(FIXED))
    require(not git("status", "--short", "--", *scope),
            "commit implementation and inputs before recording passing revision")
    head = git("rev-parse", "HEAD")
    prior = STEM.with_suffix(".json")
    before = inputs()
    files = list(declarations())
    groups = {name: exercise(name) for name in PROBES}
    summary = inventory(groups, files)
    if prior.exists():
        old = json.loads(prior.read_bytes())["groups"]
        for key, group in old.items():
            require(group["runs"][0]["tests_ms"].keys() <= groups[key]["runs"][0]["tests_ms"].keys(),
                    "previously selected test dropped")
    hashes = recorded_inputs(groups)
    require(head == git("rev-parse", "HEAD") and inputs() == before and list(declarations()) == files
            and not git("status", "--short", "--", *scope),
            "inputs changed during replay")
    doc = dict(schema="s90.suite.v1", commit=head, inputs=hashes, groups=groups, **summary,
               pending_pins=list(BLOCKED), hash_seeds=list(SEEDS),
               scope="direct Python methods only, see v3/reviews/S08-regression-inventory.md")
    data = (json.dumps(doc, ensure_ascii=False, indent=2) + "\n").encode()
    require(json.loads(data) == doc, "invalid serialization")
    publish(prior, data)
    publish(STEM.with_suffix(".txt"), render(doc))
    print(current()["counts"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--worker", nargs="+", choices=PROBES, help=argparse.SUPPRESS)
    modes.add_argument("--refresh", action="store_true")
    modes.add_argument("--check", action="store_true")
    cli.add_argument("--fault", action="store_true", help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.worker:
        print(json.dumps(worker(args.worker, args.fault)))
    elif args.refresh:
        refresh()
    else:
        doc = current()
        if args.check:
            print(doc["counts"])
            return
        result = run(list(PROBES))
        expected = {t for g in doc["groups"].values() for t in g["runs"][0]["tests_ms"]}
        require(expected == result["tests_ms"].keys(), "daily suite did not run exactly the declared tests")
        paths = result["read_paths"]
        require(set(paths) <= doc["inputs"].keys() and result["read_sha256"] == read_digest(paths, doc["inputs"]),
                "daily run used new or changed inputs")
        print(len(expected), "passed", result["wall_ms"], "ms wall")


if __name__ == "__main__":
    main()
