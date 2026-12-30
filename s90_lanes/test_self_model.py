"""Self Model contracts, deliberately separate from live host acceptance."""
import json
from dataclasses import replace
from unittest import TestCase

from s90_integrated.schema import ContractError
from s90_lanes.capability.api import Capability, CapabilityManager, Manifest
from s90_lanes.capability.runtime import Principal, Target, ToolRuntime
from s90_lanes.self_model import MAX_EVENTS, SelfModel, simulation_view
from scripts.replay_self96 import BINDING, chain, event, measure


def project(rows, now=10, model=None):
    return (model or SelfModel(**BINDING)).project(rows, through=len(rows), now_utc=now)


class SelfTest(TestCase):
    def test_projection_and_evidence(self):
        rows = chain()
        v = project(rows, 5)
        self.assertEqual((v["permission"], v["expires_utc"]), ("active", 8))
        experience, = v["experiences"]
        self.assertEqual(experience["sources"], [1, 2, 3, 4, 5])
        self.assertEqual((experience["at_utc"], experience["verified_utc"]), (3, 5))
        self.assertEqual(whole := json.loads(json.dumps(v)), v)
        with self.assertRaises(TypeError):
            v["experiences"][0]["sources"].clear()
        rows[2]["operation"] = "mutated"
        self.assertEqual(v, whole)

    def test_receipts_do_not_grant_permissions(self):
        for kind in ("inference", "plugin_report"):
            rows = [event(1, kind, claim="completed", evidence="ref")]
            v = project(rows)
            self.assertIsNone(v["current"])
            self.assertEqual(v["unverified"][0]["origin"], kind)
            self.assertFalse(v["experiences"])
            self.assertFalse(project(rows + [event(2, "withdraw", source=1)])["unverified"])
            with self.assertRaises(ContractError):
                project(rows + [chain()[1]])
        self.assertEqual(project([])["permission"], "unavailable")

    def test_replay_conflict_missing_tail_and_clock_regression(self):
        m = SelfModel(**BINDING)
        rows = chain()
        self.assertEqual(project(rows, 7, m), project(rows, 7, m))
        rows[4]["outcome"] = "failed"
        with self.assertRaises(ContractError):
            project(rows, 8, m)
        with self.assertRaises(ContractError):
            project(chain(), 7, m)
        self.assertEqual(project(chain(), 8, m)["permission"], "expired")
        with self.assertRaises(ContractError):
            m.project(chain(), through=6, now_utc=8)
        with self.assertRaises(ContractError):
            project(chain(), 8, m)
        self.assertFalse(project(chain() + [event(6, "withdraw", source=1)], 8, m)["experiences"])

    def test_bad_shapes_and_references(self):
        for i, row in enumerate(chain()):
            for key, value in row.items():
                for bad in ((True, -1 if key == "at_utc" else 0, 1.0) if type(value) is int else (None, "", " ", "\ud800")):
                    with self.subTest(i=i, key=key), self.assertRaises(ContractError):
                        project(chain()[:i] + [dict(row, **{key: bad})])
            with self.assertRaises(ContractError):
                project(chain()[:i] + [dict(row, extra=True)])
        with self.assertRaises(ContractError):
            project(chain(), now=4)
        for i in range(1, 5):
            for key in ("version", "target_version", *BINDING):
                with self.subTest(i=i, key=key), self.assertRaises(ContractError):
                    project(chain()[:i] + [dict(chain()[i], **{key: 2 if 'version' in key else 'other'})])

    def test_issuer_evidence_and_proof_isolation(self):
        for key, value in (("issuer", "runtime"), ("evidence", "return1"),
                           ("operation", "different"), ("attempt", 2), ("result", 3)):
            with self.assertRaises(ContractError):
                project(chain()[:4] + [dict(chain()[-1], **{key: value})])
        for i in (3, 4):
            for issuer in ("editor", "assistant", "owner"):
                with self.assertRaises(ContractError):
                    project(chain()[:i] + [dict(chain()[i], issuer=issuer)])
        with self.assertRaises(ContractError):
            project(chain() + [event(6, "attempt", grant=2, operation="first")])
        for state in ("failed", "partial", "unknown", "cancelled"):
            with self.assertRaises(ContractError):
                project(chain()[:3] + [dict(chain()[3], outcome=state), chain()[4]])

    def test_unknown_receipts_can_be_reconciled_without_reexecution(self):
        rows = chain()[:3] + [dict(chain()[3], outcome="unknown", evidence="missing")]
        rows += [dict(chain()[3], seq=5, at_utc=5)]
        rows += [dict(chain()[4], seq=6, at_utc=6, outcome="unknown", result=5, evidence="pending")]
        self.assertFalse(project(rows)["experiences"])
        with self.assertRaises(ContractError):
            project(rows + [dict(chain()[3], seq=7, at_utc=7, evidence="retry")])
        v = project(rows + [dict(chain()[4], seq=7, at_utc=7, result=5)])
        self.assertEqual(v["experiences"][0]["sources"], list(range(1, 8)))

    def test_unknown_verification_cannot_be_repeated_by_same_issuer(self):
        rows = chain()[:3] + [dict(chain()[3], outcome="unknown", evidence="missing")]
        rows += [dict(chain()[3], seq=5, at_utc=5, outcome="returned", evidence="return2")]
        rows += [dict(chain()[4], seq=6, at_utc=6, outcome="unknown",
                     result=5, evidence="verify1")]
        duplicate = dict(chain()[4], seq=7, at_utc=7, outcome="unknown",
                         result=5, evidence="verify2")
        with self.assertRaises(ContractError):
            project(rows + [duplicate])

    def test_execution_receipts_cannot_create_unauthorized_or_duplicate_effects(self):
        cases = (
            [event(1, "attempt", grant=2, operation="before-grant")],
            chain() + [event(6, "attempt", grant=2, operation="after-expiry",
                             at_utc=9)],
            chain()[:4] + [dict(chain()[3], seq=5, at_utc=5, evidence="return2")],
        )
        for rows in cases:
            with self.subTest(rows=rows):
                with self.assertRaises(ContractError):
                    project(rows, now=max(row["at_utc"] for row in rows))

    def test_expiry_rejects_new_attempt_but_reconciles_authorized_late_receipt(self):
        rows = chain()[:3] + [
            dict(chain()[3], seq=4, at_utc=4, outcome="unknown", evidence="missing"),
            dict(chain()[3], seq=5, at_utc=9, outcome="returned", evidence="return-late"),
        ]
        pending = project(rows, now=9)
        self.assertEqual(pending["permission"], "expired")
        self.assertFalse(pending["experiences"])
        with self.assertRaises(ContractError):
            project(rows + [event(6, "attempt", grant=2, operation="second", at_utc=9)], now=9)

        verified = project(rows + [dict(chain()[4], seq=6, at_utc=10, result=5,
                                        evidence="effect-late")], now=10)
        self.assertEqual(verified["permission"], "expired")
        self.assertEqual(verified["experiences"][0]["sources"], [1, 2, 3, 4, 5, 6])

    def test_replacement_and_withdrawal_never_restore_old_grants(self):
        for row in (event(3, "install"), event(3, "remove", install=1),
                    event(3, "revoke", grant=2), event(3, "withdraw", source=2),
                    event(3, "grant", install=1, expires_utc=10)):
            with self.assertRaises(ContractError):
                project(chain()[:2] + [row, dict(chain()[2], seq=4, at_utc=4)])
        for key in ("version", "target_version"):
            rows = [event(1, "install", **{key: 2}), event(2, "install")]
            with self.assertRaises(ContractError):
                project(rows)
        with self.assertRaises(ContractError):
            project(chain()[:2] + [dict(chain()[2], at_utc=8)])

    def test_operations_are_independent_even_if_times_match(self):
        rows = chain() + [dict(r, seq=i, at_utc=5, operation="second")
                          for i, r in enumerate(chain()[2:], 6)]
        rows[6].update(attempt=6, evidence="return2")
        rows[7].update(attempt=6, evidence="effect2", result=7)
        self.assertEqual(len(project(rows)["experiences"]), 2)
        rows += [event(9, "withdraw", source=4)]
        self.assertEqual([x["operation"] for x in project(rows)["experiences"]], ["second"])
        rows += [event(10, "withdraw", source=2)]
        self.assertFalse(project(rows)["experiences"])

    def test_clock_regression_cannot_hide_known_withdrawal(self):
        model = SelfModel(**BINDING)
        project(chain(), 7, model)
        with self.assertRaises(ContractError):
            project(chain() + [event(6, "withdraw", source=4)], 5, model)
        with self.assertRaises(ContractError):
            project(chain() + [event(6, "revoke", grant=2)], 8, model)

    def test_rejected_batch_cannot_replace_an_observed_withdrawal(self):
        note = event(7, "plugin_report", claim="completed", evidence="report")
        for suffix in ([], [None], [event(7, "unknownkind")],
                       [dict(note, evidence="effect1")], [dict(note, at_utc=9)]):
            with self.subTest(suffix=suffix):
                live = SelfModel(**BINDING)
                project(chain(), 8, live)
                rows = chain() + [event(6, "withdraw", source=4)] + suffix
                with self.assertRaises(ContractError):
                    live.project(rows, through=7, now_utc=8)
                rows[5] = event(6, "revoke", grant=2)
                with self.assertRaises(ContractError):
                    project(rows[:6] + [note], 9, live)

    def test_observed_rows_beyond_declared_watermark_need_trusted_recovery(self):
        live = SelfModel(**BINDING)
        project(chain(), 6, live)
        with self.assertRaises(ContractError):
            live.project(chain()+[event(6, "withdraw", source=4)], through=5, now_utc=6)
        with self.assertRaises(ContractError):
            project(chain(), 6, live)

    def test_low_watermark_cannot_conceal_a_later_withdrawal(self):
        live = SelfModel(**BINDING)
        self.assertTrue(project(chain(), 6, live)["experiences"])
        with self.assertRaises(ContractError):
            live.project(chain()+[event(6, "withdraw", source=4)], through=4, now_utc=6)
        with self.assertRaises(ContractError):
            project(chain(), 7, live)

    def test_valid_incomplete_batch_can_only_be_extended_in_place(self):
        live = SelfModel(**BINDING)
        rows = chain() + [event(6, "withdraw", source=5)]
        with self.assertRaises(ContractError):
            live.project(rows, through=7, now_utc=8)
        with self.assertRaises(ContractError):
            project(rows, 8, live)
        view = project(rows + [event(7, "revoke", grant=2)], 8, live)
        self.assertEqual(view["operations"]["first"]["state"], "withdrawn")
        self.assertFalse(view["experiences"])

    def test_capacity_and_malformed_tail_pin_the_watermark(self):
        m = SelfModel(**BINDING)
        rows = chain() + [event(i, "inference", claim="completed", evidence=str(i))
                          for i in range(6, MAX_EVENTS + 1)]
        self.assertTrue(project(rows, MAX_EVENTS, m)["experiences"])
        with self.assertRaises(ContractError):
            project(rows + [event(MAX_EVENTS + 1, "withdraw", source=2)], MAX_EVENTS + 1, m)
        with self.assertRaises(ContractError):
            project(rows, MAX_EVENTS + 1, m)

    def test_simulated_ticket_owner_target_and_plan_are_checked(self):
        manifest = Manifest("p", 1, (Capability("read", "lookup", (), ("info",)),))
        manager = CapabilityManager((manifest,))
        h, = manager.install("p", manifest)
        owner = Principal("a", "room")
        t = Target("room", "file", 1)
        tools = ToolRuntime(manager)
        tools.publish(t)
        g = tools.grant(owner, t, (h,))
        ticket = tools.preview(owner, g, "op", ("info",), {h: {}})
        for p, obj in ((replace(owner, actor="b"), ticket), (owner, replace(ticket)),
                       (replace(owner, space="group"), ticket)):
            with self.assertRaises(ValueError):
                simulation_view(tools, p, obj)
        tools.publish(replace(t, version=2))
        view = simulation_view(tools, owner, ticket)
        self.assertTrue(view["current_plan"])
        self.assertFalse(view["simulated_grant"])
        with self.assertRaises(ContractError):
            project([dict(view)])

    def test_replay_program(self):
        self.assertEqual(measure()["counts"]["simulation_reads"], 15)
