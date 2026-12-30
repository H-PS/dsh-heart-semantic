from copy import deepcopy
from hashlib import sha256
import json
from unittest import TestCase
from unittest.mock import Mock

from s90_integrated.schema import ContractError
from s90_lanes.self_model import SelfModel
from s90_lanes.self_history import SelfHistory
from scripts.replay_self96 import BINDING, cases, chain, event


def pin(raw):
    return sha256(raw).hexdigest()


def seal(pages, now, previous=None):
    return SelfHistory(**BINDING).checkpoint(
        pages, through=list(map(len, pages)), now_utc=now, previous=previous,
        expected_sha256=pin(previous) if previous is not None else None)


def read(pages, now, checkpoint, *, latest=None, binding=BINDING):
    return SelfHistory(**binding).project(
        pages, through=list(map(len, pages)), now_utc=now, checkpoint=checkpoint,
        latest=latest if latest is not None else lambda: pin(checkpoint))


class SelfHistoryTests(TestCase):
    def test_every_old_case_at_every_possible_generation_cut(self):
        for label, rows, _ in cases():
            now = rows[-1]["at_utc"]
            expected = SelfModel(**BINDING).project(rows, through=len(rows), now_utc=now)
            for n in range(1, len(rows)):
                with self.subTest(label=label, n=n):
                    prior = seal([rows[:n]], rows[n-1]["at_utc"])
                    pages = [rows[:n], rows[n:]]
                    current = seal(pages, now, prior)
                    self.assertEqual(read(pages, now, current), expected)
                    self.assertEqual(current, seal(pages, now, current))

    def test_old_pin_same_length_substitution_and_expired_clock(self):
        old = seal([chain()], 5)
        for tail in (event(6, "withdraw", source=4), event(6, "remove", install=1),
                     event(6, "install", version=2), event(6, "revoke", grant=2)):
            pages = [chain(), [tail]]
            fresh = seal(pages, 6, old)
            self.assertNotEqual(fresh, old)
            self.assertEqual(len(read(pages, 6, fresh)["experiences"]), int(tail["kind"] != "withdraw"))
            stale = [chain(), [event(6, "plugin_report", claim="available", evidence="other")]]
            with self.assertRaises(ContractError):
                read(stale, 6, fresh)
            with self.assertRaises(ContractError):
                seal(stale, 7, fresh)
            with self.assertRaises(ContractError):
                read([chain()], 5, old, latest=lambda: pin(fresh))
        expired = seal([chain()], 8, old)
        self.assertEqual(read([chain()], 8, expired)["permission"], "expired")
        with self.assertRaises(ContractError):
            seal([chain()], 7, expired)
        with self.assertRaises(ContractError):
            read([chain()], 7, expired)

    def test_pin_changes_while_reading(self):
        raw = seal([chain()], 5)
        latest = Mock(side_effect=[pin(raw), pin(seal([chain()], 9, raw))])
        with self.assertRaises(ContractError):
            read([chain()], 5, raw, latest=latest)
        self.assertEqual(latest.call_count, 2)

    def test_wrong_or_unavailable_host_pin_never_uses_a_cached_view(self):
        raw = seal([chain()], 5)
        for bad in (None, "", True, pin(raw).encode(), pin(raw).upper()):
            with self.assertRaises(ContractError):
                read([chain()], 5, raw, latest=lambda: bad)
            with self.assertRaises(ContractError):
                SelfHistory(**BINDING).checkpoint([chain()], through=[5], now_utc=5,
                                                  previous=raw, expected_sha256=bad)
        with self.assertRaises(OSError):
            read([chain()], 5, raw, latest=Mock(side_effect=OSError))

    def test_generation_boundaries_are_bound_even_if_flattened_rows_match(self):
        pages = [chain()[:2], chain()[2:]]
        raw = seal(pages, 5)
        for edited in ([chain()], [chain()[:1], chain()[1:]], [chain()[:3], chain()[3:]],
                       [chain()[:2], chain()[2:4]], [chain()[:2], [], chain()[2:]]):
            with self.assertRaises(ContractError):
                seal(edited, 6, raw)
            with self.assertRaises(ContractError):
                read(edited, 5, raw)

    def test_unknown_receipts_and_late_result_over_an_upgrade(self):
        rows = chain()
        pages = [rows[:3], [event(4, "install", version=2)],
                 [dict(rows[3], seq=5, at_utc=5, outcome="unknown", evidence="missing")],
                 [dict(rows[3], seq=6, at_utc=6), dict(rows[4], seq=7, at_utc=7, result=6)]]
        prior = None
        for i in range(1, 5):
            prior = seal(pages[:i], 7, prior)
            view = read(pages[:i], 7, prior)
            self.assertEqual(len(view["experiences"]), int(i == 4))
        self.assertEqual(view["current"]["version"], 2)
        self.assertEqual(view["permission"], "absent")
        self.assertEqual(view["experiences"][0]["version"], 1)
        pages[-1].append(event(8, "withdraw", source=5))
        self.assertFalse(read(pages, 8, seal(pages, 8, prior))["experiences"])

    def test_cross_generation_duplicate_ids_unauthorized_and_stale_attempts(self):
        for tail in (dict(chain()[3], seq=6, at_utc=6, evidence="another"),
                     event(6, "attempt", grant=2, operation="first"),
                     event(6, "attempt", grant=2, operation="later", at_utc=8),
                     event(6, "plugin_report", claim="completed", evidence="return1"),
                     event(6, "verify", result=4, attempt=3, operation="first", issuer="other",
                           evidence="second", outcome="verified")):
            with self.assertRaises(ContractError):
                seal([chain(), [tail]], 8, seal([chain()], 5))
        with self.assertRaises(ContractError):
            seal([[event(1, "install")], [event(2, "attempt", grant=1, operation="no")]], 2)

    def test_empty_history_binds_all_identities_and_has_no_plaintext_proof(self):
        empty = seal([[]], 0)
        self.assertIsNone(read([[]], 0, empty)["current"])
        for key in BINDING:
            with self.assertRaises(ContractError):
                read([[]], 0, empty, binding=dict(BINDING, **{key: "elsewhere"}))
        full = seal([chain()], 5, empty)
        for text in ("return1", "effect1", "first", *BINDING.values()):
            self.assertNotIn(text.encode(), full)
        self.assertLessEqual(len(full), 512)

    def test_canonical_checkpoint_and_exact_integer_positions(self):
        raw = seal([chain()], 5)
        for data in (raw + b" ", b"{}", b"[]", b"null", b"{", b" " * 513,
                     json.dumps(dict(json.loads(raw), through=[5.0])).encode(),
                     json.dumps(dict(json.loads(raw), extra=True)).encode()):
            with self.assertRaises(ContractError):
                seal([chain()], 5, data)
        for through in (5, (5,), [5.0], [True], [6], [4], [], [5, 0]):
            with self.assertRaises(ContractError):
                SelfHistory(**BINDING).checkpoint([chain()], through=through, now_utc=5,
                                                  previous=None, expected_sha256=None)

    def test_old_read_cutoff_must_cover_last_old_row_even_if_the_pin_matches(self):
        raw = seal([chain()], 5).replace(b'"as_of_utc":5', b'"as_of_utc":4')
        self.assertEqual(json.loads(raw)["as_of_utc"], 4)
        with self.assertRaises(ContractError):
            seal([chain()], 6, raw)

    def test_omitting_a_predecessor_is_not_an_update_and_replaying_a_hidden_row_is_detected(self):
        pages = [chain() + [event(6, "withdraw", source=4)]]
        raw = seal(pages, 6)
        with self.assertRaises(ContractError):
            SelfHistory(**BINDING).checkpoint(pages, through=[6], now_utc=6,
                                              previous=None, expected_sha256=pin(raw))
        pages[0][3]["evidence"] = "other"
        self.assertFalse(SelfModel(**BINDING).project(pages[0], through=6, now_utc=6)["experiences"])
        with self.assertRaises(ContractError):
            seal(pages, 7, raw)
        with self.assertRaises(ContractError):
            read(pages, 6, raw)

    def test_late_extension_on_a_sealed_page_never_reorders_newer_withdrawals(self):
        pages = [chain()[:3], chain()[3:]]
        raw = seal(pages, 5)
        pages[1].append(event(6, "withdraw", source=4))
        pages.append([event(7, "plugin_report", evidence="other", claim="completed")])
        new = seal(pages, 7, raw)
        self.assertFalse(read(pages, 7, new)["experiences"])
        # The second page is now sealed. The last row may not move into the next page.
        pages[-1].insert(0, pages[1].pop())
        with self.assertRaises(ContractError):
            seal(pages, 8, new)

    def test_rollover_limits_and_global_sequence(self):
        def generation(base, count=256):
            return [event(i, "inference", evidence=f"claim{i}", claim="failed")
                    for i in range(base+1, base+count+1)]
        pages = [generation(i*256) for i in range(4)]
        full = seal(pages, 1024)
        self.assertEqual(len(read(pages, 1024, full)["unverified"]), 1024)
        for bad in (pages+[generation(1024, 1)], [generation(0, 257)], [],
                    [generation(0), generation(0, 1)], [generation(0), []]):
            with self.assertRaises(ContractError):
                seal(bad, 1025)

    def test_consumer_cannot_modify_verified_history(self):
        pages = [deepcopy(chain())]
        raw = seal(pages, 5)
        view = read(pages, 5, raw)
        pages[0][-1]["evidence"] = "mutated"
        self.assertEqual(view["experiences"][0]["evidence"], "effect1")
        with self.assertRaises(TypeError):
            view["operations"]["first"]["state"] = "failed"
        with self.assertRaises(ContractError):
            read(pages, 5, raw)
