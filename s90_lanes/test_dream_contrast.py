"""A recombination may move only to an observed subject or time of its own polarity."""
from contextlib import closing
from copy import deepcopy
from itertools import permutations
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.dream_contrast import ContrastDreamWorker
from s90_lanes.dream_worker import DreamWorker
from s90_lanes.test_dream_people import event, obtain


def background(cls=ContrastDreamWorker, **options):
    return closing(cls(scope="private", actor="owner", clock=lambda: 400, **options))


def pair():
    return [event("a", "甲", 300), event("b", "甲", 300)]


class ContrastTests(TestCase):
    def test_same_person_uses_second_time_and_keeps_the_original_pair(self):
        rows = [event("a", "甲", 300), event("b", "甲", 200), event("c", "乙", 100)]
        with background(DreamWorker) as parent, background() as worker:
            baseline = obtain(parent, 1, rows)
            result = obtain(worker, 1, rows)
        self.assertEqual(baseline["recombination"]["at_utc"], 300)
        self.assertEqual(result["recombination"]["at_utc"], 200)
        self.assertEqual(result.keys(), baseline.keys())
        self.assertEqual({k for k in result if result[k] != baseline[k]}, {"recombination"})
        self.assertEqual(result["recombination"]["sources"], [["a", 1], ["b", 1]])
        self.assertNotEqual(result["recombination"]["id"], baseline["recombination"]["id"])

    def test_tied_pair_uses_newest_compatible_witness_in_id_order(self):
        rows = pair() + [event("d", "丙", 200), dict(event("c", "乙", 200), predicate="弹琴")]
        saved = deepcopy(rows)
        with background() as worker:
            for rev, order in enumerate(permutations(rows), 1):
                items = obtain(worker, rev, list(order))
                if rev == 1:
                    initial = items
                self.assertEqual(initial, items)
                self.assertEqual(items["association"]["sources"], [["a", 1], ["b", 1]])
                changed = items["recombination"]
                self.assertEqual(changed["sources"], [["a", 1], ["c", 1]])
                self.assertEqual((changed["subject"], changed["at_utc"]), ("乙", 300))
                self.assertEqual(changed["predicate"], ["练琴", "弹琴"])
        self.assertEqual(saved, rows)

    def test_no_authorized_contrast_leaves_every_candidate_unchanged(self):
        rows = pair() + [event("negative", "乙", 250, "negated"),
                         dict(event("gone", "乙", 100), state="withdrawn")]
        with background(DreamWorker) as parent, background() as worker:
            self.assertEqual(obtain(worker, 1, rows), obtain(parent, 1, rows))

    def test_preexisting_subject_change_keeps_time_and_identity(self):
        rows = [event("a", "甲", 300), event("b", "乙", 200), event("c", "甲", 100)]
        with background(DreamWorker) as parent, background() as worker:
            self.assertEqual(obtain(worker, 1, rows), obtain(parent, 1, rows))

    def test_changed_support_version_and_removal_rebind_only_dependent_candidates(self):
        third = event("c", "甲", 100)
        with background() as worker:
            old = obtain(worker, 1, pair() + [third])
            new = obtain(worker, 2, pair() + [dict(third, version=2)])
            self.assertEqual({k for k in old if old[k] != new[k]}, {"alternate_time", "recombination"})
            self.assertEqual(new["recombination"]["sources"], [["a", 1], ["c", 2]])
            gone = obtain(worker, 3, pair() + [dict(third, version=3, state="withdrawn")])
            self.assertNotIn("alternate_time", gone)
            self.assertEqual(gone["recombination"]["sources"], [["a", 1], ["b", 1]])
            self.assertEqual(gone["recombination"]["at_utc"], 300)
            with self.assertRaises(ContractError):
                worker.take(revision=2)

    def test_only_live_matching_polarity_is_eligible_even_for_negated_anchor(self):
        rows = [dict(r, polarity="negated") for r in pair()]
        rows += [event("c", "乙", 299), dict(event("d", "丙", 298, "negated"), state="withdrawn"),
                 event("e", "丁", 100, "negated")]
        with background() as worker:
            items = obtain(worker, 1, rows)
        change = items["recombination"]
        self.assertEqual(change["sources"], [["a", 1], ["e", 1]])
        self.assertEqual((change["subject"], change["at_utc"], change["polarity"]), ("丁", 300, "negated"))
        self.assertEqual(items["counterfactual"]["polarity"], "positive")
        self.assertEqual(change["factuality"], "hypothetical")
        self.assertFalse(change["reality_write"] or change["memory_eligible"])

    def test_selector_uses_pair_polarity_even_when_newest_observation_is_unpaired(self):
        rows = [event("z", "乙", 330, "negated")] + pair() + [event("c", "甲", 299)]
        with background() as worker:
            result = obtain(worker, 1, rows)
        self.assertEqual(result["reflection"]["polarity"], "negated")
        self.assertEqual(result["recombination"]["at_utc"], 299)
        self.assertEqual(result["recombination"]["polarity"], "positive")

    def test_all_budgets_are_prefixes_including_empty_and_unpaired(self):
        for rows in ([], pair()[:1], pair() + [event("c", "乙", 100)]):
            with background() as worker:
                full = obtain(worker, 1, rows)
            for limit in range(1, 7):
                with background(limit=limit) as worker:
                    self.assertEqual(list(obtain(worker, 1, rows).items()), list(full.items())[:limit])

    def test_invalid_revision_supersedes_old_result_and_prohibits_fallback(self):
        for edit in (dict(actor="other"), dict(factuality="hypothetical"), dict(at_utc=401),
                     dict(id="b"), dict(version=True)):
            with background() as worker:
                worker.submit(pair(), revision=1, expires_utc=500)
                self.assertTrue(worker.wait(3))
                with self.assertRaises(ContractError):
                    worker.submit(pair() + [dict(event("c", "乙", 100), **edit)], revision=2, expires_utc=500)
                for rev in (1, 2):
                    with self.assertRaises(ContractError):
                        worker.take(revision=rev)

    def test_new_generation_wins_during_selection_and_caller_edits_are_invisible(self):
        from s90_lanes import dream_contrast
        entered, release = Event(), Event()
        selector = dream_contrast._contrast

        def block(events, requests):
            entered.set()
            if not release.wait(3):
                raise TimeoutError("selector blocked")
            return selector(events, requests)

        with background() as worker, patch.object(dream_contrast, "_contrast", block):
            try:
                worker.submit(pair() + [event("c", "乙", 200)], revision=1, expires_utc=500)
                self.assertTrue(entered.wait(3))
                worker.withdraw(revision=2)
                rows = pair() + [event("d", "丙", 100)]
                worker.submit(rows, revision=3, expires_utc=500)
                rows[-1]["subject"] = "丁"
            finally:
                release.set()
            self.assertTrue(worker.wait(3))
            with self.assertRaises(ContractError):
                worker.take(revision=1)
            packet = worker.take(revision=3)
            self.assertEqual(packet["candidates"][3]["subject"], "丙")
            with self.assertRaises(ContractError):
                worker.take(revision=3)

    def test_last_permitted_observation_at_capacity_is_reachable(self):
        rows = [event(f"r{n:03}", "甲", 300) for n in range(127)] + [event("z", "乙", 99)]
        with background() as worker:
            result = obtain(worker, 1, rows)
            self.assertEqual(result["recombination"]["sources"], [["r000", 1], ["z", 1]])
            with self.assertRaises(ContractError):
                worker.submit(rows + [event("x", "丙", 200)], revision=2, expires_utc=500)
