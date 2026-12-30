from unittest import TestCase
from unittest.mock import Mock

from s90_integrated.schema import ContractError
from s90_lanes.self_origin import Origins, OriginHistory
from s90_lanes.test_self_history import pin, read, seal
from scripts.replay_self96 import BINDING, chain, event


def origins(rows, checkpoint, *, alias=None, roots=None):
    aliases, sources = alias or {}, roots or {}
    names = {BINDING[k] for k in ("provider", "agent", "audience")}
    names.update(r["issuer"] for r in rows if "issuer" in r)
    principals = tuple((n, aliases.get(n, n)) for n in sorted(names))
    evidence = [r["evidence"] for r in rows if "evidence" in r]
    return Origins(pin(checkpoint), 1, principals, tuple((e, sources.get(e, (e,))) for e in evidence))


def project(rows, **kwargs):
    pages, now = [rows], rows[-1]["at_utc"]
    raw = seal(pages, now)
    stamp = origins(rows, raw, **kwargs)
    return OriginHistory(**BINDING).project(pages, through=[len(rows)], now_utc=now,
                                            checkpoint=raw, latest=lambda: stamp)


class OriginTests(TestCase):
    def test_independent(self):
        rows = chain()
        self.assertEqual(project(rows), read([rows], 5, seal([rows], 5)))

    def test_executor_alias(self):
        with self.assertRaises(ContractError):
            project(chain(), alias={"observer": "runtime"})

    def test_derived_return_is_not_an_observation(self):
        with self.assertRaises(ContractError):
            project(chain(), roots={"effect1": ("copy", "return1")})

    def test_unknown_can_be_resolved_with_an_independent_observation(self):
        rows = chain()
        rows[-1].update(outcome="unknown")
        rows.append(dict(rows[-1], seq=6, at_utc=6, outcome="verified", evidence="second"))
        self.assertEqual(project(rows), read([rows], 6, seal([rows], 6)))

    def test_all_reserved_roles_including_alias_of_agent(self):
        for name in ("observer", "runtime"):
            for role in ("provider", "agent", "audience"):
                with self.subTest(name=name, role=role), self.assertRaises(ContractError):
                    project(chain(), alias={name: BINDING[role]})

    def test_an_alias_cannot_vote_again(self):
        rows = chain()
        rows[-1].update(outcome="unknown")
        rows.append(dict(rows[-1], seq=6, at_utc=6, issuer="alias", evidence="second"))
        self.assertEqual(project(rows), read([rows], 6, seal([rows], 6)))
        self.assertEqual(project(rows)["experiences"], [])
        self.assertEqual(project(rows)["operations"]["first"]["state"], "unknown")
        with self.assertRaises(ContractError):
            project(rows, alias={"alias": "observer"})

    def test_inference_and_report_cannot_supply_the_effect(self):
        for kind in ("inference", "plugin_report"):
            rows = chain() + [event(6, kind, evidence="note", claim="completed")]
            with self.subTest(kind=kind), self.assertRaises(ContractError):
                project(rows, roots={"effect1": ("shared", "a"), "note": ("b", "shared")})

    def test_change_while_reading_even_when_checkpoint_matches(self):
        rows = chain()
        raw = seal([rows], 5)
        stamp = origins(rows, raw)
        for new in (stamp._replace(edition=2), origins(rows, raw, alias={"observer": "other"}),
                    origins(rows, raw, roots={"effect1": ("new",)})):
            latest = Mock(side_effect=[stamp, new])
            with self.assertRaises(ContractError):
                OriginHistory(**BINDING).project([rows], through=[5], now_utc=5,
                                                 checkpoint=raw, latest=latest)
            self.assertEqual(latest.call_count, 2)

    def test_alias_does_not_merge_agent_with_audience_even_on_empty_page(self):
        raw = seal([[]], 1)
        stamp = origins([], raw, alias={BINDING["agent"]: BINDING["audience"]})
        with self.assertRaises(ContractError):
            OriginHistory(**BINDING).project([[]], through=[0], now_utc=1, checkpoint=raw,
                                             latest=lambda: stamp)

    def test_read_both_complete_tables_under_same_edition(self):
        rows = chain()
        raw = seal([rows], 5)
        stamp = origins(rows, raw)
        actors, obs = stamp.principals, stamp.observations
        corruptions = [
            None, tuple(stamp), stamp._replace(edition=True), stamp._replace(edition=0),
            stamp._replace(digest=pin(b"wrong")),
            *(stamp._replace(principals=t) for t in (
                actors[:-1], actors * 2, actors + (("other", "x"),), list(actors),
                (("runtime",),), ((None, "x"),), (("runtime", "  "),))),
            *(stamp._replace(observations=t) for t in (
                obs[:-1], obs * 2, obs + (("other", ("x",)),), list(obs))),
            *(stamp._replace(observations=(obs[0], ("effect1", roots))) for roots in (
                [], (), "root", ("",), ("a", "a"), (True,), tuple(map(str, range(17))))),
        ]
        for index, bad in enumerate(corruptions):
            for position in range(2):
                calls = [stamp, stamp]
                calls[position] = bad
                with self.subTest(index=index, position=position), self.assertRaises(ContractError):
                    OriginHistory(**BINDING).project([rows], through=[5], now_utc=5,
                                                     checkpoint=raw, latest=Mock(side_effect=calls))

    def test_no_reuse_of_effect_across_operations(self):
        rows = chain() + [event(6, "attempt", grant=2, operation="two"),
                          dict(chain()[3], seq=7, at_utc=7, attempt=6, operation="two",
                               evidence="return2"),
                          dict(chain()[4], seq=8, at_utc=8, attempt=6, operation="two",
                               evidence="effect2", result=7)]
        self.assertEqual(len(project(rows)["experiences"]), 2)
        with self.assertRaises(ContractError):
            project(rows, roots={"effect2": ("effect1",)})

    def test_independent_generation_cuts_and_order_insensitive_tables(self):
        from scripts.replay_self96 import cases

        for name, rows, _ in cases():
            for n in range(len(rows) + 1):
                prefix = rows[:n]
                now = prefix[-1]["at_utc"] if n else 0
                for cut in range(1, max(2, n)):
                    pages = [prefix[:cut], prefix[cut:]] if cut < n else [prefix]
                    raw = seal(pages, now)
                    stamp = origins(prefix, raw)
                    reverse = stamp._replace(principals=stamp.principals[::-1],
                                             observations=stamp.observations[::-1])
                    with self.subTest(name=name, n=n, cut=cut):
                        actual = OriginHistory(**BINDING).project(
                            pages, through=list(map(len, pages)), now_utc=now,
                            checkpoint=raw, latest=Mock(side_effect=[stamp, reverse]))
                        self.assertEqual(actual, read(pages, now, raw))

    def test_latest_digest_controls_history_as_well_as_issuer_edition(self):
        rows = chain()
        revoked = rows + [event(6, "withdraw", source=5)]
        raw = seal([rows], 5)
        later = seal([revoked], 6, previous=raw)
        valid = origins(rows, raw)
        stale = origins(revoked, later)
        for sequence in ([stale], [valid, stale]):
            with self.assertRaises(ContractError):
                OriginHistory(**BINDING).project([rows], through=[5], now_utc=5, checkpoint=raw,
                                                 latest=Mock(side_effect=sequence))
        self.assertEqual(project(revoked)["experiences"], [])

    def test_complete_lineage_checked_across_four_full_generations(self):
        rows = chain()
        rows.extend(event(n, "inference", evidence=f"note{n}", claim="completed")
                    for n in range(6, 1025))
        pages = [rows[i:i+256] for i in range(0, len(rows), 256)]
        raw = seal(pages, 1024)
        host = OriginHistory(**BINDING)

        def check(stamp):
            return host.project(pages, through=[256]*4, now_utc=1024, checkpoint=raw, latest=lambda: stamp)

        value = check(origins(rows, raw))
        self.assertEqual(value, read(pages, 1024, raw))
        self.assertEqual(value["permission"], "expired")
        self.assertEqual(len(value["experiences"]), 1)
        self.assertEqual(len(value["unverified"]), 1019)
        with self.assertRaises(ContractError):
            check(origins(rows, raw, roots={"note1024": ("effect1",)}))
