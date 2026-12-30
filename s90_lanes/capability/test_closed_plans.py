"""The optional planner must select the same handles, links, and order."""
from itertools import permutations
from unittest import TestCase
from unittest.mock import patch

from . import api
from .api import Capability, CapabilityManager, Manifest
from .runtime import Principal, Target, ToolRuntime
from .test_contract import LOCAL, REMOTE, WRITER, UPGRADE
from .test_planner import exhaustive, fixtures


def install(*manifests, closed=True):
    manager = CapabilityManager(manifests, closed_plans=closed)
    for manifest in manifests:
        manager.install(manifest.provider, manifest)
    return manager


def provider(name, outputs, needs=()):
    return Manifest(name, 1, (Capability('op_' + name, 'lookup', (), outputs, needs),))


class ClosedPlans(TestCase):
    def test_forced_closure_skips_subset_enumeration(self):
        specs = tuple(provider(f'p{i}', (f'y{i}',), (f'y{i+1}',) if i < 9 else ())
                      for i in range(10))
        manager = install(*specs)
        handles = manager.discover()
        bindings = {item: {} for item in handles}
        with patch.object(api, 'combinations', side_effect=AssertionError('subset sweep')):
            plan = manager.preview(('y0',), bindings)
        self.assertEqual(len(plan.steps), 10, "missing transitive steps")
        self.assertEqual(plan.steps, handles[::-1])
        self.assertEqual(len(plan.links), 9)
        self.assertEqual(manager.simulate(plan, bindings)[9].upstream, (('y1', 8),))

    def test_tied_plans_are_ordered_by_entire_closed_set(self):
        # The later goal producer uses the earlier upstream handle.
        manager = install(provider('a', ('left',)), provider('b', ('right',)),
                          provider('c', ('end',), ('right',)), provider('d', ('end',), ('left',)))
        a, b, c, d = manager.discover()
        for order in permutations((a, b, c, d)):
            plan = manager.preview(('end',), {item: {} for item in order})
            self.assertEqual(plan.steps, (a, d))
            self.assertEqual(plan.links, (api.Link(a, 'left', d),))

    def test_sharing_beats_locally_shortest_routes(self):
        manager = install(provider('a', ('left',)), provider('b', ('right',)),
                          provider('c', ('x',), ('left',)), provider('d', ('y',), ('right',)),
                          provider('e', ('both',)), provider('f', ('x',), ('both',)),
                          provider('g', ('y',), ('both',)))
        handles = manager.discover()
        plan = manager.preview(('y', 'x'), {h: {} for h in handles})
        self.assertEqual(plan.steps, handles[4:])
        self.assertEqual(tuple(link.producer for link in plan.links), (handles[4],) * 2)

    def test_reachable_but_ambiguous_upstream_cannot_be_used_indirectly(self):
        manager = install(provider('a', ('seed',)), provider('b', ('seed',)),
                          provider('c', ('x',), ('seed',)), provider('d', ('y',), ('x',)),
                          provider('e', ('z',)))
        a, b, c, d, e = manager.discover()
        fields = {item: {} for item in manager.discover()}
        with self.assertRaisesRegex(ValueError, 'ambiguous dependency'):
            manager.preview(('y',), fields)
        self.assertEqual(manager.preview(('z',), fields).steps, (e,))
        for source in a, b:
            plan = manager.preview(('y',), fields, sources={(c, 'seed'): source})
            self.assertEqual(plan.steps, (source, c, d))
        with self.assertRaisesRegex(ValueError, 'invalid source binding'):
            manager.preview(('z',), fields, sources={(c, 'seed'): d})
        with self.assertRaisesRegex(ValueError, 'unreachable goals'):
            manager.preview(('y', 'missing'), fields)

    def test_240_graphs_against_sequence_oracle(self):
        for i, (_, old, goals, pins) in enumerate(fixtures()):
            spec = Manifest('case', 1, tuple(h.capability for h in old))
            manager = install(spec)
            handles = manager.discover()
            index = dict(zip(old, handles, strict=True))
            routes = {(index[h], field): index[source] for (h, field), source in pins.items()}
            expected = exhaustive(handles, goals, routes)
            fields = {h: {} for h in reversed(handles)}
            with self.subTest(i=i):
                if isinstance(expected, str):
                    with self.assertRaisesRegex(ValueError, expected):
                        manager.preview(goals, fields, sources=routes)
                else:
                    actual = manager.preview(goals, fields, sources=routes)
                    self.assertEqual((len(actual.steps), sorted(h.capability.name for h in actual.steps)),
                                     expected)
                    for link in actual.links:
                        self.assertLess(actual.steps.index(link.producer), actual.steps.index(link.consumer))
                        self.assertIs(link.producer, routes.get((link.consumer, link.output), link.producer))

    def test_required_and_optional_steps_restore_graph_insertion_order(self):
        manager = install(provider('a', ('first',)), provider('b', ('second',)),
                          provider('c', ('unique',), ('second',)), provider('d', ('left',), ('first',)),
                          provider('e', ('left',), ('first',)))
        a, b, c, d, e = manager.discover()
        inputs = {h: {} for h in (e, c, a, d, b)}
        plan = manager.preview(('unique', 'left'), inputs)
        self.assertEqual(plan.steps, (a, b, d, c))
        self.assertEqual(plan.links, (api.Link(a, 'first', d), api.Link(b, 'second', c)))

    def test_dense_overlap_stops_at_first_minimum(self):
        outputs = tuple(f'v{i}' for i in range(10))
        manager = install(*(provider(f'p{i}', outputs[:i] + outputs[i+1:]) for i in range(10)))
        handles = manager.discover()
        with patch.object(api, 'combinations', wraps=api.combinations) as search:
            plan = manager.preview(outputs, {h: {} for h in handles})
        self.assertEqual(plan.steps, handles[:2])
        self.assertEqual([c.args[1] for c in search.call_args_list], [1, 2])

    def test_direct_hit_checks_unused_bindings_and_duplicate_names(self):
        duplicate = Manifest('another', 1, LOCAL.capabilities)
        manager = install(LOCAL, REMOTE, duplicate)
        copy, local, remote = manager.discover()
        with self.assertRaisesRegex(ValueError, 'input mismatch'):
            manager.preview(('local_note',), {local: {'topic': 'one'}, remote: {}})
        with self.assertRaisesRegex(ValueError, 'ambiguous capability'):
            manager.preview(('local_note',), {local: {'topic': 'one'}, copy: {'topic': 'two'}})

    def test_explicit_mode_and_default_rollback(self):
        for value in (None, 0, 1, 'yes'):
            with self.assertRaises(ValueError):
                CapabilityManager(closed_plans=value)
        manager = CapabilityManager((LOCAL,))
        local, = manager.install('local', LOCAL)
        with patch.object(api, 'combinations', wraps=api.combinations) as search:
            manager.preview(('facts',), {local: {'topic': 'test'}})
            self.assertTrue(search.called)


class ClosedRuntime(TestCase):
    def start_session(self):
        self.manager = CapabilityManager((LOCAL, REMOTE, WRITER, UPGRADE), closed_plans=True)
        self.local, self.remote, self.writer = [
            self.manager.install(spec.provider, spec)[0] for spec in (LOCAL, REMOTE, WRITER)]
        self.user = Principal('a', 'room')
        self.target = Target('room', 'doc', 1)
        self.runtime = ToolRuntime(self.manager)
        self.runtime.publish(self.target)
        self.grant = self.runtime.grant(self.user, self.target, self.manager.discover())
        self.fields = {self.local: {'topic': 'left'}, self.remote: {'topic': 'right'},
                       self.writer: {'brief': True}}

    def preview(self, producer):
        return self.runtime.preview(self.user, self.grant, 'draw', ('card',), self.fields,
                                    sources={(self.writer, 'facts'): producer})

    def test_plan_is_not_consent_and_retries_do_not_dispatch_twice(self):
        self.start_session()
        ticket = self.preview(self.remote)
        self.assertEqual(ticket.plan.steps, (self.remote, self.writer))
        with self.assertRaisesRegex(ValueError, 'operation conflict'):
            self.preview(self.local)
        selected = {step: self.fields[step] for step in ticket.plan.steps}
        with self.assertRaisesRegex(ValueError, 'invalid binding scope'):
            self.runtime.confirm(self.user, ticket, self.fields)
        with patch.object(api, '_mock_call', wraps=api._mock_call) as sink:
            with self.assertRaises(ValueError):
                self.runtime.simulate(self.user, ticket, selected)
            with self.assertRaises(ValueError):
                self.runtime.confirm(Principal('b', 'room'), ticket, selected)
            sink.assert_not_called()
            approval = self.runtime.confirm(self.user, ticket, selected)
            receipt = self.runtime.simulate(self.user, approval, selected)
            self.assertIs(self.runtime.simulate(self.user, approval, selected), receipt)
            self.assertEqual(receipt.attempted, 2)
            self.assertFalse(receipt.executed)
            self.assertEqual([c.args[1] for c in sink.call_args_list],
                             [{'topic': 'right'}, {'brief': True}])

    def test_withdrawal_upgrade_unload_and_target_change_stop_dispatch(self):
        for change in ('revoke', 'upgrade', 'uninstall', 'target', 'grant'):
            with self.subTest(change=change), patch.object(api, '_mock_call') as sink:
                self.start_session()
                ticket = self.preview(self.local)
                selected = {step: self.fields[step] for step in ticket.plan.steps}
                approval = self.runtime.confirm(self.user, ticket, selected)
                if change == 'revoke':
                    self.manager.revoke(LOCAL)
                elif change == 'upgrade':
                    self.manager.install('local', UPGRADE)
                elif change == 'uninstall':
                    self.manager.uninstall(self.local)
                    self.manager.install('local', LOCAL)
                elif change == 'target':
                    self.runtime.publish(Target('room', 'doc', 2))
                else:
                    self.runtime.revoke(self.grant)
                with self.assertRaises(ValueError):
                    self.runtime.simulate(self.user, approval, selected)
                sink.assert_not_called()
