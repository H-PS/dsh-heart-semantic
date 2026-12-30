"""Private simulated panel only. Compare the two ownership checks independently."""
from contextlib import ExitStack
from copy import copy, deepcopy
from itertools import product
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import paired_projection as paired
from scripts.paired_projection import require
from s90_lanes.device.api import Simulator
from s90_lanes.device.recorded import ReceiptJournal, RecordedSimulator
from s90_lanes.device.test_device import ALL, PANEL

MODULE = 'scripts.replay_device_owner'
OUTPUT = paired.REPORTS / 'v3/DEVICE-OWNER-r87.json'
META = dict(parent='949e510d3660', mechanism='DEVICE-OWNER', host='NOT_RUN',
            scope='serialized synthetic panel, no physical device, local SQLite only',
            primary='zero inherited reads, attempts and settlements after interruption',
            timing='in-memory sample through verification and duplicate read',
            generation_calls=0, external_calls=0)
ARMS = ('prior', 'copy_guard', 'process_guard', 'both')
CUTS = ('transfer', 'disconnect', 'stop', 'manual', 'expiry', 'revoke')
MODES = ('copy', 'deepcopy', 'fork')
ACTIONS = ('read', 'attempt', 'settle')


def files():
    return ['s90_lanes/__init__.py', 's90_lanes/device/__init__.py',
            's90_lanes/device/api.py', 's90_lanes/device/recorded.py',
            's90_lanes/device/test_device.py', 's90_lanes/device/test_recorded.py',
            's90_lanes/device/test_process_owner.py', 'scripts/replay_device_owner.py',
            'scripts/test_replay_device_owner.py']


def prepare(book, action):
    sim = Simulator(11) if book is None else RecordedSimulator(book)
    sim.connect(PANEL)
    lease = sim.grant(17, ALL, ttl=5, simulate=True)
    plan = sim.preview(lease, {'power': True})
    before = sim.sample(lease, PANEL, ALL, {'power': False, 'level': 1})
    ticket = sim.confirm(lease, plan, before, **({} if book is None else {'operation': 8}))
    if action == 'settle':
        ticket = sim.simulate(lease, ticket)
    return sim, lease, ticket, PANEL


def interrupt(sim, lease, cut):
    if cut == 'transfer':
        other = sim.transfer(lease, 19)
        require(not other.simulate and other.expires == lease.expires, 'transfer changed rights')
    elif cut == 'disconnect':
        sim.disconnect()
    elif cut == 'stop':
        sim.emergency_stop()
    elif cut == 'manual':
        sim.takeover()
    elif cut == 'expiry':
        sim.advance(5)
    else:
        require(cut == 'revoke', 'unknown cut')
        sim.revoke(lease)


def exercise(data, action):
    sim, lease, ticket, panel = data
    if action == 'attempt':
        require(sim.simulate(lease, ticket).number == 1, 'wrong attempt')
        return
    frame = sim.sample(lease, panel, ALL, {'power': True, 'level': 1})
    if action == 'settle':
        require(sim.verify(lease, ticket, frame).status == 'complete', 'wrong settlement')
    else:
        require(action == 'read' and frame.sequence == 2, 'wrong observation')


def forked(data, action, cut):
    # A one-way barrier ensures the old instance acts strictly after interruption.
    read, write = os.pipe()
    pid = os.fork()
    if not pid:
        try:
            os.close(write)
            if os.read(read, 1) != b'x':
                os._exit(3)
            try:
                exercise(data, action)
            except ValueError as exc:
                os._exit(1 if 'process' in str(exc) else 2)
            os._exit(0)
        finally:
            os._exit(4)
    os.close(read)
    try:
        interrupt(*data[:2], cut)
        os.write(write, b'x')
    finally:
        os.close(write)
        code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
    require(code in (0, 1), 'unexpected child outcome')
    return code == 0


def duplicate(data, mode, action, cut):
    try:
        twin = (copy(data[0]), *data[1:]) if mode == 'copy' else deepcopy(data)
    except TypeError as exc:
        require('simulator' in str(exc), 'unexpected copy failure')
        twin = None
    interrupt(*data[:2], cut)
    if twin is None:
        return False
    exercise(twin, action)
    return True


def trial(book, mode, action, cut):
    data = prepare(book, action)
    accepted = (forked(data, action, cut) if mode == 'fork'
                else duplicate(data, mode, action, cut))
    sim, lease, _, _ = data
    try:
        sim.current_plan(lease)
    except ValueError as exc:
        require('inactive lease' in str(exc), 'unexpected refusal')
    else:
        raise ValueError('owner still accepts interrupted lease')
    require(sim.status['simulated_attempts'] == int(action == 'settle'), 'owner count drift')
    row = book.read(17, 8) if book else None
    return dict(accepted=accepted, receipt=None if row is None else
                [row.status, row.settled, row.proven_steps])


def guard_selection(arm):
    """Ablations leave all ticket, clock and journal checks enabled."""
    require(arm in ARMS, 'unknown arm')
    stack = ExitStack()
    if arm in ('prior', 'process_guard'):
        stack.enter_context(patch.object(Simulator, '__getstate__', object.__getstate__))
    if arm in ('prior', 'copy_guard'):
        stack.enter_context(patch.object(Simulator, '_require_owner', lambda self: None))
    return stack


def keys(smoke):
    if smoke:
        return (('copy', 'read', 'transfer', False),
                ('deepcopy', 'attempt', 'expiry', True),
                ('fork', 'settle', 'stop', True))
    return tuple(product(MODES, ACTIONS, CUTS, (False, True)))


def label(mode, action, cut, recorded):
    return '/'.join((mode, action, cut, 'journal' if recorded else 'memory'))


def validate(rows, smoke):
    # Compare every intervention and exact receipt. A refused read alone does
    # not prove that the child left a pending operation unresolved.
    require(set(rows) == set(ARMS), 'incomplete arm roster')
    cases = keys(smoke)
    for arm, observations in rows.items():
        require(set(observations) == {label(*key) for key in cases}, 'incomplete panel')
        for mode, action, cut, recorded in cases:
            passed = arm == 'prior' or (arm == 'copy_guard' and mode == 'fork') or (
                arm == 'process_guard' and mode != 'fork')
            receipt = None
            if recorded and action == 'settle':
                receipt = ['complete', True, 1] if passed else ['unknown', False, None]
            if recorded and action == 'attempt' and passed:
                receipt = ['unknown', False, None]
            row = observations[label(mode, action, cut, recorded)]
            expected = dict(accepted=passed, receipt=receipt)
            require(paired.encode(row) == paired.encode(expected), 'unexpected interruption result')


def panel(smoke=False, reverse=False):
    rows = {}
    cases = keys(smoke)
    for arm in (ARMS[::-1] if reverse else ARMS):
        observations = rows[arm] = {}
        with guard_selection(arm):
            for key in (cases[::-1] if reverse else cases):
                mode, action, cut, recorded = key
                with TemporaryDirectory() as folder:
                    book = ReceiptJournal.create(Path(folder)/'trial.db', device=11) if recorded else None
                    observations[label(*key)] = trial(book, mode, action, cut)
    validate(rows, smoke)
    return rows


def ordinary():
    sim = Simulator(11)
    sim.connect(PANEL)
    lease = sim.grant(17, ALL, ttl=5, simulate=True)
    plan = sim.preview(lease, {'power': True})
    before = sim.sample(lease, PANEL, ALL, {'power': False, 'level': 1})
    ticket = sim.confirm(lease, plan, before)
    attempt = sim.simulate(lease, ticket)
    after = sim.sample(lease, PANEL, ALL, {'power': True, 'level': 1})
    result = sim.verify(lease, attempt, after)
    repeat = sim.verify(lease, attempt, None)
    sim.revoke(lease)
    return result.status, result.proven_steps, repeat is result, sim.status


def counts(smoke):
    return {arm: 3 if smoke else 480 for arm in ARMS}


def measure(seed, smoke, reverse):
    timing = paired.Timings()
    proof = panel(smoke, reverse)
    expected = ('complete', 1, True, dict(state='ready', phase='idle',
                                         simulated_attempts=1, retained_frames=0))
    for index in range(counts(smoke)['both']):
        offset = (index + seed) % len(ARMS)
        order = ARMS[offset:] + ARMS[:offset]
        for arm in order[::-1] if reverse else order:
            with guard_selection(arm):
                result = timing.measure(arm, ordinary)
            require(paired.encode(result) == paired.encode(expected), 'legitimate session drift')
    return proof, timing.report()


if __name__ == '__main__':
    paired.main(MODULE, META, OUTPUT, files, measure, counts)
