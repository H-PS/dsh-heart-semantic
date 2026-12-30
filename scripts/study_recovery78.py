"""Isolated continuity experiment. No ReportSession, host storage or inference."""

from hashlib import sha256
from itertools import product
import json
from math import ceil
from pathlib import Path
import platform
from resource import RUSAGE_SELF, getrusage
from time import perf_counter_ns, process_time_ns
from typing import NamedTuple


WINDOW = 50
MAX_TAIL = 4
MAX_SNAPSHOT = 24 * 1024
CONTEXT = ('kite-workshop', 'maker', 'sticky/1')


class Message(NamedTuple):
    seq: int
    key: str
    version: int
    speaker: str
    text: str
    permitted: bool = True
    reply: tuple[str, int] | None = None


class HostPin(NamedTuple):
    """One current, atomic record held separately from the snapshot and log."""

    context: tuple[str, str, str]
    cut: int
    binding: bytes


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), sort_keys=True).encode()


def state_digest(blob):
    return sha256(b'recovery78/state/1\0' + blob).digest()


def prefix_digest(rows):
    return sha256(b'recovery78/messages/1\0' + encode(rows)).digest()


def tail_digest(rows):
    return sha256(b'recovery78/tail/1\0' + encode(rows)).digest()


def binding(context, cut, blob, prefix, tail):
    """Store a single commitment so separate host fields cannot come from different cuts."""
    return sha256(b'recovery78/binding/2\0' + encode((context, cut)) + state_digest(blob)
                  + prefix_digest(prefix) + tail_digest(tail)).digest()


def bounded_text(value, limit=32):
    return type(value) is str and 0 < len(value) <= limit and len(value.encode()) <= limit


def versioned(key, version):
    return bounded_text(key) and type(version) is int and 1 <= version <= WINDOW


def validate(rows, start=0, *, current=False):
    if (type(rows) is not tuple or type(start) is not int or start < 0
            or not 1 <= start + len(rows) <= WINDOW):
        raise ValueError('window')
    previous = start
    for row in rows:
        if (type(row) is not Message or type(row.seq) is not int
                or not previous < row.seq <= WINDOW or (not current and row.seq != previous + 1)
                or not versioned(row.key, row.version) or row.version > row.seq
                or not bounded_text(row.speaker)
                or not bounded_text(row.text, 256) or type(row.permitted) is not bool):
            raise ValueError('message')
        if row.reply is not None and not (
                type(row.reply) is tuple and len(row.reply) == 2 and versioned(*row.reply)):
            raise ValueError('reply')
        previous = row.seq


def observe(state, row):
    """A denial anywhere in this ID's lineage survives later edits."""
    version, speaker, permitted = state.get(row.key, (0, row.speaker, True))
    if row.version != version + 1 or row.speaker != speaker:
        raise ValueError('discontinuity')
    if row.reply is not None:
        target, revision = row.reply
        if target == row.key or target not in state or revision != state[target][0]:
            raise ValueError('unseen reply')
    state[row.key] = [row.version, speaker, permitted and row.permitted]


def _fold(rows):
    state = {}
    for row in rows:
        observe(state, row)
    return state


def replay(rows):
    validate(rows)
    return _fold(rows)


def log_binding(context, rows):
    """The trusted writer has already accepted the complete ordered log."""
    return sha256(b'recovery78/log/1\0' + encode((context, rows))).digest()


def pinned_replay(expected, rows, context=CONTEXT):
    """Restore a full log with the same external trust assumption as recover()."""
    if type(expected) is not bytes or len(expected) != 32 or not valid_context(context):
        raise ValueError('log descriptor')
    validate(rows)
    if log_binding(context, rows) != expected:
        raise ValueError('log binding')
    return _fold(rows)


def current_view(rows):
    """Upstream projection; older versions never reach the current-only arms."""
    latest = {row.key: row for row in rows}
    return tuple(sorted(latest.values(), key=lambda row: row.seq))


def latest_only(rows):
    validate(rows, current=True)
    state = {row.key: [row.version, row.speaker, row.permitted] for row in rows}
    if len(state) != len(rows):
        raise ValueError('duplicate current key')
    # A later edit can legitimately hide the version that received a reply.
    # Reject impossible links, without pretending to have seen older versions.
    latest = {row.key: row for row in rows}
    accounted = 0
    for row in rows:
        accounted += row.version
        if accounted > row.seq:
            raise ValueError('impossible version count')
        if row.reply is not None:
            target, version = row.reply
            parent = latest.get(target)
            if (target == row.key or parent is None or version >= row.seq
                    or (parent.seq < row.seq and parent.version != version)
                    or (parent.seq > row.seq and (version > row.seq - accounted
                        or not 1 <= parent.version - version <= parent.seq - row.seq))):
                raise ValueError('impossible current reply')
    if accounted != rows[-1].seq:
        raise ValueError('incomplete current view')
    return state


def cold(rows):
    """Current-only control: abstain on revisions, never mint a host pin."""
    state = latest_only(rows)
    if rows[-1].seq != len(rows) or any(row.version != 1 for row in rows):
        return None
    return state


def reference(rows):
    """Declarative label for generated valid histories, independent of replay."""
    denied = {row.key for row in rows if not row.permitted}
    return {row.key: [row.version, row.speaker, row.key not in denied] for row in rows}


def valid_context(context):
    return type(context) is tuple and len(context) == 3 and all(map(bounded_text, context))


def capture(prefix, context=CONTEXT, *, tail=()):
    """Simulate a trusted writer pinning a checkpoint and subsequent deliveries."""
    if not valid_context(context):
        raise ValueError('host context')
    if type(tail) is not tuple or len(tail) > MAX_TAIL:
        raise ValueError('tail')
    state = replay(prefix)
    blob = encode(state)
    if len(blob) > MAX_SNAPSHOT:
        raise ValueError('snapshot')
    validate(tail, len(prefix))
    for row in tail:
        observe(state, row)
    cut = len(prefix)
    return HostPin(context, cut, binding(context, cut, blob, prefix, tail)), blob


def recover(pin, blob, prefix, tail, context=CONTEXT):
    """Only the current host record is trusted. A mismatch releases no state."""
    if (type(pin) is not HostPin or not valid_context(context)
            or not valid_context(pin.context) or pin.context != context):
        raise ValueError('host context')
    if (type(prefix) is not tuple or type(pin.cut) is not int
            or len(prefix) != pin.cut or not 1 <= pin.cut <= WINDOW):
        raise ValueError('cut')
    if type(pin.binding) is not bytes or len(pin.binding) != 32:
        raise ValueError('host digest')
    if type(tail) is not tuple or len(tail) > MAX_TAIL:
        raise ValueError('tail')
    if type(blob) is not bytes or len(blob) > MAX_SNAPSHOT:
        raise ValueError('snapshot')
    validate(prefix)
    validate(tail, pin.cut)
    if binding(context, pin.cut, blob, prefix, tail) != pin.binding:
        raise ValueError('checkpoint binding')
    try:
        state = json.loads(blob)
    except RecursionError as exc:
        raise ValueError('snapshot depth') from exc
    if type(state) is not dict or not state or len(state) > pin.cut:
        raise ValueError('state')
    for key, entry in state.items():
        if (type(entry) is not list or len(entry) != 3 or not versioned(key, entry[0])
                or not bounded_text(entry[1]) or type(entry[2]) is not bool):
            raise ValueError('state entry')
    if sum(entry[0] for entry in state.values()) != pin.cut or encode(state) != blob:
        raise ValueError('snapshot format')
    for row in tail:
        observe(state, row)
    return state


def cases():
    """Paired traces differ only in the first version's contextual permission."""
    for name, total, cut, edits in (
            ('plain', 3, 2, ()), ('saved', 4, 3, (3,)), ('after', 6, 2, (4, 6)),
            ('at-cut', 5, 5, (2, 5)), ('mixed20', 20, 18, (9, 20)),
            ('mixed50', 50, 46, (32, 47, 50))):
        for allowed in (True, False):
            rows = []
            version = 0
            for seq in range(1, total + 1):
                if seq == 1 or seq in edits:
                    version += 1
                    rows.append(Message(seq, 'kite', version, 'maker', f'🪁第{version}次调尾翼',
                                        allowed if seq == 1 else True))
                else:
                    rows.append(Message(seq, f'wind-{seq}', 1, 'helper', '风向转东北',
                                        reply=('kite', version)))
            yield name, allowed, tuple(rows[:cut]), tuple(rows[cut:])


def arms(prefix, tail):
    rows = prefix + tail
    view = current_view(rows)
    pin, blob = capture(prefix, tail=tail)
    expected = log_binding(CONTEXT, rows)
    return {
        'latest': lambda: latest_only(view),
        'cold': lambda: cold(view),
        'replay': lambda: replay(rows),
        'pinned_replay': lambda: pinned_replay(expected, rows),
        'recover': lambda: recover(pin, blob, prefix, tail),
        'capture': lambda: capture(prefix, tail=tail),
    }


def compare():
    scores = {arm: dict(kept=0, false_release=0, unknown=0, exact=0)
              for arm in ('latest', 'cold', 'replay', 'pinned_replay', 'recover')}
    checks = matches = prefix_rows = tail_rows = 0
    sizes = []
    for _, allowed, prefix, tail in cases():
        prefix_rows += len(prefix)
        tail_rows += len(tail)
        for stop in range(len(tail) + 1):
            suffix = tail[:stop]
            pin, blob = capture(prefix, tail=suffix)
            expected = reference(prefix + suffix)
            actual = recover(pin, blob, prefix, suffix)
            checks += 1
            log = prefix + suffix
            restored = pinned_replay(log_binding(CONTEXT, log), log)
            matches += actual == expected == replay(log) == restored
        sizes.append(len(blob))
        jobs = arms(prefix, tail)
        for arm, score in scores.items():
            state = jobs[arm]()
            score['exact'] += state == expected
            score['unknown'] += state is None
            if state is not None and state['kite'][2]:
                score['kept' if allowed else 'false_release'] += 1
    return dict(scores=scores, traces=len(sizes), checks=checks, matches=matches,
                snapshot_bytes=[min(sizes), max(sizes)], prefix_rows=prefix_rows, tail_rows=tail_rows)


def exhaust():
    """Every order of two IDs and every permission bit over five deliveries."""
    traces = checks = matches = 0
    for choices in product(product(('kite', 'wind'), (True, False)), repeat=5):
        traces += 1
        versions = dict(kite=0, wind=0)
        rows = []
        for seq, (key, allowed) in enumerate(choices, start=1):
            versions[key] += 1
            rows.append(Message(seq, key, versions[key], key + '-owner', '🪁', allowed))
        rows = tuple(rows)
        gold = reference(rows)
        full = replay(rows)
        checked = pinned_replay(log_binding(CONTEXT, rows), rows)
        for cut in range(1, len(rows) + 1):
            prefix, tail = rows[:cut], rows[cut:]
            pin, blob = capture(prefix, tail=tail)
            checks += 1
            matches += recover(pin, blob, prefix, tail) == gold == full == checked
    return dict(traces=traces, checks=checks, matches=matches)


def ablations():
    """Compare individual binding checks on structurally valid alternatives."""
    saved = {allowed: (prefix, tail) for name, allowed, prefix, tail in cases() if name == 'saved'}
    clean, tail = saved[True]
    changed, _ = saved[False]
    pin, blob = capture(clean, tail=tail)
    _, different = capture(changed, tail=tail)
    first, peer, edit = clean
    last, = tail
    faults = {
        'other_snapshot': (different, clean, tail),
        'old_permission': (blob, changed, tail),
        'old_text': (blob, (first._replace(text='🪁备选尾翼'), peer, edit), tail),
        'peer_reply': (blob, (first, peer._replace(reply=None), edit), tail),
        'current_text': (blob, (first, peer, edit._replace(text='🪁最终尾翼')), tail),
        'tail_text': (blob, clean, (last._replace(text='风停了'),)),
        'tail_permission': (blob, clean, (last._replace(permitted=False),)),
        'tail_drop': (blob, clean, ()),
    }
    accepted = {arm: [] for arm in ('prefix_only', 'state_only', 'state_latest', 'state_prefix', 'all')}
    for name, (candidate, rows, suffix) in faults.items():
        replay(rows + suffix)
        prefix_ok = prefix_digest(rows) == prefix_digest(clean)
        if prefix_ok:
            accepted['prefix_only'].append(name)
        if state_digest(candidate) == state_digest(blob):
            accepted['state_only'].append(name)
            if current_view(rows) == current_view(clean):
                accepted['state_latest'].append(name)
            if prefix_ok:
                accepted['state_prefix'].append(name)
        try:
            recover(pin, candidate, rows, suffix)
        except ValueError:
            continue
        accepted['all'].append(name)
    return dict(faults=len(faults), accepted=accepted)


def timing(samples):
    ordered = sorted(samples)
    return dict(us=[round(ordered[ceil(len(ordered) * quantile / 100) - 1] / 1000, 3)
                    for quantile in (50, 95, 99)],
                per_second=round(len(samples) * 1e9 / sum(samples), 1))


def benchmark(rounds=200):
    if type(rounds) is not int or rounds < 1:
        raise ValueError('rounds')
    jobs = [(len(prefix) + len(tail), arms(prefix, tail)) for _, _, prefix, tail in cases()]
    order = list(jobs[0][1])
    samples = {arm: [] for arm in order}
    for _, group in jobs:
        for run in group.values():
            run()
    for iteration in range(rounds):
        for index, (length, group) in enumerate(jobs):
            offset = (iteration + index) % len(order)
            for arm in order[offset:] + order[:offset]:
                start_wall = perf_counter_ns()
                start_cpu = process_time_ns()
                group[arm]()
                elapsed = process_time_ns() - start_cpu, perf_counter_ns() - start_wall
                samples[arm].append((length, *elapsed))

    def summary(values):
        _, cpu, wall = zip(*values)
        return dict(calls=len(cpu), cpu=timing(cpu), wall=timing(wall))

    return {arm: dict(**summary(values), by_length={
                str(size): summary([sample for sample in values if sample[0] == size])
                for size in sorted(set(length for length, _ in jobs))})
            for arm, values in samples.items()}


def peak_kib():
    # ru_maxrss may include a larger parent image at exec time on Linux.
    if platform.system() == 'Linux':
        try:
            for line in Path('/proc/self/status').read_text().splitlines():
                if line.startswith('VmHWM:'):
                    return int(line.split()[1])
        except OSError:
            pass
    value = getrusage(RUSAGE_SELF).ru_maxrss
    return value // 1024 if platform.system() == 'Darwin' else value


def run():
    return dict(python=platform.python_version(), system=platform.system(),
                script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                cases_sha256=sha256(encode(tuple(cases()))).hexdigest(),
                comparison=compare(), exhaustive=exhaust(), ablations=ablations(),
                benchmark=benchmark(), generated=0, peak_rss_kib=peak_kib())


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
