"""Read-only terminal role changes for an ordered, host-verified dyad journal.

The caller attests to the scope, the contiguous sequence from 1 and each
membership update. Message and binding versions are separate namespaces.
Never infer a binding from visible speakers or reuse a previous result.
"""
from dataclasses import dataclass
from time import monotonic

from s90_integrated.schema import ContractError, validate_span, validate_turns
from s90_lanes.crossturn.repairs import speech_edit

from . import api, association, focus, peer73, shadow
from .views import _freeze


@dataclass(frozen=True)
class _Binding:
    version: int
    members: frozenset | None


def _binding(row):
    if row.keys() != {'scope', 'binding_version', 'members'}:
        raise ContractError('unexpected binding fields')
    version, members = row['binding_version'], row['members']
    if type(version) is not int or version < 1:
        raise ContractError('expected a positive binding version')
    if members is not None:
        if type(members) not in (list, tuple) or len(members) != 2:
            raise ContractError('expected two verified members or revocation')
        members = frozenset(map(shadow._identifier, members))
        if len(members) != 2:
            raise ContractError('expected distinct participants')
    return _Binding(version, members)


def _snapshot(deliveries, scope):
    journal = []
    for row in focus._records(deliveries, 1, 256):
        sequence = row.pop('seq', None)
        if (type(sequence) is not int or not 1 <= sequence <= len(journal) + 1
                or row.get('scope') != scope):
            raise ContractError('missing delivery or invalid scope')
        if 'binding_version' in row:
            record = _binding(row)
        else:
            records, _ = focus._journal([row], scope)
            record = records[0]
        if sequence <= len(journal):
            if journal[sequence - 1] != record:
                raise ContractError('conflicting sequence replay')
        else:
            journal.append(record)
    return journal


def _segment(journal, scope, now):
    latest, opened = None, None
    messages, positions, origins = [], {}, {}
    for sequence, record in enumerate(journal, 1):
        if isinstance(record, _Binding):
            if latest is None or record.version > latest.version:
                latest = record
                opened = sequence if record.members else None
            elif record.version == latest.version and record != latest:
                opened = None
            continue
        messages.append(record)
        key = focus._key(record)
        if key in positions:
            continue
        positions[key] = sequence
        origins.setdefault(record['id'], sequence)
        if opened is not None and record['speaker'] not in latest.members:
            opened = None

    active = shadow._window(messages, scope, allow_control=True) if messages else []
    if opened is None or not active or sum(seq > opened for seq in positions.values()) > 50:
        return latest, [], []
    live = {focus._key(row): row for row in active}
    window, indices = {}, []
    for key, sequence in positions.items():
        if sequence < opened:
            continue
        row = live.get(key)
        if (row is None or origins[key[0]] < opened or not row.get('allow_context')
                or row.get('world', 'conversation') != 'conversation' or focus._expiry(row) <= now
                or 'reply_to' in row and row['reply_to'] not in window
                or any(line.lstrip().startswith(('>', '＞')) for line in row['text'].splitlines())):
            window.clear()
            indices.clear()
            continue
        window[key] = row
        indices.append(sequence)
    return latest, list(window.values()), indices


def _branch(window):
    """Return the terminal reply path in original order, after admission.

    A declared parent replaces adjacency, including for ancestors. A skipped
    turn may still correct, retract or reattribute earlier speech. Do not
    jump over such a turn or fall back to a neighbour when a parent is lost.
    """
    positions, parents = {}, {}
    barrier = -1
    for i, row in enumerate(window):
        # A broken path excludes its descendants, not independent siblings.
        # Control evidence remains global even on an excluded path.
        allowed = True
        if 'reply_to' in row:
            parent = positions.get(row['reply_to'])
            allowed = parent is not None and parent >= barrier
        else:
            parent = i - 1 if i - 1 in parents else None
        if allowed:
            positions[focus._key(row)] = i
            parents[i] = parent
        if peer73._blocked(row['text'], ()) or speech_edit([row], 0):
            barrier = i

    path = []
    cursor = len(window) - 1 if len(window) - 1 in parents else None
    while cursor is not None:
        path.append(cursor)
        cursor = parents[cursor]
    return path[::-1]


def _terminal(turns, result):
    def checked(span):
        return validate_span(span, turns) if span is not None else None

    changes = []
    for change in result['diagnostics']['changes']:
        predicate = checked(change['predicate'])
        if predicate[0] != len(turns) - 1:
            continue
        changes.append(dict(predicate=predicate, role=change['role'], reason=change['reason'],
                            before=checked(change['before']), after=checked(change['after']),
                            witnesses=[checked(span) for span in change['witnesses']],
                            status='unknown', unresolved=True, memory_eligible=False))
    return changes


def review(deliveries, *, scope, clock=monotonic):
    """Return only terminal deltas; each span indexes this result's sources.

    Bindings use seq, scope, binding_version and members (two IDs or None).
    Other records are shadow messages plus seq. Every decoded turn requires
    explicit context permission. Expiry uses the host's monotonic clock.
    Sources follow the selected reply branch. Their seq fields index the
    complete journal, which still governs eligibility, deadlines and limits.
    """
    scope = shadow._identifier(scope)
    # The host's clock may yield to new deliveries. Read the journal after
    # each callback, including the last one before publishing any spans.
    started = focus._seconds(clock())
    journal = _snapshot(deliveries, scope)
    binding, window, indices = _segment(journal, scope, started)
    snapshot = dict(policy='peer-journal/3', scope=scope, cursor=len(journal), read_only=True,
                    binding_version=binding.version if binding else None, sources=[], changes=[])
    path = _branch(window)
    if not path:
        return _freeze(dict(snapshot, outcome='unavailable'))
    turns = validate_turns([window[i] for i in path])
    base = api.analyze_dialogue(turns, dict(peer73._CONFIG))
    if not association._scoped_route(base):
        return _freeze(dict(snapshot, outcome='degraded'))
    result = peer73.project(turns, base, dyad=binding.members)
    changes = _terminal(turns, result)
    finished = focus._seconds(clock())
    if journal != _snapshot(deliveries, scope):
        raise ContractError('journal changed during review')
    if finished < started or any(focus._expiry(row) <= finished for row in window):
        return _freeze(dict(snapshot, outcome='stale'))
    sources = [dict(seq=indices[i], id=window[i]['id'], version=window[i]['version'],
                    speaker=window[i]['speaker']) for i in path] if changes else []
    return _freeze(dict(snapshot, outcome='reviewed', sources=sources, changes=changes))
