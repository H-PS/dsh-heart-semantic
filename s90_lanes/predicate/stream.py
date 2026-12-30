"""Turn-local proposals for append-only shadow streams.

The host owns ordering and revisions. Rebuild from the authorized suffix after
a correction or withdrawal. Deliberately never read a previous turn, even for
ellipsis. Cross-turn links belong to a separate, versioned stage.
"""
from collections import deque
from copy import deepcopy

from s90_integrated.schema import validate_turns

from . import consensus, window

POLICY = 'periodic-local/1'
HORIZON = window.HORIZON
CAPACITY = window.CAPACITY


def quota(index):
    """A telescoping sum assigns exactly CAPACITY slots in *any* HORIZON turns."""
    if type(index) is not int or index < 0:
        raise ValueError('invalid absolute turn')
    return (index + 1) * CAPACITY // HORIZON - index * CAPACITY // HORIZON


def _select(pool, ranked, count):
    """Retain decisions first, then use the pre-competition prior to break ties.

    Alternative scores are clipped after competition. A different ordering for
    admission must not reactivate an alternative or change its public score.
    """
    if len(pool) <= count:
        return ranked

    def priority(i):
        item = ranked[i]
        inactive = consensus.ALT in item['evidence']
        return inactive, -pool[i]['score'] if inactive else -item['score'], -item['score'], item['span']

    chosen = sorted(range(len(ranked)), key=priority)[:count]
    return [ranked[i] for i in sorted(chosen)]


class ProposalWindow:
    """One ordered dialogue and one pinned model pair per instance. No text cache."""

    def __init__(self, *, start_turn=0):
        quota(start_turn)
        self._next = start_turn
        self._models = consensus.load_models()
        self._rows = deque(maxlen=HORIZON)

    def append(self, turn):
        """Commit a complete turn, including empty proposals, only after successful scoring."""
        clean = validate_turns([turn])
        index = self._next
        pool = window._pool(clean, 0)
        ranked = window._rank(clean[0], pool, self._models) if pool else []
        allowance = quota(index)
        chosen = _select(pool, ranked, allowance)
        items = [dict(item, span=[index, *item['span'][1:]]) for item in chosen]
        active = sum(consensus.ALT not in item['evidence'] for item in ranked)
        self._rows.append((items, len(pool) - len(items), max(0, active - allowance)))
        self._next += 1

    def snapshot(self):
        """Return detached UTF-16 proposals and diagnostics over retained turns only."""
        items = [item for batch, _, _ in self._rows for item in batch]
        info = dict(policy=POLICY, first_turn=self._next - len(self._rows), next_turn=self._next,
                    proposed=len(items), trimmed=sum(row[1] for row in self._rows),
                    active_trimmed=sum(row[2] for row in self._rows))
        return deepcopy(items), info


def predict(turns, *, start_turn=0):
    """Batch replay. Preserve absolute ordinals even when given just a retained suffix."""
    quota(start_turn)
    clean = validate_turns(turns)
    first = max(0, len(clean) - HORIZON)
    stream = ProposalWindow(start_turn=start_turn + first)
    for turn in clean[first:]:
        stream.append(turn)
    return stream.snapshot()
