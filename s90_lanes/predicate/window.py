"""Causal admission after turn-local boundary competition, for shadow analysis."""
from s90_integrated.schema import validate_turns
from s90_lanes.ranking import coefficients

from . import competition, consensus, fusion, segments
from .api import _models

HORIZON = 50
CAPACITY = fusion._LIMIT
BURST = 3 * fusion._PER_TURN
ISSUE = CAPACITY - BURST
POLICY = 'turn-credit/1'


def admit(index, demand, carry):
    """Issue exactly ISSUE credits in any HORIZON steps, plus at most BURST carried in.

    Discard carry at positive epoch boundaries so a batch caller need only
    replay from the last boundary at or before the oldest retained turn.
    """
    if (type(index) is not int or index < 0 or type(demand) is not int or not 0 <= demand <= fusion._PER_TURN
            or type(carry) is not int or not 0 <= carry <= BURST):
        raise ValueError('invalid window credit')
    if index % HORIZON == 0:
        carry = 0 if index else BURST
    available = carry + (index + 1) * ISSUE // HORIZON - index * ISSUE // HORIZON
    used = min(available, demand)
    return used, min(BURST, available - used)


def _pool(turns, index):
    pair = turns[max(index - 1, 0):index + 1]
    seeds = _models().score(pair, start_turn=len(pair) - 1)
    local = [dict(item, span=[0, *item['span'][1:]]) for item in seeds]
    return fusion.fuse(pair[-1:], local, limit=fusion._PER_TURN)


def _rank(turn, pool, models):
    reference = list(competition.compete([turn], pool, coefficients('competition')))
    ranked = segments.rerank([turn], pool, reference, models[0], policy='empty')
    return consensus.vote([turn], pool, ranked, models)


def _keep(ranked, count):
    def priority(item):
        return consensus.ALT in item['evidence'], -item['score'], item['span']

    if len(ranked) <= count:
        return ranked
    return sorted(sorted(ranked, key=priority)[:count], key=lambda item: item['span'])


def predict(turns):
    """Retain up to 50 turns of immutable proposals, never reindex the output."""
    clean = validate_turns(turns)
    first = max(0, len(clean) - HORIZON)
    start = first - first % HORIZON
    models = consensus.load_models()
    carry = discarded = active_losses = 0
    result = []
    for index in range(start, len(clean)):
        pool = _pool(clean, index)
        count, carry = admit(index, len(pool), carry)
        if index < first or not pool:
            continue
        ranked = _rank(clean[index], pool, models)
        discarded += len(pool) - count
        active = sum(consensus.ALT not in item['evidence'] for item in ranked)
        active_losses += max(0, active - count)
        for item in _keep(ranked, count):
            result.append(dict(item, span=[index, *item['span'][1:]]))
    info = dict(policy=POLICY, first_turn=first, proposed=len(result),
                trimmed=discarded, active_trimmed=active_losses, replayed=first - start)
    return result, info
