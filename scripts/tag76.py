"""Isolated predicate boundary study. No writes, runtime patching or consumer views.

Use a local Jieba 0.42.1 installation for the tagged arms. Fit only on train.
The model sees offsets, coarse part-of-speech context and competition shapes.
"""
from bisect import bisect_left, bisect_right
from math import isfinite

from s90_integrated.schema import utf16_offsets, validate_span, validate_turns
from s90_lanes.argument.api import predict_arguments
from s90_lanes.crossturn.api import resolve
from s90_lanes.integration import api, peer73
from s90_lanes.joint import api as joint
from s90_lanes.predicate import api as predicates, competition, consensus, fusion, segments
from s90_lanes.ranking import coefficients, fit, probability
from s90_lanes.research.spans import select_intervals

ALT = consensus.ALT
HEADS = ('shape', 'edges', 'pos', 'pos_pair')
# Only new, disjoint spans are allowed to change in the second experiment.
GAPS = {'shape_guard': 'shape', 'edges_guard': 'edges', 'pos_guard': 'pos_pair',
        'pos_add': 'pos_pair', 'pos_longest': 'pos_pair'}
FALLBACK = {'shape_keep': 'shape', 'edges_keep': 'edges', 'pos_keep': 'pos_pair',
            'pos_fill': 'pos_pair', 'pos_swap': 'pos_pair', 'pos_path_fill': 'pos_pair', **GAPS}
RANKING = (*HEADS, *FALLBACK)
ARMS = ('base', 'early', *HEADS, *(head + '_path' for head in HEADS), *FALLBACK)


def tagger():
    import jieba
    from jieba import posseg
    if jieba.__version__ != '0.42.1':
        raise RuntimeError('unexpected tokenizer version')
    return posseg.cut


def tokenize(text, cut):
    """Align a lossless token stream once. Splitting a surrogate is never legal."""
    offsets = utf16_offsets(text)
    edges, tags = [0], []
    start = 0
    for word, tag in cut(text):
        if (type(word) is not str or not word or not text.startswith(word, start)
                or type(tag) is not str or not tag):
            raise ValueError('unaligned token stream')
        start += len(word)
        edges.append(offsets[start])
        tags.append(tag[0])
    if start != len(text):
        raise ValueError('incomplete token stream')
    return edges, tags


def describe(turns, pool, mode, *, cut=None):
    """Aligning either end is a feature. Keep partial and multi-token candidates."""
    if mode not in ('pos', 'edges', 'shape'):
        raise ValueError('unknown feature group')
    if mode != 'shape' and cut is None:
        cut = tagger()
    # Check before competition.vectors converts spans to Python string indices.
    for c in pool:
        validate_span(c['span'], turns)
    layout = {}
    for c, features in zip(pool, competition.vectors(turns, pool), strict=True):
        t, left, right = c['span']
        if mode != 'shape':
            if t not in layout:
                layout[t] = tokenize(turns[t]['text'], cut)
            edges, tags = layout[t]
            a = bisect_right(edges, left)-1
            b = bisect_left(edges, right)-1
            aligns = f'{int(edges[a]==left)}{int(edges[b+1]==right)}'
            features['edges:' + aligns] = 1
            features['tokens:' + str(min(3, b-a+1))] = 1
            if mode == 'pos':
                core = ''.join(tags[a:b+1])
                prev = tags[a-1] if a else '^'
                nxt = tags[b+1] if b+1 < len(tags) else '$'
                for key in ('inside:' + core, 'aligned:' + aligns + core,
                            'prev:' + prev, 'next:' + nxt,
                            'enter:' + prev + tags[a], 'exit:' + tags[b] + nxt):
                    features[key] = 1
        yield features


def training(rows, mode):
    groups = []
    for row in rows:
        turns = row['turns']
        gold = {tuple(e['predicate']) for e in row['gold']['events']}
        pool = predicates.predict_candidates(turns)
        groups.append([(tuple(c['span']), f, int(tuple(c['span']) in gold))
                       for c, f in zip(pool, describe(turns, pool, mode), strict=True)])
    return groups


def learn(groups, pairwise):
    """Use the production competition loss and regularization for all feature sets."""
    samples, labels = [], []
    for group in groups:
        for span, features, positive in group:
            samples.append(features)
            labels.append(positive)
            if pairwise and positive:
                for other, rival, correct in group:
                    if correct or not competition._overlap(span, other):
                        continue
                    diff = {k: features.get(k, 0) - rival.get(k, 0) for k in features | rival}
                    samples.extend((diff, {k: -v for k, v in diff.items()}))
                    labels.extend((1, 0))
    return fit(samples, labels, positive_cost=2.)


def head(arm):
    if arm not in ARMS:
        raise ValueError('unknown study arm')
    if arm in FALLBACK:
        return FALLBACK[arm]
    return arm.removesuffix('_path') if arm not in ('base', 'early') else None


def train_model(rows, arm='pos'):
    arm = head(arm)
    if arm is None:
        raise ValueError('expected learned arm')
    mode = arm if arm in ('shape', 'edges') else 'pos'
    return learn(training(rows, mode), arm != 'pos')


def _early(turns):
    # Legacy POS bonus prior to the eight-item pruning and both segment votes.
    pool = fusion.fuse(turns, predicates._models().score(turns, route='ensemble', threshold=None,
                       max_candidates=min(192, max(48, len(turns)*4))), pos=True,
                       limit=min(192, max(48, len(turns)*4)))
    reference = list(competition.compete(turns, pool, coefficients('competition')))
    models = consensus.load_models()
    ranked = segments.rerank(turns, pool, reference, models[0], policy='empty')
    return consensus.vote(turns, pool, ranked, models)


def _validate_scores(pool, scores):
    if len(scores) != len(pool) or any(type(score) not in (int, float) or not 0 <= score <= 1
                                       or not isfinite(score) for score in scores):
        raise ValueError('invalid boundary scores')
    if len({tuple(item['span']) for item in pool}) != len(pool):
        raise ValueError('duplicate proposal')


def _select(pool, scores, *, anchors=(), policy=None):
    _validate_scores(pool, scores)
    items = []
    for item, score in zip(pool, scores, strict=True):
        if policy in ('pos_fill', 'pos_path_fill', 'pos_swap'):
            overlaps = any(competition._overlap(item['span'], anchor) for anchor in anchors)
            if overlaps != (policy == 'pos_swap'):
                continue
        items.append(dict(predicate=item['span'], confidence=score))
    return {tuple(item['predicate']) for item in select_intervals(items, .5)}


def _gaps(turns, prior, scores, anchors, policy, counts):
    feasible = [score if not any(competition._overlap(item['span'], q) for q in anchors) else 0.
                for item, score in zip(prior, scores, strict=True)]
    if policy != 'pos_add':
        affected = {item['span'][0] for item, score in zip(prior, feasible, strict=True) if score > .5}
        active = [p for p in prior if p['span'][0] in affected and tuple(p['span']) in anchors]
        if active:
            # Freeze the original turn's local roles before considering any
            # addition. Using a later turn's history argument would leak.
            roles = predict_arguments(turns, active, mode='selected', history_window=0)
            if counts is not None:
                counts['role_probes'] += 1
            occupied = [a['span'] for a in roles if a['predicate'][0] == a['span'][0]]
            for i, (item, score) in enumerate(zip(prior, feasible, strict=True)):
                p = item['span']
                if score > .5 and any(competition._overlap(p, q) and (
                        policy != 'pos_longest' or q[2] - q[1] >= p[2] - p[1]) for q in occupied):
                    feasible[i] = 0.
                    if counts is not None:
                        counts['vetoed'] += 1
    return _select(prior, feasible)


def choose(pool, scores, prior, policy, *, turns=None, counts=None):
    if policy not in RANKING:
        raise ValueError('unknown ranking policy')
    if policy in FALLBACK and (len(pool) != len(prior) or any(
            item['span'] != old['span'] or item['kind'] != old['kind']
            for item, old in zip(pool, prior, strict=True))):
        raise ValueError('unaligned vote')
    original = {tuple(item['span']): item for item in prior if ALT not in item['evidence']}
    if policy in GAPS:
        if turns is None:
            raise ValueError('gap selection requires turns')
        _validate_scores(pool, scores)
        live = _gaps(turns, prior, scores, original, policy, counts)
        if counts is not None:
            counts['added'] += len(live)
        # A low-scoring rival is still a diagnostic proposal. Its score and
        # provenance must remain unchanged unless this experiment promotes it.
        return [dict(item, score=round(score, 6), evidence=[
                    *('study76:prior-drop' if e == consensus.DROP else e
                      for e in item['evidence'] if e != ALT), 'study76:' + policy])
                if tuple(item['span']) in live else item
                for item, score in zip(prior, scores, strict=True)]
    live = _select(pool, scores, anchors=original, policy=policy)
    keep = {span: item for span, item in original.items() if policy in FALLBACK
            and not any(competition._overlap(span, winner) for winner in live)}
    result = []
    for item, score in zip(pool, scores, strict=True):
        p = tuple(item['span'])
        if p in keep:
            result.append(keep[p])
            continue
        evidence = [cue for cue in item['evidence'] if cue != ALT]
        evidence.append('study76:' + policy)
        if p not in live:
            evidence.append(ALT)
            score = min(score, .45)
        result.append(dict(item, evidence=evidence, score=round(score, 6)))
    return result


def _conserved(turns, pool, scores, arm):
    """Match competition.conserve before applying the same two segment models."""
    if arm not in HEADS:
        raise ValueError('expected boundary head')
    model_path = _select(pool, scores)
    anchors = {tuple(item['span']) for item in pool if ALT not in item['evidence']}
    selected = {span for span in model_path
                if any(competition._overlap(span, anchor) for anchor in anchors)}
    active = selected | {anchor for anchor in anchors
                         if not any(competition._overlap(anchor, span) for span in selected)}
    reference = []
    for c, value in zip(pool, scores, strict=True):
        cues = [cue for cue in c['evidence'] if cue != ALT] + ['rank:competition']
        if tuple(c['span']) not in active:
            cues.append(ALT)
            value = min(value, .45)
        elif tuple(c['span']) in anchors:
            value = max(value, c['score'])
        reference.append(dict(c, evidence=cues, score=round(value, 6)))
    models = consensus.load_models()
    ranked = segments.rerank(turns, pool, reference, models[0], policy='empty')
    return consensus.vote(turns, pool, ranked, models)


def propose(turns, model, arm, *, counts=None):
    if arm not in ARMS:
        raise ValueError('unknown arm')
    if arm == 'base':
        return predicates.predict_consensus_candidates(turns)
    if arm == 'early':
        tagger()
        return _early(turns)
    if arm in FALLBACK and arm != 'pos_path_fill':
        models = consensus.load_models()
        pool, ranked = predicates._ranked_pool(turns, segment_model=models[0])
        prior = consensus.vote(turns, pool, ranked, models)
    else:
        pool, prior = predicates.predict_candidates(turns), ()
    key = head(arm)
    mode = key if key in ('shape', 'edges') else 'pos'
    scores = [probability(model, f) for f in describe(turns, pool, mode)]
    if arm.endswith('_path'):
        return _conserved(turns, pool, scores, key)
    if arm == 'pos_path_fill':
        prior = _conserved(turns, pool, scores, key)
    return choose(pool, scores, prior, arm, turns=turns, counts=counts)


def infer(turns, model, arm, *, counts=None):
    """Replay the four stages directly and export only inputs to the scorer."""
    clean = validate_turns(turns)
    pool = propose(clean, model, arm, counts=counts)
    args = predict_arguments(clean, pool)
    context = resolve(clean, api._seed_events(pool, args))
    if 'segments' not in context:
        raise RuntimeError('missing cross-turn state')
    options = {k: v for k, v in peer73._CONFIG.items() if k not in ('mode', 'segment_consensus')}
    out = joint.decode(clean, pool, args, context_info=context, rank_links=True, **options)
    # The joint stage may include an alias list named "roles". The scorer
    # reserves this name for a gold map. Check and normalize as the API does.
    out = api._result(out, clean)
    return {key: out[key] for key in ('events', 'triples', 'candidates', 'argument_candidates')}
