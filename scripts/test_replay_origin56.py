"""Independent checks for the recovered aggregate. Run this module for the slow replay."""
from collections import Counter
from copy import deepcopy
from functools import partial
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts import audit_origin56 as runner


ARCHIVE = runner.PIN.with_name('AUDIT56-regression.json')
SHA = '965a51b3f2a4d66545d2166cc19351bd899088a1bd638107119c7303da0d9c98'
SEMANTIC = '35b55854461350fb990df0e1b45c486ad618d76c8d3fa24c06fc0c23cfbfcef1'


def stable(report):
    """Compare all fields except the four families of process measurements."""
    copy = deepcopy(report)
    times = [copy.pop('training_cpu_ms'), copy.pop('peak_kib')]
    for arm in copy['arms'].values():
        quantiles = arm.pop('cpu_percentiles_ms')
        if len(quantiles) != 3 or sorted(quantiles) != quantiles:
            raise ValueError('invalid quantiles')
        times.extend([*quantiles, arm.pop('cpu_dialogues_s')])
    if not all(type(x) in (int, float) and isfinite(x) and x > 0 for x in times):
        raise ValueError('invalid process measurement')
    # Keep integer/bool and int/float distinctions that dictionary equality loses.
    return runner.digest(copy)


def archive():
    return runner.audit.read(ARCHIVE, SHA)


def replay():
    """Check actual strategy invocation, localizer exposure and full semantic payloads."""
    original = archive()
    run = runner.old.run
    heads = runner.origin.heads
    traces = {}
    fields = ('events', 'argument_candidates', 'candidates', 'triples', 'entities', 'consumer_views')

    def observe(rows, strategy):
        arm = strategy.keywords.get('arm', 'guard')
        func = runner.prior.extend if arm == 'guard' else runner.origin.strategy
        if strategy.func is not func or arm in traces:
            raise ValueError('unexpected strategy')
        forward = []
        trace = Counter()

        def track(turns, *args, **kwargs):
            forward.append(runner.digest(turns))
            return strategy(turns, *args, **kwargs)

        def count_heads(*args, **kwargs):
            result = heads(*args, **kwargs)
            trace.update(head_calls=1, source_pairs=len(result))
            return result

        with patch.object(runner.origin, 'heads', count_heads):
            outputs, perf = run(rows, track)
        if forward != [runner.digest(row['turns']) for row in rows]:
            raise ValueError('skipped, reordered or duplicated refinement')
        if trace['head_calls'] != (0 if arm == 'guard' else len(rows)):
            raise ValueError('localizer bypass')
        trace.update(refinements=len(forward))
        traces[arm] = dict(trace, semantic_sha256=runner.digest([
            {key: out[key] for key in fields} for out in outputs.values()]))
        return outputs, perf

    with patch.object(runner.old, 'run', observe):
        result = runner.experiment()
    if stable(original) != stable(result):
        raise ValueError('non-performance fields differ')
    if any(trace.get('source_pairs', 0) for trace in traces.values()):
        raise ValueError('unexpected localizer exposure')
    if set(traces) != set(original['arms']) or {t['semantic_sha256'] for t in traces.values()} != {SEMANTIC}:
        raise ValueError('semantic payloads differ')
    return traces


class ReplayArchive(unittest.TestCase):
    def test_silent_refinement_bypass_blocks_replay(self):
        rows = [dict(turns=[dict(speaker='A', text='早。')])]

        def bypass():
            runner.old.run(rows, partial(runner.prior.extend, weights={}))

        with patch.object(runner, 'experiment', bypass), patch.object(runner.old, 'run', return_value=({}, {})):
            with self.assertRaisesRegex(ValueError, 'skipped'):
                replay()

    def test_recount_and_match_original_guard(self):
        original = archive()
        guard = runner.audit.read(runner.audit.ORIGINAL, runner.audit.GUARD)['arms']['guard']
        self.assertEqual(sha256(Path(runner.__file__).read_bytes()).hexdigest(), original['source'])
        self.assertEqual(set(original['arms']), set(runner.origin.ARMS))
        self.assertEqual(original['calls'], 4 * len(guard['observations']))
        self.assertEqual(original['generated'], 0)
        paired = runner.audit.verify()
        for arm in original['arms'].values():
            self.assertEqual(arm['metrics'], guard['metrics'])
            self.assertEqual(arm['signature'], guard['signature'])
            self.assertEqual(arm['projections_sha256'], runner.digest(guard['observations']))
            self.assertEqual(arm['paired'], paired)
            self.assertEqual(arm['origin55_pool_entries'], 0)
            for delta in arm['all_turns'].values():
                self.assertEqual(delta['gained'], 0)
                self.assertEqual(delta['lost'], 0)
                self.assertEqual(delta['after'], delta['before'])

    def test_only_timings_and_rss_may_differ(self):
        original = archive()
        other = deepcopy(original)
        other['peak_kib'] += 1
        other['arms']['guard']['cpu_dialogues_s'] /= 2
        self.assertEqual(stable(original), stable(other))
        for key, value in [('generated', False), ('calls', 192.0), ('model', None)]:
            self.assertNotEqual(stable(original), stable(dict(other, **{key: value})))
        for value in [0, -1, True, float('nan'), float('inf')]:
            with self.assertRaisesRegex(ValueError, 'measurement'):
                stable(dict(other, peak_kib=value))
        other['arms']['shared']['all_turns']['eligible']['gained'] += 1
        self.assertNotEqual(stable(original), stable(other))
        other['arms']['shared']['cpu_percentiles_ms'].reverse()
        with self.assertRaisesRegex(ValueError, 'quantiles'):
            stable(other)


if __name__ == '__main__':
    print(json.dumps(replay(), sort_keys=True, indent=2))
