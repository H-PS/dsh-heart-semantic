import hashlib
import itertools
import json
import unittest

if __package__:
    from . import simulate_revision85 as sim
else:
    import simulate_revision85 as sim


class RevisionTests(unittest.TestCase):
    def test_full_all_prefixes_and_suffixes(self):
        traces = sim.fixtures()
        result = sim.evaluate("full", traces)
        self.assertEqual(result["cuts"], sum(map(len, traces)))
        self.assertEqual(result["replayed"], sum(len(row) * (len(row) - 1) // 2 for row in traces))
        self.assertEqual((result["allow"], result["deny"]), (1385, 625))
        for field in ("leak", "loss", "reappear", "immediate_drift", "drift_cuts",
                      "extra_leak_cuts", "end_state_drift"):
            self.assertEqual(result[field], 0, field)

    def test_distinct_failure_modes(self):
        example = [list(sim.paired_trace(1, "amend", True))]
        baseline = sim.evaluate("ancestry", example)
        self.assertGreater(baseline["leak"], 0)
        self.assertEqual(baseline["reappear"], 0)
        self.assertEqual(sim.evaluate("active", example)["reappear"], 2)
        self.assertEqual(sim.evaluate("direct", example)["leak"], 7)
        self.assertEqual(sim.evaluate("id-only", example)["loss"], 6)
        ledger = sim.evaluate("forget-ledger", example)
        high = sim.evaluate("forget-high", example)
        self.assertEqual(ledger["leak"] + high["leak"], 0)
        self.assertEqual(ledger["immediate_drift"], 2)
        self.assertEqual(high["immediate_drift"], 0)
        self.assertEqual(high["extra_leak_cuts"], 1)

    def test_every_small_ordered_forest_by_reverse_walk(self):
        for size in range(1, 6):
            refs = [sim.Ref(str(index)) for index in range(size)]
            for parents in itertools.product(*(range(-1, index) for index in range(size))):
                for target in range(size):
                    stream = sim.Stream("full")
                    expected = set()
                    for index, parent in enumerate(parents):
                        links = () if parent == -1 else (refs[parent],)
                        stream.push(index + 1, sim.Event(refs[index], "fact", links))
                        ancestor = index
                        while ancestor != -1 and ancestor != target:
                            ancestor = parents[ancestor]
                        if ancestor == -1:
                            expected.add(refs[index])
                    edit = sim.Ref("edit")
                    stream.push(size + 1, sim.Event(edit, "repair", (refs[target],)))
                    self.assertEqual(stream.view(), expected)
                    stream.push(size + 2, sim.Event(edit, "withdraw"))
                    self.assertEqual(stream.view(), expected)

    def test_second_parent_and_independent_witness(self):
        root, side, child, join = map(sim.Ref, ("root", "side", "child", "join"))
        stream = sim.Stream("full")
        events = (sim.Event(root), sim.Event(side), sim.Event(child, "fact", (root,)),
                  sim.Event(join, "fact", (child, side)), sim.Event(sim.Ref("edit"), "repair", (side,)))
        for offset, event in enumerate(events, 1):
            stream.push(offset, event)
        self.assertEqual(stream.view(), {root, child})
        stream.push(6, sim.Event(side._replace(version=2)))
        self.assertEqual(stream.view(), {root, child, side._replace(version=2)})

    def test_rejected_inputs_do_not_advance(self):
        root = sim.Ref("root")
        stream = sim.Stream("full")
        stream.push(1, sim.Event(root))
        before = stream.checkpoint()
        for offset, event in [(1, sim.Event(root)), (3, sim.Event(root)),
                              (2, sim.Event(root._replace(version=True))),
                              (2, sim.Event(sim.Ref("future"), "relay")),
                              (2, sim.Event(sim.Ref("other", actor="peer"), "fact", (root,))),
                              (2, sim.Event(sim.Ref("child"), "fact", (root._replace(version=2),)))]:
            with self.assertRaises(ValueError):
                stream.push(offset, event)
            self.assertEqual(stream.checkpoint(), before)

    def test_checkpoint_requires_pinned_identity(self):
        stream = sim.Stream("full")
        stream.push(1, sim.Event(sim.Ref("root")))
        raw, digest = stream.checkpoint()
        other = sim.Stream("full")
        other.push(1, sim.Event(sim.Ref("unrelated")))
        for arm, cut, content in [("active", 1, raw), ("full", 2, raw),
                                  ("full", 1, other.checkpoint()[0]), ("full", 1, raw[:-1])]:
            with self.assertRaises(ValueError):
                sim.Stream.restore(arm, cut, content, digest)
        payload = json.loads(raw)
        payload[0] = "old-format"
        old = json.dumps(payload).encode()
        with self.assertRaises(ValueError):
            sim.Stream.restore("full", 1, old, hashlib.sha256(old).digest())

    def test_duplicate_and_stale_repair_never_bind_future_fact(self):
        root = sim.Ref("root")
        stream = sim.Stream("full")
        repair = sim.Event(sim.Ref("edit"), "repair", (root,))
        stream.push(1, repair)
        stream.push(2, sim.Event(root))
        stream.push(3, repair)
        self.assertEqual(stream.view(), {root})
        stream.push(4, sim.Event(sim.Ref("new"), "repair", (root,)))
        stream.push(5, sim.Event(root))
        self.assertEqual(stream.view(), set())
        self.assertEqual(stream.retired, {root})


if __name__ == "__main__":
    unittest.main()
