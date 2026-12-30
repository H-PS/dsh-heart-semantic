"""Offline protocol checks and invented observations only; no recovery runtime."""
from copy import deepcopy
from hashlib import sha256
from unittest import TestCase
from unittest.mock import patch

from scripts import audit_restore77 as audit


def message(mid, version, text, **options):
    row = dict(id=mid, version=version, scope="restore77", speaker="user", text=text, allow_context=True)
    return dict(row, **options)


def example():
    rows = [message("book", 1, "我还没看。"), message("aside", 1, "嗯。", speaker="peer"),
            message("book", 2, "🪁我读了诗。"), message("end", 1, "我又读了诗。", reply_to=["book", 2])]
    return dict(rows=rows, word="读", target=["book", 2], label="restricted")


def empty_view():
    return dict(core=audit.digest([]), links=[], decisions=[], life=[], personal_evidence=[],
                materials={arm: [] for arm in ("pas", *audit.old.ARMS)})


class Protocol(TestCase):
    def test_readonly_coordinates_detached_at_observation(self):
        class ReadOnly(list):
            def append(self, value):
                raise TypeError("immutable")

        span = ReadOnly((0, 1, 2))
        core = dict(events=[dict(arguments=[dict(role="actor", span=span)])], personal_evidence=[])
        result = dict(consumer_views={"core": core}, sources=[], arms={}, association=[],
                      pas=dict(current={}, context=[], used_utf16=0))
        with patch.object(audit.old, "observe", return_value=empty_view()):
            record = audit.observation([], result)
        stored = record["arguments"][0][0][1]
        self.assertIs(type(stored), list)
        self.assertEqual(stored, span)
        stored.append(3)
        self.assertEqual(span, [0, 1, 2])

    def test_frozen_pairs_only_no_inference(self):
        cases = audit.cases()
        self.assertEqual(len(cases), 20)
        rows = [row for case in cases.values() for row in case["rows"]]
        self.assertEqual(len(rows), 216)
        self.assertEqual(sum(row["speaker"] == "peer" for row in rows), 119)
        self.assertEqual(sum(bool(row.get("withdrawn")) for row in rows), 4)
        self.assertEqual(sorted(len(case["rows"]) for case in cases.values() if len(case["rows"]) >= 20),
                         [20, 20, 50, 50])
        for name, case in cases.items():
            paired = cases[name.rsplit("/", 1)[0] + "/allowed"]
            self.assertEqual(len(case["rows"]), len(paired["rows"]))
            self.assertEqual(case["rows"][-1], paired["rows"][-1])
            self.assertTrue(all(row["scope"] == "restore77" for row in case["rows"]))
            target, = [row for row in case["rows"] if list(audit.key(row)) == case["target"]]
            other, = [row for row in paired["rows"] if list(audit.key(row)) == case["target"]]
            self.assertEqual(target["text"], other["text"])
            self.assertEqual(target["text"].count(case["word"]), 1)

    def test_nine_independent_interventions(self):
        rows = example()["rows"]
        rows.insert(3, message("book", 3, "这次读完了。"))
        rows[-1]["reply_to"] = ["book", 3]
        original = deepcopy(rows)
        payload = b"invented"
        pin = sha256(payload).hexdigest()
        probes = {name: (values, options) for name, values, options in audit.mutations(rows, payload, pin)}
        self.assertEqual(probes.keys(), {"digest", "damaged", "scope", "subject", "policy", "changed",
                                         "owner", "hole", "version"})
        for name, (values, options) in probes.items():
            with self.subTest(name=name):
                self.assertEqual(sha256(options["checkpoint"]).hexdigest() != options["expected_sha256"],
                                 name == "digest")
                self.assertEqual(options["checkpoint"] != payload, name == "damaged")
                self.assertEqual(values != rows, name in {"changed", "owner", "hole", "version"})
                self.assertEqual([key for key, value in audit.OPTIONS.items() if options[key] != value],
                                 {"scope": ["scope"], "subject": ["self_speaker"],
                                  "policy": ["modal_policy"]}.get(name, []))
        jumped = probes["version"][0]
        self.assertEqual([row["version"] for row in jumped if row["id"] == "book"], [1, 2, 4])
        self.assertEqual(jumped[-1]["reply_to"], ["book", 4])
        self.assertNotIn(("book", 1), map(audit.key, probes["hole"][0]))
        self.assertEqual(probes["owner"][0][0]["speaker"], "peer")
        self.assertNotEqual(probes["changed"][0][0]["text"], rows[0]["text"])
        self.assertEqual(rows, original)

    def test_exact_predicate_and_whole_sentence_are_different_units(self):
        case = example()
        view = empty_view()
        view["materials"]["pas"] = [1]
        view["decisions"] = [[[1, 2, 3], True, []]]
        view["personal_evidence"] = view["life"] = [[1, 2, 3]]
        missed = audit.target(case, dict(view=view))
        self.assertTrue(missed["visible"] and missed["unrecognized"] and missed["pas"])
        self.assertFalse(missed["life"] or missed["personal_evidence"])
        view["decisions"][0][0] = view["life"][0] = [1, 3, 4]
        hit = audit.target(case, dict(view=view))
        self.assertTrue(hit["selected"] and hit["life"] and hit["personal_evidence"])
        self.assertFalse(hit["recall"] or hit["unrecognized"])

    def test_invisible_is_not_a_missed_predicate_or_recognition(self):
        for option in ({"allow_context": False}, {"speaker": "peer"}, {"version": 3}):
            case = example()
            case["rows"][-1].pop("reply_to")
            case["rows"][2].update(option)
            result = audit.target(case, dict(view=empty_view()))
            self.assertEqual({name for name, value in result.items() if value}, {"invisible"})

    def test_unknown_and_refusal_are_diagnostics_not_admissions(self):
        view = empty_view()
        view["decisions"] = [[[1, 3, 4], False, ["outside_life", "restricted_span"]]]
        view["links"] = [dict(origin=None, content=[1, 2, 5], reason="continuity_unknown")]
        result = audit.target(example(), dict(view=view))
        self.assertTrue(result["unknown"] and result["ineligible"] and result["vetoed"])
        self.assertFalse(result["unrecognized"] or result["personal_evidence"] or result["life"])
        view["links"][0].update(reason="prior_restriction")
        self.assertFalse(audit.target(example(), dict(view=view))["unknown"])
