from unittest import TestCase
from unittest.mock import patch

from scripts import replay_consumers93 as audit


class ReplayConsumers(TestCase):
    def test_split_rejection_before_read(self):
        with patch.object(audit, "read_rows") as read:
            for split in ("", "test", "Dev", "other"):
                with self.assertRaises(ValueError):
                    audit.measure(split, len)
            read.assert_not_called()

    def test_bucket_precedence_and_current_own_only(self):
        event = dict(quoted=False, negated=False, hypothetical=False, factuality="asserted", source="speaker",
                     roles={"experiencer": [0, 0, 1]}, role_text={"experiencer": "我"}, predicate=[0, 1, 3])
        self.assertEqual(audit.bucket(event), "first_person")
        self.assertEqual(audit.bucket(dict(event, negated=True)), "risk")
        self.assertEqual(audit.bucket(dict(event, role_text={"experiencer": "他"})), "other_subject")
        self.assertEqual(audit.bucket(dict(event, roles={})), "uncertain")
        results = [dict(turn=0, current={"personal": [(0, 1, 3), (0, 2, 3)]}, tokens=9, history=[])]
        counts = audit.tally([event, dict(event, predicate=[1, 1, 3])], results)
        self.assertEqual(counts["gold_first_person"], 1)
        self.assertEqual(counts["personal_first_person"], 1)
        self.assertEqual(counts["personal_unmatched"], 1)

    def test_pass_through_real_sessions_and_omit_one_family(self):
        turns = [dict(speaker="A", text="我买了咖啡。"), dict(speaker="B", text="我买了茶。"),
                 dict(speaker="A", text="我喝了咖啡。")]
        rows = [dict(id=str(i), family=str(i), turns=turns[:i], gold=dict(events=[])) for i in (2, 3)]
        with patch.object(audit, "read_rows", return_value=rows):
            result = audit.measure("dev", len)
        for arm in audit.ARMS:
            self.assertEqual(result["totals"][arm]["own_turns"], 3)
            self.assertEqual(result["totals"][arm]["history"], 1)
            self.assertEqual(result["without_family"]["3"][arm]["history"], 0)
