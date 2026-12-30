"""Opt-in earliest-expiry ordering for the private one-shot reminder inbox."""
import json

from s90_lanes.proactive import LocalAgenda


class DeadlineAgenda(LocalAgenda):
    """Prefer early expiry without assuming a condition will stay true.

    The pending view retains trigger order. Use this policy for
    all consumers of a queue if order matters. Under overload it can change
    which tasks expire, and it cannot predict future condition observations.
    """

    @staticmethod
    def _select(ready, now, limit, eligible):
        if all(row["condition_id"] is None for row in ready):
            return sorted(ready, key=lambda row: row["expires"])[:limit]

        # Even a negative observation may change by the next poll. Only
        # promote jobs that will expire on the next UTC second. A displaced
        # task must obtain fresh evidence in its own later batch.
        jobs = (row for row in ready if row["condition_id"] is None
                or eligible(row["task"], row["condition_id"]))
        return sorted(jobs, key=lambda row: row["expires"] > now + 1)[:limit]

    def _deliver(self, db, now, limit, eligible, *, conditional_only=False):
        # Both tick and run_pending hold the parent's write transaction here.
        # A queue has at most 256 pending jobs. Test eligibility before slicing.
        ready = db.execute("""SELECT task,due,expires,triggers,condition_id FROM jobs
                              WHERE state='pending' AND due<=? AND expires>?
                              ORDER BY due,task""", (now, now)).fetchall()
        if conditional_only:
            # Spare capacity is reserved for the new observation batch.
            ready = [row for row in ready if row["condition_id"] is not None]
        receipts = []
        for job in self._select(ready, now, limit, eligible):
            task = job["task"]
            count = sum(t <= now for t in json.loads(job["triggers"]))
            db.execute("INSERT INTO inbox SELECT task,body,?,? FROM jobs WHERE task=?", (now, count, task))
            db.execute("UPDATE jobs SET state='delivered_local',settled=? WHERE task=?", (now, task))
            receipts.append(self._receipt(db, task))
        return tuple(receipts)
