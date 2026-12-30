"""Opt-in conditioning on jobs newly due while the host was sampling."""
from threading import Event, TIMEOUT_MAX

from s90_lanes.proactive import ConditionBatch, ConditionResult, _require
from s90_lanes.settled_agenda import SettledAgenda


def _pending(db):
    return db.execute("""SELECT task,condition_id,due,expires FROM jobs
                         WHERE state='pending' ORDER BY due,task""").fetchall()


def _due(jobs, now, seen=()):
    return tuple((name, condition) for name, condition, due, _ in jobs
                 if condition is not None and due <= now and name not in seen)


def _last_chance(jobs, now, delay):
    # Only spend time if the entire known queue would otherwise expire.
    return all(end - now <= delay for _, _, _, end in jobs)


class CatchUpAgenda(SettledAgenda):
    """Use spare capacity for one additional observation per poll.

    Each delivery transaction commits independently. If the second sample
    fails, inspect the first deliveries by task. Never reissue approvals.
    A second observation borrows only the original wait. The caller must
    bound sample latency. A blocking callback cannot be preempted.
    """

    @staticmethod
    def _delay(jobs, now, remaining, poll_seconds, resume_at):
        # A peer may have approved new jobs while the observer was busy.
        # Never reset the original poll's timer or spend its budget early.
        if resume_at is not None:
            return max(0, resume_at - now)
        wake = min(due if due > now else expires if remaining else now + 1
                   for _, _, due, expires in jobs)
        return min(poll_seconds, wake - now)

    def run_pending(self, owner, *, stop, sample=None, limit=8, poll_seconds=1,
                    max_sample_ticks=None):
        """Reserve a trusted worst-case UTC advance through the second transaction.

        None retains the original opt-in policy with no latency guarantee.
        With a bound, skip the extra call unless it can finish strictly
        before the next wake. This cannot enforce the host's promise.
        """
        _require(max_sample_ticks is None or type(max_sample_ticks) is int and max_sample_ticks >= 0,
                 "invalid sample bound")
        if sample is None:
            return super().run_pending(owner, stop=stop, limit=limit, poll_seconds=poll_seconds)
        _require(type(stop) is Event and callable(sample), "invalid scheduler controls")
        _require(type(limit) is int and 1 <= limit <= 32, "invalid delivery budget")
        _require(type(poll_seconds) in (int, float) and 0 < poll_seconds <= TIMEOUT_MAX,
                 "invalid polling interval")
        count = 0
        while not stop.is_set():
            with self._transaction(owner) as (db, now):
                jobs = _pending(db)
                if not jobs or stop.is_set():
                    break
                tasks = _due(jobs, now)
            remaining = limit
            resume_at = None
            for attempt in range(2):
                if stop.is_set():
                    return count
                batch = ConditionBatch(owner, self._generation, now, tasks)
                result = sample(batch) if tasks else None
                if stop.is_set():
                    return count
                with self._transaction(owner) as (db, now):
                    if stop.is_set():
                        return count
                    if tasks:
                        _require(type(result) is ConditionResult, "expected condition result")
                        eligible = result.eligible(batch, now)
                    else:
                        eligible = set()
                    sent = self._deliver(db, now, remaining, lambda task, cond: (task, cond) in eligible,
                                         conditional_only=bool(attempt))
                    count += len(sent)
                    remaining -= len(sent)
                    jobs = _pending(db)
                if not jobs:
                    return count
                delay = self._delay(jobs, now, remaining, poll_seconds, resume_at)
                # A blocking extra observation could displace work at the next wake.
                if attempt or not remaining or not _last_chance(jobs, now, delay):
                    break
                if max_sample_ticks is not None and max_sample_ticks >= delay:
                    break
                # Never poll a negative or expired observation twice in one turn.
                tasks = _due(jobs, now, dict(tasks))
                if not tasks:
                    break
                resume_at = now + delay
            if delay > 0 and stop.wait(delay):
                break
        return count
