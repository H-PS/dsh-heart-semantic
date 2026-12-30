"""Deterministic lock observations from a second local SQLite connection."""
from contextlib import closing, contextmanager
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from s90_lanes.device.ordered import OrderedJournal
from s90_lanes.device.recorded import ReceiptJournal
from s90_lanes.device.reserved import HostReservedJournal
from scripts import replay_device_receipts as base


class LockTests(unittest.TestCase):
    def test_admission_visibility_and_lock_cost(self):
        for journal, busy in ((HostReservedJournal, False), (OrderedJournal, True)):
            with self.subTest(journal=journal.__name__), TemporaryDirectory() as tmp:
                points = observe(journal, Path(tmp))
                self.assertEqual(points, [
                    ("before_host", None, busy),
                    ("inside_host", None, busy),
                    ("after_host", None, busy),
                    ("attempt", (None, None), False),
                    ("recheck", (None, None), False),
                    ("settled", ("complete", 1), False),
                ])


def observe(journal, directory):
    local = directory / "local.db"
    points = []

    def sample(stage):
        # Read and then acquire the ordinary writer lock on a distinct connection.
        with closing(sqlite3.connect(local.as_uri() + "?mode=rw", uri=True, timeout=0)) as db:
            visible = db.execute("SELECT status, proven FROM attempts WHERE operation=1").fetchone()
            try:
                db.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as exc:
                if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                    raise
                busy = True
            else:
                db.execute("INSERT INTO attempts(owner,operation) VALUES (17,2)")
                db.rollback()
                busy = False
        points.append((stage, visible, busy))

    class Host(ReceiptJournal):
        @contextmanager
        def _connection(self, *, write=False):
            if write:
                sample("before_host")
            with super()._connection(write=write) as db:
                yield db
                sample("inside_host" if write else "recheck")
            if write:
                sample("after_host")

    class Subject(journal):
        @property
        def _host(self):
            book = super()._host
            return Host(book.path, book.device, book.generation)

    pair = journal.create(local, device=11, host_path=directory / "host.db")
    book = Subject(local, pair.device, pair.generation, pair.host_path)
    sim, lease, approval, original, desired = base.prepare("held", book, base.cases(True)[0], "first")
    ticket = sim.simulate(lease, approval)
    sample("attempt")
    after = sim.sample(lease, base.PANEL, base.ALL, dict(original, power=desired["power"]))
    sim.verify(lease, ticket, after)
    sample("settled")
    return points
