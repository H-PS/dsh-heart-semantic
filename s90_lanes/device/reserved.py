"""Offline-only host reservation before a local simulated step.

Keep the host book outside the local restore domain. Never reset either book
to recover availability. The two commits are intentionally not atomic: loss
between them consumes a number without proving an attempt or its outcome.
"""
from dataclasses import dataclass
from pathlib import Path

from .api import _check
from .recorded import ReceiptJournal, Summary


UNRESOLVED = Summary("unknown", False, None)


@dataclass(frozen=True, slots=True)
class HostReservedJournal(ReceiptJournal):
    host_path: Path

    @property
    def _host(self):
        return ReceiptJournal(self.host_path, self.device, "reservation:" + self.generation)

    @classmethod
    def create(cls, path, *, device, host_path):
        """Provision once. Quarantine any partial pair if provisioning fails."""
        local = ReceiptJournal.create(path, device=device)
        host = ReceiptJournal.create(host_path, device=device)
        pair = cls(local.path, device, local.generation, host.path)
        with host._connection(write=True) as db:
            db.execute("UPDATE identity SET generation=?", (pair._host.generation,))
        with pair._host._connection():
            return pair

    def _reserve(self, owner, operation):
        self._host._reserve(owner, operation)
        ReceiptJournal._reserve(self, owner, operation)

    def _finish(self, owner, operation, verdict):
        _check(self._host.read(owner, operation) == UNRESOLVED, "missing host reservation")
        ReceiptJournal._finish(self, owner, operation, verdict)

    def read(self, owner, operation):
        local = ReceiptJournal.read(self, owner, operation)
        held = self._host.read(owner, operation)
        if local is None and held is None:
            return None
        _check(held == UNRESOLVED, "inconsistent host reservation")
        return local if local is not None else UNRESOLVED
