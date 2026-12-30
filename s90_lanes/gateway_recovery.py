"""Opt-in local Gateway with a fixed roster and a host-pinned reservation log.

The caller supplies two existing, private POSIX directories. The host must
protect its own directory independently and never roll back both directories.
Only a complete, pinned log may be reopened. An ambiguous tail requires audit.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
from stat import S_ISREG
from tempfile import NamedTemporaryFile
from threading import RLock
from uuid import uuid4

from s90_integrated.schema import ContractError
from s90_lanes.gateway import Gateway, GatewayReceipt, ProviderResult, ProviderSpec, _require


def _line(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _local(adapter):
    # Free-form provider diagnostics must never enter the persistent receipt.
    def call(request):
        result = adapter(request)
        if type(result) is ProviderResult:
            ProviderResult.__post_init__(result)
            return replace(result, detail="")
        return result
    return call


class _Writer:
    """Serialize mutations and pin each durable prefix before leaving the lock."""

    def __init__(self, data, host, catalog, create):
        self.pid = os.getpid()
        self.mutex = RLock()
        self.failed = False
        self.active = 0
        self.fd = self.directory = None
        self.path = Path(data).resolve() / "gateway.jsonl"
        self.pin = Path(host).resolve() / "gateway.head"
        _require(self.path.parent != self.pin.parent and type(create) is bool,
                 "separate gateway and host directories required")
        try:
            self.directory = os.open(self.pin.parent, os.O_RDONLY | os.O_DIRECTORY)
            fcntl.flock(self.directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
            flags = os.O_RDWR | os.O_APPEND | os.O_NOFOLLOW
            if create:
                _require(not self.pin.exists(), "existing gateway watermark")
                flags |= os.O_CREAT | os.O_EXCL
            self.fd = os.open(self.path, flags, 0o600)
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if create:
                parent = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(parent)
                finally:
                    os.close(parent)
                self.digest = sha256()
                self.append(dict(schema="heart.gateway.log.v1", epoch=uuid4().hex, catalog=catalog))
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        _require(self.pid == os.getpid(), "gateway cannot be inherited")
        self.mutex.acquire()
        try:
            _require(not self.failed and self.fd is not None, "gateway writer unavailable")
            _require(self._stamp() == self.stamp, "gateway files changed")
        except BaseException:
            self.failed = True
            self.mutex.release()
            raise
        return self

    def _stamp(self):
        try:
            journal, pin = self.path.lstat(), self.pin.lstat()
            _require(S_ISREG(journal.st_mode) and S_ISREG(pin.st_mode)
                     and os.path.samestat(journal, os.fstat(self.fd))
                     and os.path.samestat(self.pin.parent.stat(), os.fstat(self.directory)),
                     "gateway files replaced")
            return tuple((s.st_dev, s.st_ino, s.st_size, s.st_ctime_ns) for s in (journal, pin))
        except OSError as error:
            raise ContractError("gateway files missing") from error

    def __exit__(self, *exc):
        self.mutex.release()

    def close(self):
        _require(self.pid == os.getpid(), "gateway cannot be inherited")
        with self.mutex:
            _require(self.active == 0, "gateway submission in progress")
            if self.fd is not None:
                os.close(self.fd)
                self.fd = None
            if self.directory is not None:
                os.close(self.directory)
                self.directory = None

    def _publish(self):
        tmp = None
        try:
            with NamedTemporaryFile(dir=self.pin.parent, delete=False) as file:
                tmp = Path(file.name)
                file.write(self.digest.hexdigest().encode())
                file.flush()
                os.fsync(file.fileno())
            tmp.replace(self.pin)
            os.fsync(self.directory)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)

    def append(self, row):
        self.failed = True
        raw = _line(row)
        try:
            _require(os.write(self.fd, raw) == len(raw), "partial gateway write")
            os.fsync(self.fd)
            self.digest.update(raw)
            self._publish()
            self.stamp = self._stamp()
        except OSError as error:
            raise ContractError("gateway commit failed") from error
        self.failed = False

    def read(self, catalog):
        self.stamp = self._stamp()
        with open(self.fd, "rb", closefd=False) as stream:
            raw = stream.read()
        self.digest = sha256(raw)
        _require(self.pin.read_bytes() == self.digest.hexdigest().encode(), "gateway watermark mismatch")
        rows = iter(raw.splitlines())
        header = json.loads(next(rows))
        _require(header["schema"] == "heart.gateway.log.v1" and _line(header["catalog"]) == _line(catalog),
                 "gateway roster mismatch")
        return map(json.loads, rows)


class DurableGateway(Gateway):
    """Dedicated single writer. Opening a missing ledger never provisions it."""

    def __init__(self, data, host, bindings, *, create=False):
        super().__init__()
        catalog = {}
        for spec, adapter in bindings:
            _require(type(spec) is ProviderSpec and callable(adapter) and spec.name not in catalog,
                     "invalid gateway roster")
            super().register(spec, _local(adapter))
            catalog[spec.name] = asdict(spec)
        _require(catalog, "empty gateway roster")
        try:
            self._lock = _Writer(data, host, catalog, create)
            try:
                if not create:
                    self._restore(self._lock.read(catalog))
            except BaseException:
                self.close()
                raise
        except OSError as error:
            raise ContractError("gateway store unavailable") from error

    def _restore(self, rows):
        for row in rows:
            if "cancel" in row:
                self._cancelled.add(row["cancel"])
            else:
                receipt = GatewayReceipt(**row)
                self._receipts[receipt.operation] = receipt
        # Intermediate receipts contain the same attempts. Charge each
        # operation only from its last durable view, including pending calls.
        for receipt in self._receipts.values():
            for attempt in receipt.attempts:
                if attempt["status"] in ("budget_exhausted", "unavailable"):
                    continue
                usage = self._usage[attempt["provider"]]
                usage["calls"] += 1
                usage["units"] += max(receipt.requested_units, attempt["used_units"] or 0)

    def register(self, spec, adapter):
        raise ContractError("gateway roster is fixed")

    def _record(self, request, attempts, status, selected=None):
        receipt = super()._record(request, attempts, status, selected)
        self._lock.append(asdict(receipt))
        return receipt

    def cancel(self, operation):
        with self._lock:
            count = len(self._cancelled)
            accepted = super().cancel(operation)
            if len(self._cancelled) != count:
                self._lock.append(dict(cancel=operation))
            return accepted

    def stop_remaining(self, **request):
        with self._lock:
            accepted = super().stop_remaining(**request)
            if accepted:
                self._lock.append(asdict(self._receipts[request["operation"]]))
            return accepted

    def submit(self, **request):
        with self._lock:
            self._lock.active += 1
        try:
            return super().submit(**request)
        finally:
            with self._lock.mutex:
                self._lock.active -= 1

    def close(self):
        self._lock.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
