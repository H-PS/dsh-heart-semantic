"""Explicit host control plane for one transition from an independently pinned catalog.

Only the trusted host can authorize a lifecycle request or replay it. A pending
record denies reads even when the three stores have returned to their old state.
Use stable private paths and keep this record outside the catalog restore set.
"""
from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path
import re
from stat import S_ISREG
from tempfile import NamedTemporaryFile

from .anchored_catalog import AnchoredCatalog, _position, _separate
from .local_catalog import _key, _require


def _pending(before, target):
    # A short write or truncated prefix cannot become a valid reader checkpoint.
    data = b"pending-v1:" + before + b":" + target
    return data + b":" + sha256(data).hexdigest().encode("ascii")


_INTENT_SIZE = len(_pending(bytes(64), bytes(64)))


def _record(path):
    try:
        info = path.lstat()
        _require(S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size in (64, _INTENT_SIZE))
        with path.open("rb") as stream:
            data = stream.read(_INTENT_SIZE + 1)
        _require(len(data) == info.st_size)
        return data
    except OSError as exc:
        raise ValueError("host record unavailable") from exc


def _predecessor(path, before):
    prior = _record(path)
    if prior != before:
        fields = prior.split(b":")
        _require(len(fields) == 4 and re.fullmatch(b"[0-9a-f]{64}", fields[2])
                 and fields[2] != before and prior == _pending(before, fields[2]))
    return prior


def _publish(path, prior, value):
    """Called only under all three write locks. Fail closed on durability errors."""
    try:
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temp = Path(stream.name)
                try:
                    _require(stream.write(value) == len(value))
                    stream.flush()
                    os.fsync(stream.fileno())
                    _require(_record(temp) == value and _record(path) == prior)
                    temp.replace(path)
                    os.fsync(directory)
                finally:
                    temp.unlink(missing_ok=True)
        finally:
            os.close(directory)
    except OSError as exc:
        raise ValueError("host publication unavailable") from exc


class _Transition(AnchoredCatalog):
    def __init__(self, path, generation, *, watermark, anchor, checkpoint_path, expected):
        super().__init__(path, generation, watermark=watermark, anchor=anchor)
        _require(type(expected) is str and re.fullmatch("[0-9a-f]{64}", expected))
        self.before = expected.encode("ascii")
        self.pin = Path(checkpoint_path).absolute()
        try:
            _separate((*self._paths, self.pin))
        except OSError as exc:
            raise ValueError("host record directory unavailable") from exc

    @contextmanager
    def _open(self, owner):
        with super()._open(owner) as db:
            _require(_position(db)[2].encode("ascii") == self.before)
            prior = _predecessor(self.pin, self.before)
            yield db
            if not db.total_changes:
                _require(prior == self.before)
                return
            target = _position(db)[2].encode("ascii")
            _require(target != self.before)
            intent = _pending(self.before, target)
            # Replay must match the recorded target. Repeat the file and
            # directory syncs even if a previous replacement is already visible.
            _require(prior == self.before or prior == intent)
            _publish(self.pin, prior, intent)
        self.finish(owner)

    def remove(self, owner, manifest):
        provider, version = _key(manifest)
        with super()._open(owner) as db:
            _require(_position(db)[2].encode("ascii") == self.before)
            handle = self._manager.resolve(manifest.capabilities[0].name, provider=provider)
            _require(handle.version == version)
        # uninstall re-enters _open and checks both the version and handle identity.
        self.uninstall(owner, handle)

    def finish(self, owner):
        """After COMMIT, reacquire the locks and confirm only this exact transition."""
        with super()._open(owner) as db:
            target = _position(db)[2]
            after = target.encode("ascii")
            _require(after != self.before)
            intent = _pending(self.before, after)
            _require(_record(self.pin) == intent)
            _publish(self.pin, intent, after)
            return target


class HostCatalogWriter:
    """A host-only writer bound to the approved starting checkpoint, without dispatch."""

    def __init__(self, path, generation, *, watermark, anchor, checkpoint_path, expected):
        self._change = _Transition(path, generation, watermark=watermark, anchor=anchor,
                                   checkpoint_path=checkpoint_path, expected=expected)

    def install(self, owner, manifest):
        return self._change.install(owner, manifest)

    def uninstall(self, owner, manifest):
        return self._change.remove(owner, manifest)

    def revoke(self, owner, manifest):
        return self._change.revoke(owner, manifest)

    def finish(self, owner):
        return self._change.finish(owner)
