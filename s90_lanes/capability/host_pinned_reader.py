"""Opt-in catalog reader for a host with an independently retained checkpoint.

Only the trusted host supplies stable paths. It serializes lifecycle changes
and atomically replaces its independent checkpoint after each confirmation.
No caller-supplied callbacks run while the catalog transaction is held.
"""
from pathlib import Path
from stat import S_ISREG

from .anchored_catalog import AnchoredCatalog, _position, _separate
from .local_catalog import _require


def _verify_checkpoint(path, fingerprint):
    try:
        info = path.lstat()
        # Single ordinary file. Do not open an alias of a locked database.
        _require(S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size == 64)
        with path.open("rb") as pin:
            value = pin.read(65)
    except OSError as exc:
        raise ValueError("host checkpoint unavailable") from exc
    _require(value == fingerprint.encode("ascii"))


class HostPinnedReader(AnchoredCatalog):
    """Use the host's restart checkpoint at each access, including dispatch."""

    def __init__(self, path, generation, *, watermark, anchor, checkpoint_path):
        super().__init__(path, generation, watermark=watermark, anchor=anchor)
        self._checkpoint_path = Path(checkpoint_path).absolute()
        try:
            _separate((*self._paths, self._checkpoint_path))
        except OSError as exc:
            raise ValueError("host checkpoint directory unavailable") from exc

    @classmethod
    def restore(cls, path, generation, owner, *, expected, watermark, anchor, checkpoint_path):
        _require(type(expected) is str and len(expected) == 64)
        reader = cls(path, generation, watermark=watermark, anchor=anchor,
                     checkpoint_path=checkpoint_path)
        _require(reader.checkpoint(owner) == expected)
        return reader

    def _snapshot(self, db, owner):
        # _open clears outstanding previews if verification fails. The three
        # write locks stay held through the last step of a successful call.
        state = super()._snapshot(db, owner)
        _verify_checkpoint(self._checkpoint_path, _position(db)[2])
        return state

    def _read_only(self, *args, **kwargs):
        raise ValueError("lifecycle changes require the host writer")

    install = uninstall = revoke = _read_only
