"""JSON-safe mention candidates for integration, before joint ranking."""
from __future__ import annotations

from link87 import _candidate_links
from .mentions import augment


def link_mentions(turns: list[dict], predicate: list[int] | tuple[int, int, int],
                  role: str, *, base_rows: list[dict] | dict | None = None) -> list[dict]:
    """Propose actor or theme links for one [turn, UTF-16 start, end) predicate.

    Return the link87 pool in order, then up to 32 additional mention88
    proposals from the last four turns. These are unscored candidates.
    Each span indexes its own original turn. Optional mention_span identifies
    the current role's pronoun. No raw text or context escapes.
    """
    return _candidate_links(turns, predicate, role, base_rows, augment=augment)
