"""Causal mention proposals for an event role, using original UTF-16 spans."""

from .mentions import augment
from .api import link_mentions

__all__ = ["augment", "link_mentions"]
