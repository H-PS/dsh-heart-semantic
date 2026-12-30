"""Opt-in local draft edits. A conversational choice is never an approval.

The host serializes complete deliveries, supplies an independent grant and
shows the exact private review before calling confirm. Every begin, including
an invalid or repeated delivery, retires the previous choice and approval.
"""
from contextlib import contextmanager
from dataclasses import dataclass, field
import re
from threading import Lock

from s90_integrated.schema import ContractError, utf16_offsets
from s90_lanes.behavior import BehaviorSession, operation_id
from s90_lanes.capability.local_draft import DraftGrant, LocalDraftRuntime
from s90_lanes.capability.runtime import Principal, Target
from s90_lanes.integration.focus import _journal
from s90_lanes.integration.views import _freeze


_EDIT = re.compile(
    r"(?:请|麻烦)(?:你)?(?:把|将)本地草稿[ 　]*(?P<target>[a-z][a-z0-9_]{0,47})[ 　]*"
    r"(?:的内容)?(?P<verb>改成|改为|替换为|替换成)[：:]?[ 　]*"
    r"(?:(?P<corner>「)|“)(?P<body>[^「」“”]{1,4096})(?(corner)」|”)[。.]?"
)


@dataclass(frozen=True, slots=True, eq=False)
class DraftReview:
    operation: str
    target: Target
    deadline_utc: int
    body: str = field(repr=False)


def _proposal(view, messages):
    if "tool_restriction" in view:
        return None
    shadow = view["shadow"]
    text = shadow["pas"]["current"]["text"]
    match = _EDIT.fullmatch(text)
    if not match or not match["body"].strip():
        return None
    turn = len(shadow["sources"]) - 1
    if any(link["content"][0] == turn for link in shadow["report_links"]):
        return None
    journal, _ = _journal(messages, view["scope"])
    current = journal[-1]
    if ("reply_to" in current or "expires_at" in current or not current.get("allow_context")
            or current.get("world", "conversation") != "conversation"
            or current.get("text") != text or any(current[key] != value for key, value in view["source"].items())):
        return None
    offsets = utf16_offsets(text)

    def span(group):
        return [turn, offsets[match.start(group)], offsets[match.end(group)]]

    operation = operation_id(view["scope"], view["source"], text)
    edit = dict(operation=operation, target=match["target"], target_span=span("target"), body_span=span("body"))
    choice = _freeze(dict(view, acts=["tool_request"], reason="separate_permission_required",
                          evidence=[dict(act="tool_request", span=span("verb"))], local_edit=edit))
    return choice, operation, match["target"], match["body"]


class DraftBehaviorSession:
    """Single-writer handoff from PAS to the built-in private draft tool only."""

    def __init__(self, *, drafts, scope, self_speaker, **options):
        if type(drafts) is not LocalDraftRuntime:
            raise ContractError("expected the local draft tool")
        self._owner = Principal(self_speaker, scope)
        self._drafts = drafts
        self._session = BehaviorSession(scope=scope, self_speaker=self_speaker, **options)
        self._lock = Lock()
        self._proposal = self._preview = self._review = self._confirmation = None

    @contextmanager
    def _serial(self):
        if not self._lock.acquire(blocking=False):
            raise ContractError("serialize draft choices and approvals")
        try:
            yield
        finally:
            self._lock.release()

    def _retire(self):
        self._proposal = self._review = self._confirmation = None
        if self._preview is not None:
            receipt = self._drafts.cancel(self._owner, self._preview.operation)
            self._preview = None
            return receipt

    def cancel(self):
        with self._serial():
            return self._retire()

    def begin(self, messages, *, activities, profiles, now_utc):
        with self._serial():
            try:
                self._retire()
            finally:
                if self._preview is not None:
                    pas = self._session._pas
                    try:
                        pas._observe_control(messages, activities, now_utc)
                    finally:
                        pas._packer.observe(profiles, pas._living._now)
            view = self._session.begin(messages, activities=activities, profiles=profiles, now_utc=now_utc)
            if view is not None:
                self._proposal = _proposal(view, messages)
            return self._proposal[0] if self._proposal else view

    def preview(self, choice, grant, *, deadline_utc):
        with self._serial():
            if self._proposal is None or self._proposal[0] is not choice:
                raise ContractError("expected current draft choice")
            _, operation, name, body = self._proposal
            if type(grant) is not DraftGrant or grant.target.name != name:
                raise ContractError("wrong draft grant")
            self._preview = self._drafts.preview(self._owner, grant, operation,
                                                 deadline_utc=deadline_utc, body=body)
            self._proposal = None
            self._review = DraftReview(operation, grant.target, deadline_utc, body)
            return self._review

    def confirm(self, review):
        """Trusted host callback only; never derive consent from a chat message."""
        with self._serial():
            if self._review is None or review is not self._review or self._confirmation is not None:
                raise ContractError("expected current unconfirmed review")
            self._confirmation = self._drafts.confirm(self._owner, self._preview)

    def execute(self, review):
        """Consume approval once. Inspect or reconcile an unknown operation by ID."""
        with self._serial():
            if self._confirmation is None or review is not self._review:
                raise ContractError("current draft approval required")
            confirmation = self._confirmation
            self._review = self._confirmation = None
            receipt = self._drafts.execute(self._owner, confirmation)
            self._preview = None
            return receipt
