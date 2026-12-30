"""Recover one private draft transition when a relay reply was lost."""

from .local_draft import DraftReceipt, _verified_body
from .pinned_draft import PinnedDraftRuntime
from .quarantine import RecoveryError
from .runtime import Principal, Target


def reconcile_transition(drafts: PinnedDraftRuntime, owner: Principal, base: Target,
                         *, generation: str) -> DraftReceipt | None:
    """Return the actual writer or outstanding claim at the specified base.

    The host must retain the original generation and target independently.
    None means no outstanding claim or successor at this version. It says
    nothing about cancellation of any particular request. Use the operation
    in the result for attribution, never a guess from text or timestamps.
    """
    if (type(drafts) is not PinnedDraftRuntime or type(base) is not Target
            or type(generation) is not str):
        raise ValueError("expected a pinned draft, generation and original target")
    with drafts._transaction(owner) as (db, doc, now):
        if (generation != doc["generation"] or base.space != owner.space
                or base.name != doc["name"] or base.version > doc["version"]):
            raise ValueError("wrong draft position")
        _verified_body(db, base.version)
        # Cancelled claims can share the same version, text and approval time.
        rows = db.execute("""SELECT * FROM calls WHERE version=?
                             AND status IN ('unknown','verified_local') LIMIT 2""",
                          (base.version,)).fetchall()
        if len(rows) > 1:
            raise RecoveryError("ambiguous draft transition")
        if base.version == doc["version"]:
            if db.execute("SELECT 1 FROM revisions WHERE version>?", (base.version,)).fetchone():
                raise RecoveryError("revision beyond draft head")
            if not rows:
                return None
        elif not rows:
            raise RecoveryError("missing draft transition")

        row, = rows
        op = row["operation"]
        if row["confirmed"] is None or row["claimed"] is None:
            raise RecoveryError("unclaimed draft transition")
        if row["status"] == "unknown" and base.version < doc["version"]:
            # _receipt rechecks the operation, successor and stored body before
            # this transaction can commit the settlement and the new keeper.
            db.execute("UPDATE calls SET status='verified_local',settled=? WHERE operation=?",
                       (now, op))
        return drafts._receipt(db, owner, doc, op)
