"""Four offline checks of the private book's visibility into a group."""
from scripts.calibrate_evolution_feedback import BASE, NOW, REVIEWER, example, record
from scripts.feedback_group_cases import localize, member
from s90_lanes.evolution_batches import BatchedFeedbackEvolution


def binding(name):
    entry = member(name)
    del entry["effect_binding"]
    return entry


def roster(names=("left", "right")):
    return dict(group="review-room", members=[binding(n) for n in names])


def journal(names=("left", "right"), case="independent"):
    return {name: localize(name, example(case)) for name in names}


def revoked(rows, name, now=NOW):
    event = record(len(rows[name])+1, "undo", actor="owner", claim=7, at_utc=now)
    return {**rows, name: rows[name] + localize(name, [event])}


def private(name):
    return BatchedFeedbackEvolution(**binding(name), reviewer=REVIEWER,
                                     initial_traits=BASE["initial_traits"])


def calibration():
    # The trusted host would have delivered the newer cut to a separate
    # reader. Start a new book, as a replica opened at the old cut would.
    for case in ("complete", "stale_peer", "collision", "relabel"):
        records = journal()
        if case == "stale_peer":
            newer = revoked(records, "right")
            assert not private("right").project(newer["right"], through=15, now_utc=NOW)["pending"]
        elif case == "collision":
            records["right"][4]["evidence"] = records["left"][4]["evidence"]
        elif case == "relabel":
            assert private("left").project(records["left"], through=14, now_utc=NOW)["pending"]
            records["left"][4]["occasion"] = "elsewhere"
        rows = records["left"]
        book = private("left")
        view = book.project(rows, through=len(rows), now_utc=NOW)
        key = view["pending"][0]["id"]
        for action in ("review", "publish"):
            cmd = dict(action=action, proposal=key, reviewer=REVIEWER)
            if action == "review":
                cmd["decision"] = "approve"
            view = book.project(rows, through=len(rows), now_utc=NOW, command=cmd)
        yield case, view["current"]["revision"] == 2


if __name__ == "__main__":
    for name, published in calibration():
        print(name, "published", int(published), "expected", int(name == "complete"))
