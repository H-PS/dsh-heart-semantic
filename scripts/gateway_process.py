"""Local process cuts for the R41 Gateway study. Use only temp directories."""
from multiprocessing import get_context
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.gateway import ProviderResult, ProviderSpec
from s90_lanes.gateway_recovery import DurableGateway
from scripts.replay_gateway_stops import require

_REQUEST = dict(operation="op", scope="private", input_digest="1"*64, requested_units=5,
                providers=("first", "second"))
_CUTS = {
    # effects on disk, charged attempts, status, known cost
    "cancel": ([], 0, "cancelled", None),
    "reserved": ([], 1, "unknown", None),
    "first": (["first"], 1, "unknown", None),
    "stopped": (["first"], 1, "unknown", None),
    "fallback": (["first", "second"], 2, "unknown", None),
    "settled": (["first", "second"], 2, "degraded", 5),
    "torn": ([], 0, None, None),
}


def _child(fn, *args):
    worker = get_context("fork").Process(target=fn, args=args)
    worker.start()
    try:
        worker.join(10)
        require(worker.exitcode == 41, "unexpected process exit")
    finally:
        if worker.is_alive():
            worker.kill()
            worker.join()
        worker.close()


def _open(root, callback, create=False):
    bindings = [(ProviderSpec(name, 1, 1, 5), lambda req, n=name: callback(n, req))
                for name in _REQUEST["providers"]]
    return DurableGateway(root / "data", root / "host", bindings, create=create)


def _cut(root, cut):
    def respond(name, req):
        with (root / "effects").open("a") as stream:
            stream.write(name + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        if cut == "stopped":
            require(writer.stop_remaining(**req), "stop missed")
            os._exit(41)
        if cut == "first" or (name == "second" and cut == "fallback"):
            os._exit(41)
        if name == "first":
            return ProviderResult("failed", 2, True, 2)
        return ProviderResult("completed", 4, True, 3)

    writer = _open(root, respond, True)
    if cut == "cancel":
        require(writer.cancel("op"), "pre-cancel missed")
        os._exit(41)
    if cut == "reserved":
        record = writer._record

        def cut_after_reservation(*args):
            receipt = record(*args)
            if receipt.calls == 1 and receipt.status == "unknown":
                os._exit(41)
            return receipt

        with patch.object(writer, "_record", cut_after_reservation):
            writer.submit(**_REQUEST)
    if cut == "torn":
        with patch.object(writer._lock, "_publish", lambda: os._exit(41)):
            writer.submit(**_REQUEST)
    result = writer.submit(**_REQUEST)
    require(cut == "settled" and result["cost_units"] == 5, "settlement missed")
    os._exit(41)


def _inherited(writer):
    try:
        writer.submit(**_REQUEST)
    except ContractError as error:
        require("inherited" in str(error), "unrelated inheritance failure")
        os._exit(41)


def crash_controls():
    results = {}
    for cut, (effects, calls, status, fee) in _CUTS.items():
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("data", "host"):
                (root / name).mkdir()
            log = root / "effects"
            log.touch()
            _child(_cut, root, cut)
            observed = log.read_text().splitlines()
            require(observed == effects, "wrong pre-crash effects")
            repeats = []
            try:
                reader = _open(root, lambda name, req: repeats.append(name))
            except ContractError as error:
                require(cut == "torn" and "watermark" in str(error), "unexpected restore refusal")
                results[cut] = "refused"
                continue
            with reader:
                if cut == "reserved":
                    _child(_inherited, reader)
                    results["inherited"] = "refused"
                receipt = reader.submit(**_REQUEST)
                require(receipt == reader.submit(**_REQUEST) and repeats == [], "reissued after exit")
                require((receipt["status"], receipt["calls"], receipt["cost_units"]) == (status, calls, fee),
                        "receipt changed after exit")
                blocked = receipt.get("blocked_fallbacks", [])
                require(blocked == (["second"] if cut == "stopped" else []), "lost stop boundary")
                for index, name in enumerate(_REQUEST["providers"]):
                    count = int(index < calls)
                    require(reader.usage()[name] == dict(calls=count, units=count * 5), "lost reservation")
                results[cut] = dict(effects=observed, calls=calls, status=status, fee=fee, blocked=blocked)
    return results
