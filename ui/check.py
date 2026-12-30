"""Exercise the offline operator endpoints. Optional real browser checks are isolated from serving."""
import argparse
from hashlib import sha256
from http.client import HTTPConnection
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from time import time

from .server import ASSETS
from .state import matrix, unique_fields
from .test_ui import projected, request, running
from scripts.export_s90_matrix import ROOT, publish_json
from scripts.replay_evolution27 import NOW, example


def evidence_path():
    manifest = (ROOT / "MATRIX-36.md").read_text(encoding="utf-8")
    links = re.findall(r"\[同版浏览器记录\]\(([^)]*)\)", manifest)
    if len(links) != 1 or not re.fullmatch(r"v3/UI100-r[1-9][0-9]*(?:-v[1-9][0-9]*)?\.json", links[0]):
        raise ValueError("expected one local browser evidence link")
    path = ROOT / links[0]
    if path.parent.is_symlink() or path.is_symlink():
        raise ValueError("unexpected evidence symlink")
    return path


def encoded(data):
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def validate_dom(name, result, browser, report):
    if not isinstance(browser, str) or not re.fullmatch(r"[0-9]+(?:\.[0-9]+){3}", browser):
        raise ValueError("missing browser version")
    expected = dict(modules=result["modules"], views=5, browser=browser, external=0, widths=[1240, 375],
                    queryChecks=5 if name == "contract" else 0,
                    draftChecks=5 if name == "isolated" else 0,
                    endRevision=4 if name == "isolated" else 0, historyRows=len(result["stages"]),
                    hiddenChecks=2 if name == "contract" else 0, lifeRows=result["life_rows"],
                    graphRows=result["graph_rows"], filters=list(result["counts"]), matrixSha256=result["markdown_sha256"])
    if encoded(report) != encoded(expected):
        raise ValueError("browser mismatch: " + name)


def verify_browser(evidence):
    live = check()
    if not isinstance(evidence, dict) or not isinstance(evidence.get("runs"), dict):
        raise ValueError("invalid evidence")
    browser = evidence.get("browser")
    expected = dict(live, browser=browser, runs={})
    for name, reference in live["runs"].items():
        run = evidence["runs"].get(name)
        if not isinstance(run, dict) or type(run.get("port")) is not int or not 1 <= run["port"] <= 65535:
            raise ValueError("missing mode or invalid port: " + name)
        validate_dom(name, reference, browser, run.get("dom"))
        expected["runs"][name] = dict(reference, port=run["port"], dom=run["dom"])
    if encoded(evidence) != encoded(expected):
        raise ValueError("stale files or inconsistent API evidence")


def check(browser=False, group=None):
    directory = Path(__file__).parent
    evidence = dict(schema="s90.ui.check.v2", browser="NOT_RUN", runs={},
                    files={file: sha256((directory / file).read_bytes()).hexdigest()
                           for file in ("__init__.py", "__main__.py", "server.py", "state.py", "app.js",
                                        "app.css", "index.html", "check.py", "browser-check.cjs", "test_ui.py")})
    with TemporaryDirectory() as temp:
        fixture = Path(temp) / "export.json"
        # Test-only PAS export with a real ledger transition for every stage.
        data = projected(expires_utc=int(time()) + 180,
                         personality=example().timeline(now_utc=NOW+3))
        fixture.write_text(json.dumps(data))
        for name, options in (("read_only", {}), ("isolated", dict(edits=True)), ("contract", dict(snapshot=fixture))):
            if group and name != group:
                continue
            with running(**options) as server:
                host, port = server.server_address
                status, observed = request(server, "/api/state")
                expected = matrix()
                if status != 200 or observed["matrix"] != expected or observed["editable"] != (name == "isolated"):
                    raise RuntimeError("state inconsistent")
                for key in ("personality","graph","life"):
                    empty = dict(nodes=[], edges=[]) if key == "graph" else []
                    if observed[key] != (data[key] if name == "contract" else empty):
                        raise RuntimeError("unexpected stream")
                for path, (asset, kind) in ASSETS.items():
                    conn = HTTPConnection(host, port, timeout=5)
                    try:
                        conn.request("GET", path)
                        response = conn.getresponse()
                        if (response.status != 200 or response.read() != (directory / asset).read_bytes()
                                or not response.getheader("Content-Type").startswith(kind)):
                            raise RuntimeError("asset mismatch")
                    finally:
                        conn.close()
                result = dict(address=host, port=port, modules=len(expected["modules"]), counts=expected["counts"],
                              markdown_sha256=expected["markdown_sha256"], assets=len(ASSETS),
                              life_rows=len(observed["life"]), graph_rows=len(observed["graph"]["nodes"]))
                events = observed["personality"]
                result.update(stages=[e["kind"] for e in events], revisions=[e["version"] for e in events],
                              references=[e["evidence"] for e in events])
                evidence["runs"][name] = result
                if browser:
                    command = ["node", str(directory / "browser-check.cjs"), f"http://{host}:{port}", name]
                    report = json.loads(subprocess.check_output(command, timeout=90), object_pairs_hook=unique_fields)
                    validate_dom(name, result, report.get("browser"), report)
                    if evidence["browser"] not in ("NOT_RUN", report["browser"]):
                        raise ValueError("browser version changed")
                    evidence["browser"] = report["browser"]
                    result["dom"] = report
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--browser", action="store_true")
    modes.add_argument("--record", action="store_true", help="create the linked report after browser verification")
    modes.add_argument("--verify", action="store_true", help="compare the linked report to current APIs and files")
    args = parser.parse_args()
    if args.verify:
        document = json.loads(evidence_path().read_bytes(), object_pairs_hook=unique_fields)
        verify_browser(document)
    else:
        document = check(args.browser or args.record)
        if args.record:
            verify_browser(document)
            publish_json(evidence_path(), encoded(document), create_only=True)
    print(encoded(document).decode(), end="")
