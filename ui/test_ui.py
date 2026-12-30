"""Local HTTP boundary, deletion, host expiry and live PAS projections."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from http.client import HTTPConnection
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest import TestCase
from unittest.mock import patch

from s90_lanes.affect.test_pas import observed, project, rows, session
from .server import serve
from .state import Conflict, Workspace, matrix, pas_snapshot, validate_snapshot


def change(action, value, revision=0):
    return dict(action=action, value=value, confirm=True, revision=revision)


def projected(*, personality=(), expires_utc=7200):
    messages = rows("我买了咖啡。", "我订了咖啡。", "我喝了咖啡。")
    live = session()
    project(live, messages[:1])
    project(live, messages[:2])
    view = project(live, messages, activities=[observed()])
    return pas_snapshot(view, expires_utc=expires_utc, personality=personality)


@contextmanager
def running(**options):
    with serve(0, **options) as server:
        worker = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        worker.start()
        try:
            yield server
        finally:
            server.shutdown()
            worker.join()


def request(server, path, body=None, **headers):
    conn = HTTPConnection(*server.server_address, timeout=5)
    try:
        if body is None:
            conn.request("GET", path, headers=headers)
        else:
            values = {"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{server.server_port}"}
            payload = body if isinstance(body, bytes) else json.dumps(body).encode()
            conn.request("POST", path, payload, {**values, **headers})
        reply = conn.getresponse()
        return reply.status, json.load(reply)
    finally:
        conn.close()


class StateTest(TestCase):
    def test_contract_check_reads_the_evolution_journal(self):
        from .check import check
        contract = check(group="contract")["runs"]["contract"]
        self.assertEqual(contract["stages"], ["candidate", "review", "publish", "retire", "rollback"])
        self.assertEqual(contract["revisions"], [1, 1, 2, 2, 3])
        self.assertEqual(contract["references"], [1, 2, 3, 4, 4])

    def test_real_pas_snapshot_has_only_derived_metadata(self):
        data = projected()
        self.assertEqual(len(data["graph"]["nodes"]), 2)
        self.assertEqual(len(data["graph"]["edges"]), 1)
        self.assertEqual(data["life"][0]["valence"], .375)
        self.assertEqual(data["personality"], [])
        for key in ("咖啡", "心情", "thread", "voice", "user", "text", "request_json", "life.experienced"):
            self.assertNotIn(key, json.dumps(data, ensure_ascii=False))
        self.assertEqual(data, projected())

    def test_reject_unbound_graph_and_unapproved_fields(self):
        for edit in (lambda d: d.update(extra="hidden"), lambda d: d["life"][0].update(text="hidden"),
                     lambda d: d["graph"]["nodes"][0].update(span=[0, 2, 2]),
                     lambda d: d["graph"]["edges"][0].update(a=17),
                     lambda d: d["graph"]["edges"][0].update(weight=float("nan")),
                     lambda d: d["personality"].append(dict(at=1, version=1, kind="unreviewed", evidence=2)),
                     lambda d: d["life"][0].update(version=True)):
            data = projected()
            edit(data)
            with self.assertRaises(ValueError):
                validate_snapshot(data)

    def test_revoke_and_parameter_change_affect_search(self):
        w = Workspace(edits=True)
        w.change(change("write", "🙂分享咖啡"))
        w.change(change("write", "分享咖啡杯", 1))
        self.assertEqual(w.read()["graph"]["nodes"][0]["span"], [0, 0, 6])
        self.assertEqual(len(w.query({"node": 1, "projection": w.read()["projection"]})["edges"]), 1)
        w.change(change("threshold", 100, 2))
        self.assertEqual(w.query({"node": 1, "projection": w.read()["projection"]})["edges"], [])
        w.change(change("revoke", 1, 3))
        self.assertNotIn(1, w._records)
        with self.assertRaises(ValueError):
            w.query({"node": 1, "projection": w.read()["projection"]})
        with self.assertRaises(Conflict):
            w.change(change("write", "分享咖啡"))
        self.assertEqual(w.revision, 4)
        self.assertNotIn("分享", json.dumps(w.read(), ensure_ascii=False))
        self.assertEqual(w.read()["audit"][-1]["result"], "stale")

    def test_capacity_and_atomic_revision(self):
        w = Workspace(edits=True)
        def write(_):
            try:
                return w.change(change("write", "雨天"))
            except Conflict:
                return None
        with ThreadPoolExecutor(4) as pool:
            self.assertEqual(sum(r is not None for r in pool.map(write, range(12))), 1)
        for revision in range(1, 64):
            w.change(change("write", "雨天", revision))
        with self.assertRaises(ValueError):
            w.change(change("write", "雨天", 64))
        self.assertEqual(w.revision, 64)
        self.assertEqual(len(w.read()["graph"]["edges"]), 2016)

    def test_snapshot_is_read_only_expires_and_fails_closed(self):
        with TemporaryDirectory() as folder:
            f = Path(folder) / "host.json"
            f.write_text(json.dumps(projected()))
            with self.assertRaises(ValueError):
                Workspace(snapshot=f, edits=True)
            w = Workspace(snapshot=f)
            with patch("ui.state.time", return_value=5400):
                self.assertEqual(w.read()["mode"], "snapshot")
                self.assertEqual(len(w.query({"node": 1, "projection": w.read()["projection"]})["edges"]), 1)
                with self.assertRaises(PermissionError):
                    w.change(change("revoke", 1))
            for now, status in ((7200, "expired"), (100, "unavailable")):
                with patch("ui.state.time", return_value=now):
                    self.assertEqual(w.read()["mode"], status)
                    self.assertEqual(w.read()["life"], [])
                    with self.assertRaises(ValueError):
                        w.query({"node": 1, "projection": w.read()["projection"]})
            f.unlink()
            self.assertEqual(w.read()["graph"]["nodes"], [])

    def test_same_ordinal_cannot_cross_export_versions(self):
        with TemporaryDirectory() as folder, patch("ui.state.time", return_value=5400):
            path = Path(folder) / "window.json"
            data = projected()
            path.write_text(json.dumps(data))
            w = Workspace(snapshot=path)
            query = dict(node=1, projection=w.read()["projection"])
            data["graph"]["nodes"][1]["version"] += 1
            path.write_text(json.dumps(data))
            with self.assertRaises(Conflict):
                w.query(query)
            self.assertEqual(w.read()["audit"][-1]["result"], "stale")

    def test_invalid_matrix_never_served(self):
        with TemporaryDirectory() as tmp, patch("ui.state.ROOT", Path(tmp)):
            (Path(tmp) / "matrix-36.json").write_text("{}")
            (Path(tmp) / "MATRIX-36.md").write_text("no rows")
            with self.assertRaises(ValueError):
                matrix()


class SnapshotWindowTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "snapshot.json"
        clock = patch("ui.state.time", return_value=5400)
        self.clock = clock.start()
        self.addCleanup(clock.stop)
        self.original = json.dumps(projected())
        self.path.write_text(self.original)
        self.workspace = Workspace(snapshot=self.path)
        self.query = dict(node=1, projection=self.workspace.read()["projection"])

    def test_rewound_clock_does_not_reopen_expired_window(self):
        self.clock.return_value = 7200
        self.assertEqual(self.workspace.read()["mode"], "expired")
        self.clock.return_value = 6400
        self.assertEqual(self.workspace.read()["mode"], "unavailable")
        with self.assertRaises(Conflict):
            self.workspace.query(self.query)
        self.clock.return_value = 7200
        self.assertEqual(self.workspace.read()["mode"], "expired")
        self.path.write_text(json.dumps(projected(expires_utc=8000)))
        self.assertEqual(self.workspace.read()["mode"], "snapshot")

    def test_unreadable_file_cannot_hide_the_time_seen_during_query(self):
        self.clock.return_value = 7200
        self.path.write_text("{")
        with self.assertRaises(Conflict):
            self.workspace.query(self.query)
        self.path.write_text(self.original)
        self.clock.return_value = 7199
        view = self.workspace.read()
        self.assertEqual(view["graph"], dict(nodes=[], edges=[]))
        self.assertEqual(view["life"], [])

    def test_query_stays_invalid_after_a_gap_and_identical_restore(self):
        self.path.unlink()
        self.assertEqual(self.workspace.read()["mode"], "unavailable")
        self.path.write_text(self.original)
        with self.assertRaises(Conflict):
            self.workspace.query(self.query)
        fresh = self.workspace.read()["projection"]
        self.assertNotEqual(fresh, self.query["projection"])
        self.assertEqual(self.workspace.read()["projection"], fresh)
        self.assertEqual(len(self.workspace.query(dict(node=1, projection=fresh))["edges"]), 1)

    def test_replacing_window_detaches_ordinals_without_erasing_audit(self):
        self.workspace.query(self.query)
        first = self.workspace.read()["audit"][0]
        self.assertEqual(first["node"], 1)
        replacement = projected()
        replacement["graph"]["nodes"][0]["version"] += 1
        self.path.write_text(json.dumps(replacement))
        with self.assertRaises(Conflict):
            self.workspace.query(self.query)
        view = self.workspace.read()
        self.assertEqual(view["audit"][0], dict(first, node=None))
        self.assertEqual(view["audit"][1]["result"], "stale")
        self.workspace.query(dict(node=1, projection=view["projection"]))
        self.assertEqual([row["node"] for row in self.workspace.read()["audit"]], [None, None, 1])
        self.path.write_text(self.original)
        with self.assertRaises(Conflict):
            self.workspace.query(self.query)
        self.assertTrue(all(row["node"] is None for row in self.workspace.read()["audit"]))


class BrowserEvidenceTests(TestCase):
    def test_archive_must_match_live_api_files_and_all_three_modes(self):
        from .check import check, verify_browser
        live = check()
        archive = deepcopy(live)
        archive["browser"] = "100.0.0.0"
        for name, run in archive["runs"].items():
            contract = name == "contract"
            run["dom"] = dict(browser=archive["browser"], modules=36, views=5, external=0,
                              widths=[1240, 375], filters=list(run["counts"]), historyRows=len(run["stages"]),
                              lifeRows=int(contract), graphRows=2 if contract else 0, hiddenChecks=2 if contract else 0,
                              queryChecks=5 if contract else 0,
                              draftChecks=5 if name == "isolated" else 0,
                              endRevision=4 if name == "isolated" else 0, matrixSha256=run["markdown_sha256"])
        with patch("ui.check.check", return_value=live):
            verify_browser(archive)
            for mutate in (lambda doc: doc["files"].clear(), lambda doc: doc["runs"].pop("read_only"),
                           lambda doc: doc["runs"]["isolated"].update(address="0.0.0.0"),
                           lambda doc: doc["runs"]["contract"].update(port=False),
                           lambda doc: doc["runs"]["contract"]["dom"].update(matrixSha256="0" * 64),
                           lambda doc: doc["runs"]["contract"]["dom"].update(hiddenChecks=0),
                           lambda doc: doc["runs"]["contract"]["dom"].update(queryChecks=4),
                           lambda doc: doc["runs"]["isolated"]["dom"].update(draftChecks=4),
                           lambda doc: doc["runs"]["isolated"]["dom"].update(external=1),
                           lambda doc: doc["runs"]["read_only"]["dom"].update(external=False)):
                changed = deepcopy(archive)
                mutate(changed)
                with self.assertRaises(ValueError):
                    verify_browser(changed)

    def test_module_count_alone_cannot_certify_browser_coverage(self):
        from .check import check
        incomplete = json.dumps(dict(browser="100.0.0.0", modules=36, views=5)).encode()
        with patch("ui.check.subprocess.check_output", return_value=incomplete), self.assertRaises(ValueError):
            check(browser=True, group="contract")

    def test_revision_within_a_run_keeps_old_record_and_local_link_rules(self):
        from .check import evidence_path
        from scripts.export_s90_matrix import publish_json
        with TemporaryDirectory() as directory, patch("ui.check.ROOT", Path(directory)):
            base = Path(directory) / "v3"
            base.mkdir()
            old = base / "UI100-r66.json"
            old.write_bytes(b"{}")
            manifest = Path(directory) / "MATRIX-36.md"
            link = "[同版浏览器记录](v3/UI100-r66-v2.json)"
            manifest.write_text(link)
            target = evidence_path()
            self.assertEqual(target, base / "UI100-r66-v2.json")
            publish_json(target, b'{"version":2}', create_only=True)
            with self.assertRaises(FileExistsError):
                publish_json(target, b"{}", create_only=True)
            self.assertEqual(old.read_bytes(), b"{}")
            self.assertEqual(target.read_bytes(), b'{"version":2}')
            for suffix in ("-v", "-v0", "-v02", "-v2-v3", "-v../2", "-v２"):
                manifest.write_text(link.replace("-v2", suffix))
                with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                    evidence_path()
            manifest.write_text(link + link.replace("-v2", ""))
            with self.assertRaises(ValueError):
                evidence_path()
            manifest.write_text(link.replace("-v2", "-v3"))
            (base / "UI100-r66-v3.json").symlink_to(old)
            with self.assertRaises(ValueError):
                evidence_path()

    def test_missing_ambiguous_and_nonlocal_record_paths_are_rejected(self):
        from .check import evidence_path
        with TemporaryDirectory() as directory, patch("ui.check.ROOT", Path(directory)):
            manifest = Path(directory) / "MATRIX-36.md"
            link = "[同版浏览器记录](v3/UI100-r33.json)"
            for invalid in ("", link + link, link.replace("v3/", "../"), link.replace("-r33", "-other")):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    manifest.write_text(invalid)
                    evidence_path()
            manifest.write_text(link)
            self.assertEqual(evidence_path(), Path(directory) / "v3/UI100-r33.json")


class HTTPTest(TestCase):
    def test_default_read_only_and_loopback(self):
        with running() as server:
            self.assertEqual(server.server_address[0], "127.0.0.1")
            status, data = request(server, "/api/state")
            self.assertEqual(status, 200)
            self.assertEqual(data["matrix"], matrix())
            self.assertFalse(data["editable"])
            self.assertFalse(data["audit"] or data["life"] or data["personality"] or data["graph"]["nodes"])
            self.assertEqual(request(server, "/api/change", change("write", "红茶"))[0], 403)
            self.assertEqual(request(server, "/state.py")[0], 404)
            self.assertEqual(request(server, "/api/state", Host="other")[0], 403)

    def test_authorized_isolated_edits_and_bad_values(self):
        with running(edits=True) as server:
            path = "/api/change"
            valid = change("write", "绿茶")
            for fields in ({"Origin":"null"}, {"Origin":"http://example.invalid"},
                           {"Sec-Fetch-Site":"cross-site"}, {"Host":"other"}):
                self.assertEqual(request(server, path, valid, **fields)[0], 403)
            for bad in (dict(valid, confirm=1), dict(valid, revision=False), dict(valid, action="dispatch"),
                        change("threshold", 0), change("threshold", 101), change("threshold", True),
                        change("write", "🌻" * 257), change("write", " "), change("write", "\ud800"),
                        change("revoke", 1), dict(valid, extra="hidden"), b'{"a":1,"a":2}', b'[]'):
                self.assertEqual(request(server, path, bad)[0], 400)
            self.assertEqual(request(server, path, valid), (200, {"revision":1}))
            self.assertEqual(request(server, path, valid)[0], 409)
            self.assertEqual(request(server, "/api/query", {"node":1, "projection":server.workspace.read()["projection"]}), (200, {"node":1,"edges":[]}))
            self.assertEqual(request(server, path, change("revoke", 1, 1))[0], 200)
            self.assertEqual(request(server, "/api/query", {"node":1, "projection":server.workspace.read()["projection"]})[0], 400)
            self.assertEqual(request(server, "/api/state")[1]["graph"]["nodes"], [])
