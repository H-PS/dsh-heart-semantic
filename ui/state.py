"""Local, ephemeral operator workspace. No Core mutation, model request or transport."""
from collections import Counter, deque
from hashlib import sha256
import json
from math import log, sqrt
from pathlib import Path
from threading import RLock
from time import time

from scripts.export_s90_matrix import ROOT, render
from s90_integrated.schema import utf16_length
from s90_lanes.integration.association import _bigrams


def unique_fields(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate field")
    return dict(pairs)


def matrix():
    raw = (ROOT / "matrix-36.json").read_bytes()
    if raw != render((ROOT / "MATRIX-36.md").read_bytes()):
        raise ValueError("stale module matrix")
    return json.loads(raw)


def _number(value, lo=1, hi=2**53 - 1):
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError("invalid integer")
    return value


def _fields(row, *keys):
    if type(row) is not dict or row.keys() != set(keys):
        raise ValueError("unexpected fields")


def _features(text):
    if type(text) is not str or not text.strip() or utf16_length(text) > 512:
        raise ValueError("expected 1..512 UTF-16 units")
    words = _bigrams(text)
    if not words:
        words = Counter(c for c in text if c.isalnum())
    if not words:
        raise ValueError("no lexical content")
    # Do not retain raw text or terms. These local features are never exported.
    return Counter({sha256(k.encode()).digest(): v for k, v in words.items()})


def _vectors(records):
    df = Counter(term for _, _, terms in records.values() for term in terms)
    idf = {k: 1 + log((1 + len(records)) / (1 + n)) for k, n in df.items()}
    for key, (_, _, counts) in records.items():
        values = {k: v * idf[k] for k, v in counts.items()}
        norm = sqrt(sum(x * x for x in values.values()))
        yield key, {k: v / norm for k, v in values.items()}


def _similarity(left, right):
    return min(1.0, sum(x * right.get(key, 0) for key, x in left.items()))


def graph(records, threshold):
    """Two fixed sign projections of normalized TF-IDF. Edges use original cosine."""
    nodes, edges, past = [], [], {}
    for i, vec in _vectors(records):
        x, y = [sum(v if k[axis] & 1 else -v for k, v in vec.items()) for axis in (0, 1)]
        version, span, _ = records[i]
        nodes.append(dict(id=i, version=version, span=span, x=round(x, 6), y=round(y, 6)))
        for j, previous in past.items():
            score = _similarity(vec, previous)
            if score > 0 and score * 100 >= threshold:
                edges.append(dict(a=j, b=i, weight=round(score, 6)))
        past[i] = vec
    return dict(nodes=nodes, edges=edges)


def pas_snapshot(view, *, expires_utc, personality=()):
    """Build a redacted export from one approved PAS window, in host-window coordinates.

    Caller owns source authorization, evidence ordinals and the earliest expiry,
    and must retire this file on withdrawal. No text, IDs or vector terms cross.
    """
    if not view["healthy"] or not view["authorized"] or view["pas"]["packet"]["status"] != "packed":
        raise ValueError("unavailable projection")
    records = {}
    for item in view["pas"]["context"]:
        turn, source = item["turn"], item["source"]
        if source != view["sources"][turn]:
            raise ValueError("wrong PAS source")
        records[turn + 1] = (source["version"], [turn, 0, utf16_length(item["text"])], _features(item["text"]))
    life = []
    pair = view["pas"]["living"]
    if pair:
        source = pair["source"]
        life.append(dict(at=source["at_utc"], version=source["version"], valence=pair["valence"],
                         life_units=utf16_length(pair["life"]), mood_units=utf16_length(pair["mood"])))
    # An explicit JSON round trip detaches all values before validation.
    snapshot = dict(schema="s90.ui.v1", expires_utc=expires_utc, personality=list(personality),
                    life=life, graph=graph(records, 20))
    return validate_snapshot(json.loads(json.dumps(snapshot, allow_nan=False)))


def validate_snapshot(data):
    """Only structured numeric metadata and a closed event vocabulary reach the browser."""
    _fields(data, "schema", "expires_utc", "graph", "personality", "life")
    if data["schema"] != "s90.ui.v1":
        raise ValueError("unknown export")
    _number(data["expires_utc"], hi=253402300799)
    g = data["graph"]
    _fields(g, "nodes", "edges")
    for rows, cap in ((g["nodes"], 64), (g["edges"], 2016), (data["life"], 256), (data["personality"], 256)):
        if type(rows) is not list or len(rows) > cap:
            raise ValueError("stream capacity")
    seen, links = set(), set()
    for node in g["nodes"]:
        _fields(node, "id", "version", "span", "x", "y")
        i = _number(node["id"])
        _number(node["version"])
        if i in seen or type(node["span"]) is not list:
            raise ValueError("node identity")
        seen.add(i)
        turn, left, right = node["span"]
        _number(turn, 0)
        _number(left, 0)
        _number(right, left + 1)
        for value in (node["x"], node["y"]):
            if type(value) not in (float, int) or not -1000 <= value <= 1000:
                raise ValueError("projection")
    for edge in g["edges"]:
        _fields(edge, "a", "b", "weight")
        a, b = sorted((_number(edge["a"]), _number(edge["b"])))
        if a == b or (a, b) in links or not {a, b} <= seen:
            raise ValueError("edge endpoints")
        links.add((a, b))
        if type(edge["weight"]) not in (float, int) or not 0 < edge["weight"] <= 1:
            raise ValueError("edge weight")
    for name in ("personality", "life"):
        last = 0
        for event in data[name]:
            if name == "personality":
                _fields(event, "at", "kind", "version", "evidence")
                if event["kind"] not in ("candidate", "review", "publish", "rollback", "retire"):
                    raise ValueError("personality event")
                _number(event["evidence"])
            else:
                _fields(event, "at", "version", "life_units", "mood_units", "valence")
                _number(event["life_units"])
                _number(event["mood_units"])
                if type(event["valence"]) not in (int, float) or not -1 <= event["valence"] <= 1:
                    raise ValueError("mood range")
            last = _number(event["at"], last, data["expires_utc"] - 1)
            _number(event["version"])
    return data


class Conflict(Exception):
    """The caller must read a fresh workspace revision."""


class Workspace:
    def __init__(self, *, edits=False, snapshot=None):
        if type(edits) is not bool or (edits and snapshot is not None):
            raise ValueError("host exports are read-only")
        self.edits = edits
        self.snapshot = Path(snapshot) if snapshot is not None else None
        self.revision = 0
        self.threshold = 20
        self._records = {}
        self._audit = deque(maxlen=256)
        self._seq = 0
        self._observed_utc = 0
        self._last_projection = None
        self._lock = RLock()

    def _record(self, action, node, result):
        self._seq += 1
        self._audit.append(dict(seq=self._seq, at=int(time()), action=action, node=node,
                                revision=self.revision, result=result))

    def _observe_clock(self):
        now = time()
        if now < self._observed_utc:
            raise ValueError("snapshot clock moved backwards")
        self._observed_utc = now
        return now

    def _data(self):
        if self.snapshot is None:
            return "local", dict(graph=graph(self._records, self.threshold), life=[], personality=[])
        try:
            self._observe_clock()
            with self.snapshot.open("rb") as stream:
                raw = stream.read(512001)
            if len(raw) > 512000:
                raise ValueError("export too large")
            data = validate_snapshot(json.loads(raw, object_pairs_hook=unique_fields))
            now = self._observe_clock()
            if any(e["at"] > now for name in ("personality", "life") for e in data[name]):
                raise ValueError("future event")
            if data["expires_utc"] > now:
                return "snapshot", data
            status = "expired"
        except (OSError, ValueError, TypeError, RecursionError):
            status = "unavailable"
        return status, dict(graph=dict(nodes=[], edges=[]), life=[], personality=[])

    def _projection(self, data):
        # Host ordinals can be reused after a snapshot replacement. A query must
        # refer to the same visible window, including expiry and source versions.
        encoded = json.dumps([self.revision, data], sort_keys=True, allow_nan=False).encode()
        return sha256(encoded).hexdigest()

    def _window(self):
        mode, data = self._data()
        projection = self._projection(data)
        if self.snapshot is not None:
            if self._last_projection is not None and self._last_projection != projection:
                self.revision += 1
                projection = self._projection(data)
                for entry in self._audit:
                    entry["node"] = None
            self._last_projection = projection
        return mode, data, projection

    def read(self):
        with self._lock:
            mode, data, projection = self._window()
            return dict(mode=mode, editable=self.edits, revision=self.revision, projection=projection,
                        threshold=self.threshold if mode == "local" else None, matrix=matrix(),
                        graph=data["graph"], life=data["life"], personality=data["personality"],
                        expires_utc=data.get("expires_utc"), audit=[dict(x) for x in self._audit])

    def change(self, row):
        """A serialized compare-and-set. Revocation deletes lexical features immediately."""
        with self._lock:
            if not self.edits:
                raise PermissionError
            if type(row) is not dict or row.get("confirm") is not True:
                raise ValueError("explicit confirmation required")
            action = row.get("action")
            if action not in ("write", "revoke", "threshold"):
                raise ValueError("unknown action")
            _fields(row, "revision", "action", "value", "confirm")
            if _number(row["revision"], 0) != self.revision:
                self._record(action, None, "stale")
                raise Conflict
            value, node = row["value"], None
            if action == "write":
                if len(self._records) >= 64:
                    raise ValueError("workspace full")
                features = _features(value)
                node = self.revision + 1
                self._records[node] = (1, [node - 1, 0, utf16_length(value)], features)
            elif action == "revoke":
                node = _number(value)
                if node not in self._records:
                    raise ValueError("missing node")
                del self._records[node]
            else:
                self.threshold = _number(value, 1, 100)
            self.revision += 1
            self._record(action, node, "applied")
            return dict(revision=self.revision)

    def query(self, row):
        with self._lock:
            _fields(row, "node", "projection")
            node = _number(row["node"])
            _, data, projection = self._window()
            if row["projection"] != projection:
                self._record("query", None, "stale")
                raise Conflict
            if not any(n["id"] == node for n in data["graph"]["nodes"]):
                raise ValueError("missing node")
            hits = [e for e in data["graph"]["edges"] if node in (e["a"], e["b"])]
            self._record("query", node, "read")
            return dict(node=node, edges=hits)
