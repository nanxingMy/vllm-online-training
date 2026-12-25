import json
import os
import re
import sqlite3
import time
import uuid
from contextlib import closing
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

from flask import Flask, abort, jsonify, request

from hs_capture.control import capture_status

from .decoders import profiles_from_env
from .samples import fingerprint, inspect_file
from .sender import register_jobs


def create_app(*, root=None, state=None, profiles=None):
    app = Flask(__name__, static_folder=str(Path(__file__).resolve().parents[1] / "static"))
    app.config.update(MAX_CONTENT_LENGTH=1024 * 1024, TRUSTED_HOSTS=["localhost", "127.0.0.1"])
    app.json.ensure_ascii = False
    STATE = Path(state or os.getenv("HS_STATE", Path.home() / ".local/share/hs-console"))
    ROOT = Path(root or os.getenv("HS_ROOT", STATE / "hidden-states")).resolve()
    profiles = profiles_from_env(STATE) if profiles is None else profiles
    STATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    DB = STATE / "console.db"
    with closing(sqlite3.connect(DB)) as db, db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS reviews (id TEXT PRIMARY KEY, status TEXT, note TEXT);
        CREATE TABLE IF NOT EXISTS datasets (id TEXT PRIMARY KEY, manifest TEXT);
        """)

    @app.after_request
    def headers(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'"
        )
        return response

    @app.before_request
    def guard():
        if (
            request.method == "POST"
            and request.endpoint != "upload_inputs"
            and not isinstance(request.get_json(), dict)
        ):
            abort(400)

    @app.get("/api/capture", defaults={"enable": None})
    @app.post("/api/capture/start", defaults={"enable": True})
    @app.post("/api/capture/stop", defaults={"enable": False})
    def capture(enable):
        try:
            status = capture_status(ROOT, enable)
            if enable is not None:
                generation = status["generation"]
                deadline = time.monotonic() + 2
                while status["state"] in {"starting", "stopping"} and time.monotonic() < deadline:
                    time.sleep(0.1)
                    status = capture_status(ROOT)
                    if status["generation"] != generation:
                        return jsonify(status), 409
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return jsonify(error=str(exc)), 503
        code = 200
        if status["state"] == "unavailable":
            code = 503
        elif enable is not None and status["state"] in {"partial", "starting", "stopping"}:
            code = 202
        return jsonify(status), code

    @app.get("/")
    def home():
        return app.send_static_file("index.html")

    def sample_file(sid):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,160}", sid):
            abort(400)
        p = ROOT / "verified" / (sid + ".safetensors")
        if p.is_symlink() or not p.is_file() or not p.resolve().is_relative_to(ROOT):
            abort(404)
        return p

    @lru_cache(maxsize=512)
    def summary(p, stamp):
        return inspect_file(p, stamp, profiles)[0]

    def read(sid, detail=False):
        p = sample_file(sid)
        try:
            if detail:
                item, values = inspect_file(p, fingerprint(p), profiles, True)
                return dict(values, sha256=item["sha256"])
            return summary(p, fingerprint(p))
        except Exception as exc:
            abort(422, description=str(exc)[:150])

    @app.get("/api/samples")
    def index():
        with closing(sqlite3.connect(DB)) as conn, conn:
            reviews = {
                key: (status, note) for key, status, note in conn.execute("SELECT * FROM reviews")
            }
        items, errors = [], []
        for p in (ROOT / "verified").glob("*.safetensors"):
            try:
                s = read(p.stem)
                status, note = reviews.get(s["sha256"], ("pending", ""))
                items.append(dict(s, status=status, note=note))
            except Exception as e:
                errors.append(dict(id=p.name, reason=str(e)[:150]))
        return jsonify(
            items=sorted(items, key=lambda s: -s["mtime"]),
            errors=errors,
            root=".",
            available=(ROOT / "verified").is_dir(),
        )

    @app.get("/api/samples/<sid>")
    def detail(sid):
        return jsonify(read(sid, True))

    @app.post("/api/samples/<sid>/review")
    def review(sid):
        data = request.get_json()
        s = read(sid)
        if data.get("sha256") != s["sha256"]:
            abort(409)
        if (
            data.get("status") not in ("pending", "approved", "excluded")
            or not isinstance(data.get("note", ""), str)
            or len(data.get("note", "")) > 500
        ):
            abort(400)
        with closing(sqlite3.connect(DB)) as conn, conn:
            conn.execute(
                "INSERT OR REPLACE INTO reviews VALUES(?,?,?)",
                (s["sha256"], data["status"], data.get("note", "")),
            )
        return jsonify(ok=True)

    def manifest(key):
        with closing(sqlite3.connect(DB)) as conn, conn:
            row = conn.execute("SELECT manifest FROM datasets WHERE id=?", (key,)).fetchone()
        if not row:
            abort(404)
        return json.loads(row[0])

    @app.get("/api/datasets")
    def datasets():
        with closing(sqlite3.connect(DB)) as conn, conn:
            return jsonify(
                [
                    json.loads(r[0])
                    for r in conn.execute("SELECT manifest FROM datasets ORDER BY rowid DESC")
                ]
            )

    @app.post("/api/datasets")
    def create():
        body = request.get_json()
        if not isinstance(body.get("name"), str):
            abort(400)
        name, ids = body.get("name", "").strip(), body.get("samples", {})
        if not 1 <= len(name) <= 80 or not isinstance(ids, dict) or not ids:
            abort(400)
        files = []
        with closing(sqlite3.connect(DB)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            for sid, digest in ids.items():
                s = read(sid)
                if (
                    s["sha256"] != digest
                    or not conn.execute(
                        "SELECT 1 FROM reviews WHERE id=? AND status='approved'", (digest,)
                    ).fetchone()
                ):
                    abort(409)
                if files and any(
                    s[k] != files[0][k] for k in ("model_source", "architecture", "dtype", "layers")
                ):
                    abort(422)
                if files and s["shape"][1:] != files[0]["shape"][1:]:
                    abort(422)
                files.append(
                    {
                        k: s[k]
                        for k in (
                            "id",
                            "path",
                            "sha256",
                            "model",
                            "architecture",
                            "model_source",
                            "shape",
                            "layers",
                            "dtype",
                            "size",
                        )
                    }
                )
            key = uuid.uuid4().hex
            doc = dict(
                id=key,
                name=name,
                created=datetime.now(UTC).isoformat(),
                schema="hs-manifest-1",
                path_base="HS_ROOT",
                samples=files,
            )
            conn.execute(
                "INSERT INTO datasets VALUES(?,?)",
                (key, json.dumps(doc, ensure_ascii=False)),
            )
        return jsonify(doc), 201

    @app.get("/api/datasets/<key>/manifest")
    def download(key):
        doc = manifest(key)
        response = jsonify(doc)
        response.headers["Content-Disposition"] = f'attachment; filename="hs-{doc["id"]}.json"'
        return response

    register_jobs(app, DB, ROOT)
    return app
