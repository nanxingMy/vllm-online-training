"""Single-instance Web dispatch API."""

import sqlite3
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from datetime import UTC, datetime

from flask import jsonify, request

from .client import available, load_services
from .inputs import register_inputs
from .runner import run

ACTIVE = "('running','paused','stopping','exporting')"


def register_jobs(app, db, root):
    services = load_services()

    @contextmanager
    def connect():
        with closing(sqlite3.connect(db, timeout=30)) as conn, conn:
            conn.row_factory = sqlite3.Row
            yield conn

    with connect() as conn:
        conn.executescript(f"""
        CREATE TABLE IF NOT EXISTS inputs(id TEXT PRIMARY KEY,name TEXT,count INTEGER);
        CREATE TABLE IF NOT EXISTS prompts(dataset TEXT,seq INTEGER,chat TEXT,PRIMARY KEY(dataset,seq));
        CREATE TABLE IF NOT EXISTS runs(
            id TEXT PRIMARY KEY,node TEXT,dataset TEXT,name TEXT,first INTEGER,last INTEGER,
            created TEXT,status TEXT,parallel INTEGER,rate INTEGER,sent INTEGER DEFAULT 0,
            succeeded INTEGER DEFAULT 0,failed INTEGER DEFAULT 0,captured INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS results(job TEXT,seq INTEGER,rid TEXT,total INTEGER,captured INTEGER,PRIMARY KEY(job,seq));
        CREATE UNIQUE INDEX IF NOT EXISTS one_sender ON runs(node) WHERE status IN {ACTIVE};
        UPDATE runs SET status='interrupted' WHERE status IN {ACTIVE};
        """)
    register_inputs(app, connect)

    @app.get("/api/jobs")
    def jobs():
        with connect() as conn:
            history = [
                dict(row)
                for row in conn.execute("SELECT * FROM runs ORDER BY rowid DESC LIMIT 100")
            ]
            active = {r[0] for r in conn.execute(f"SELECT node FROM runs WHERE status IN {ACTIVE}")}

        def describe(name):
            service = services[name]
            status = "busy" if name in active else "idle" if available(service) else "offline"
            return dict(name=name, status=status, label=service["model"])

        with ThreadPoolExecutor(max_workers=8) as pool:
            return jsonify(nodes=list(pool.map(describe, services)), jobs=history)

    @app.post("/api/jobs")
    def submit():
        data = request.get_json()
        name = data.get("node")
        dataset = data.get("dataset")
        first, last = data.get("first"), data.get("last")
        parallel, rate = data.get("parallel", 1), data.get("rate", 0)
        if (
            not isinstance(name, str)
            or name not in services
            or not isinstance(dataset, str)
            or any(type(v) is not int for v in (first, last, parallel, rate))
            or not 1 <= parallel <= 32
            or not 0 <= rate <= 100
        ):
            return jsonify(error="请检查服务及发送参数"), 400
        key = uuid.uuid4().hex
        try:
            with connect() as conn:
                source = conn.execute("SELECT * FROM inputs WHERE id=?", (dataset,)).fetchone()
                if not source or not 1 <= first <= last <= source["count"]:
                    return jsonify(error="无效的原始数据集或分段"), 400
                conn.execute(
                    "INSERT INTO runs(id,node,dataset,name,first,last,created,status,parallel,rate) VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (
                        key,
                        name,
                        dataset,
                        source["name"],
                        first,
                        last,
                        datetime.now(UTC).isoformat(),
                        "running",
                        parallel,
                        rate,
                    ),
                )
        except sqlite3.IntegrityError:
            return jsonify(error="该模型服务已有采集任务"), 409
        threading.Thread(target=run, args=(connect, root, services[name], key), daemon=True).start()
        return jsonify(id=key), 202

    @app.post("/api/jobs/<key>/<action>")
    def control(key, action):
        transitions = {
            "pause": (("running",), "paused"),
            "resume": (("paused",), "running"),
            "stop": (("paused", "running"), "stopping"),
        }
        if action not in transitions:
            return jsonify(error="操作不存在"), 400
        before, after = transitions[action]
        with connect() as conn:
            for old in before:
                if conn.execute(
                    "UPDATE runs SET status=? WHERE id=? AND status=?", (after, key, old)
                ).rowcount:
                    return jsonify(status=after)
        return jsonify(error="任务状态已更新，请刷新"), 409

    @app.get("/api/jobs/<key>/results")
    def results(key):
        with connect() as conn:
            return jsonify(
                [
                    dict(row)
                    for row in conn.execute(
                        "SELECT seq,rid,total,captured FROM results WHERE job=? ORDER BY seq",
                        (key,),
                    )
                ]
            )
