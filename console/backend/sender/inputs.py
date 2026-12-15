"""Import ordered, immutable JSONL inputs independently of training manifests."""

import json
import uuid

from flask import jsonify, request


def messages(raw):
    item = json.loads(raw.decode("utf-8"))
    if not isinstance(item, dict):
        raise ValueError
    chat = item.get("messages", [dict(role="user", content=item.get("prompt"))])
    if not isinstance(chat, list) or not chat:
        raise ValueError
    result = []
    for turn in chat:
        if (
            not isinstance(turn, dict)
            or turn.get("role") not in ("system", "user", "assistant")
            or not isinstance(turn.get("content"), str)
            or not turn["content"].strip()
        ):
            raise ValueError
        result.append(dict(role=turn["role"], content=turn["content"]))
    return result


def register_inputs(app, connect):
    @app.get("/api/inputs")
    def inputs():
        with connect() as conn:
            return jsonify(
                [
                    dict(r)
                    for r in conn.execute(
                        """SELECT inputs.*,coalesce(used,0) AS sent FROM inputs LEFT JOIN
                        (SELECT dataset,count(DISTINCT seq) AS used
                         FROM runs JOIN results ON runs.id=results.job GROUP BY dataset)
                        ON inputs.id=dataset ORDER BY inputs.rowid DESC"""
                    )
                ]
            )

    @app.post("/api/inputs")
    def upload_inputs():
        request.max_content_length = 64 * 1024 * 1024
        file = request.files.get("file")
        if not file or not file.filename.endswith(".jsonl"):
            return jsonify(error="请选择 JSONL 文件"), 400
        key = uuid.uuid4().hex
        count = 0
        try:
            with connect() as conn:
                for _line, raw in enumerate(file.stream, 1):
                    if not raw.strip():
                        continue
                    count += 1
                    conn.execute(
                        "INSERT INTO prompts VALUES(?,?,?)", (key, count, json.dumps(messages(raw)))
                    )
                if not count:
                    return jsonify(error="文件为空"), 400
                conn.execute("INSERT INTO inputs VALUES(?,?,?)", (key, file.filename[:160], count))
        except (ValueError, RecursionError):
            return jsonify(error=f"第 {_line} 行需要有效的 prompt 或 messages"), 400
        return jsonify(id=key, count=count), 201
