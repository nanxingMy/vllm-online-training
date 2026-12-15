import hashlib
import json
import re
import struct
from pathlib import Path

import numpy as np
from safetensors import safe_open

from hs_capture.config import model_identifier

from .decoders import decode


def fingerprint(p):
    st = p.stat()
    return st.st_ino, st.st_size, st.st_mtime_ns


def inspect_file(p, stamp, profiles, detail=False):
    with safe_open(p, framework="np") as f:
        m = f.metadata() or {}
        if m.get("schema") != "xds-hs-assembled-1":
            raise ValueError("文件格式不匹配")
        view = f.get_slice("hidden_states")
        n, layer_count, h = view.get_shape()
        dtype = view.get_dtype()
        layers = f.get_tensor("layer_ids").tolist()
        tokens = f.get_tensor("token_ids")
        mask = f.get_tensor("computed_mask")
        if (
            min(n, layer_count, h) < 1
            or not all(type(k) is int and k > 0 for k in layers)
            or layers != sorted(layers)
            or tokens.dtype.kind not in "iu"
            or (tokens < 0).any()
            or mask.dtype.kind != "b"
            or len(set(layers)) != layer_count
            or len(layers) != layer_count
            or tokens.shape != (n,)
            or not np.array_equal(f.get_tensor("positions"), np.arange(n))
            or mask.shape != (n, layer_count)
            or not mask.all()
        ):
            raise ValueError("位置、层号或有效性校验失败")
    model = (
        Path(m["model"]).parent.name
        if re.fullmatch(r"v[0-9]+", Path(m["model"]).name) and Path(m["model"]).parent.name
        else Path(m["model"]).name
    )
    source = model_identifier(m["model"])
    prompt, reply = decode(
        tokens, profiles.get(source, profiles.get(m["model"], profiles.get(model)))
    )
    with p.open("rb") as fp:
        length = struct.unpack("<Q", fp.read(8))[0]
        start, end = json.loads(fp.read(length))["hidden_states"]["data_offsets"]
    dt = {"BF16": "<u2", "F16": "<f2", "F32": "<f4"}[dtype]
    if end - start != n * layer_count * h * np.dtype(dt).itemsize:
        raise ValueError("张量尺寸错误")
    x = np.memmap(p, dtype=dt, mode="r", offset=8 + length + start, shape=(n, layer_count, h))
    rms = np.empty((n, layer_count), dtype=np.float64)
    for i in range(0, n, 128):
        block = x[i : i + 128]
        if dtype == "BF16":
            block = (block.astype("<u4") << 16).view("<f4")
        rms[i : i + 128] = np.sqrt(np.square(block, dtype=np.float64).mean(axis=-1))
    if not np.isfinite(rms).all() or (rms == 0).any():
        raise ValueError("发现非有限值或全零向量")
    with p.open("rb") as fp:
        digest = hashlib.file_digest(fp, "sha256").hexdigest()
    if stamp != fingerprint(p):
        raise ValueError("样本已变更，请刷新")
    return dict(
        id=p.stem,
        path=p.relative_to(p.parent.parent).as_posix(),
        sha256=digest,
        model=model,
        model_source=source,
        architecture=m["architecture"],
        shape=[n, layer_count, h],
        layers=layers,
        dtype=dtype,
        size=stamp[1],
        mtime=stamp[2] // 1000000,
        prompt=prompt,
        reply=reply,
        spark=rms[:256, -1].tolist(),
    ), None if not detail else dict(
        rms=rms.tolist(),
        tokens=tokens.tolist(),
        requests=json.loads(m["request_ids"]),
    )
