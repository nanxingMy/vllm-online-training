"""Build an incremental OCI archive against an existing containerd image."""

import gzip
import hashlib
import io
import json
import runpy
import subprocess
import tarfile
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
base = "swr.cn-southwest-2.myhuaweicloud.com/dataartsfabric/xds:master_bnt3_deepseek.20261207180827.BNT3.x86_64"
digest = "sha256:a7c04d5318c3ca6d3205d89002d6624490d24ed0e247550c6267f50b3b959aa6"
ctr = ["ctr", "-n", "k8s.io"]


def get(d):
    data = subprocess.check_output(ctr + ["content", "get", d])
    if "sha256:" + hashlib.sha256(data).hexdigest() != d:
        raise ValueError("Base image digest mismatch")
    return json.loads(data)


def add(t, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    t.addfile(info, io.BytesIO(data))


def blob(t, data, kind):
    if not isinstance(data, bytes):
        data = json.dumps(data, separators=(",", ":")).encode()
    h = hashlib.sha256(data).hexdigest()
    add(t, "blobs/sha256/" + h, data)
    return {"mediaType": kind, "size": len(data), "digest": "sha256:" + h}


def declare_capture_env(cfg):
    """Match the Dockerfile while retaining inherited image settings."""
    env = cfg.setdefault("config", {}).setdefault("Env", [])
    names = {item.partition("=")[0] for item in env}
    for key in ("VLLM_HS_DIR", "VLLM_HS_LAYERS"):
        if key not in names:
            env.append(key + "=")


def main():
    manifest = get(digest)
    cfg = get(manifest["config"]["digest"])
    declare_capture_env(cfg)
    packaging = runpy.run_path(str(ROOT / "xds/prepare_package.py"))
    paths = (*packaging["REGISTRIES"], packaging["FRONTEND"], *packaging["SERVING"])
    probe = """
import json
import sys
from pathlib import Path
from importlib.metadata import distribution

root = Path(distribution("vllm-xds-patch").locate_file(""))
print(json.dumps([str(root), {name: (root / name).read_text() for name in sys.argv[1:] if (root / name).is_file()}]))
"""
    response = subprocess.check_output(
        ctr
        + [
            "run",
            "--rm",
            base,
            "hs-read-" + uuid.uuid4().hex,
            "python3",
            "-B",
            "-c",
            probe,
            *map(str, paths),
        ]
    )
    location, sources = json.loads(response)
    root = Path(location)
    if not root.is_absolute() or ".." in root.parts:
        raise ValueError("Invalid XDS package location")
    files = packaging["overlay"]({Path(p): s.encode() for p, s in sources.items()})
    prefix = root.relative_to(root.anchor)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as layer:
        for relative, data in files.items():
            add(layer, (prefix / relative).as_posix(), data)
    raw = buf.getvalue()
    h = hashlib.sha256(raw).hexdigest()
    name = "localhost/xds:hs-" + h[:10]
    cfg["rootfs"]["diff_ids"].append("sha256:" + h)
    cfg.setdefault("history", []).append({"created_by": "XDS online native aux capture"})
    with tarfile.open("hs-delta.tar", "w") as t:
        manifest["layers"].append(
            blob(
                t, gzip.compress(raw, mtime=0), "application/vnd.docker.image.rootfs.diff.tar.gzip"
            )
        )
        manifest["config"] = blob(t, cfg, manifest["config"]["mediaType"])
        ref = blob(t, manifest, manifest["mediaType"])
        ref["annotations"] = {
            "io.containerd.image.name": name,
            "org.opencontainers.image.ref.name": name.split(":")[-1],
        }
        add(t, "oci-layout", b'{"imageLayoutVersion":"1.0.0"}')
        add(t, "index.json", json.dumps({"schemaVersion": 2, "manifests": [ref]}).encode())
    subprocess.run(ctr + ["images", "import", "hs-delta.tar"], check=True)
    Path("IMAGE").write_text(name + "\n")
    print(name, ref["digest"])


if __name__ == "__main__":
    main()
