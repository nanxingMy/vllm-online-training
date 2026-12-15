"""Generate reversible JSON patches for inactive Ray worker groups, dry-run only."""

import argparse
import json
import subprocess
from pathlib import Path


def patches(cluster, groups, container, image, root, layers):
    """Require an exact match and guard against concurrent template changes."""
    if not root.is_absolute() or root == root.parent or not groups or not image.strip():
        raise ValueError("Specify worker groups, an image and an absolute data directory")
    missing = set(groups)
    ops, undo = [], []
    for i, group in enumerate(cluster["spec"]["workerGroupSpecs"]):
        name = group["groupName"]
        if name not in missing:
            continue
        missing.remove(name)
        if group.get("maxReplicas") != 0 or group.get("replicas", 0) != 0:
            raise ValueError(f"Expected inactive worker group {name}")
        path = f"/spec/workerGroupSpecs/{i}"
        spec = group["template"]["spec"]
        matches = [(j, c) for j, c in enumerate(spec["containers"]) if c["name"] == container]
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous container in {name}")
        j, target = matches[0]
        base = path + "/template/spec"
        worker = f"{base}/containers/{j}"
        guard = [
            dict(op="test", path=path + "/groupName", value=name),
            dict(op="test", path=path + "/maxReplicas", value=0),
            dict(op="test", path=worker + "/name", value=container),
        ]
        ops.extend(guard)
        undo.extend(guard)
        changes = [
            (
                base,
                spec,
                "volumes",
                [dict(name="hs-sfs", hostPath=dict(path=str(root), type="Directory"))],
            ),
            (worker, target, "volumeMounts", [dict(name="hs-sfs", mountPath=str(root))]),
            (
                worker,
                target,
                "env",
                [
                    dict(name="VLLM_HS_DIR", value=str(root)),
                    dict(name="VLLM_HS_LAYERS", value=layers),
                ],
            ),
        ]
        for prefix, obj, key, extra in changes:
            old = obj.get(key, [])
            if any(
                a["name"] == b["name"]
                or ("mountPath" in b and a.get("mountPath") == b["mountPath"])
                for a in old
                for b in extra
            ):
                raise ValueError(f"Conflicting {key} in {name}")
            field = f"{prefix}/{key}"
            if key in obj:
                ops.append(dict(op="test", path=field, value=old))
            ops.append(dict(op="add", path=field, value=old + extra))
            undo.append(dict(op="test", path=field, value=old + extra))
            undo.append(
                dict(op="replace", path=field, value=old)
                if key in obj
                else dict(op="remove", path=field)
            )
        for patch, before, after in [(ops, target["image"], image), (undo, image, target["image"])]:
            patch.extend(
                [
                    dict(op="test", path=worker + "/image", value=before),
                    dict(op="replace", path=worker + "/image", value=after),
                ]
            )
    if missing:
        raise ValueError(f"Unknown groups {sorted(missing)}")
    ops.insert(
        0,
        dict(
            op="test",
            path="/metadata/resourceVersion",
            value=cluster["metadata"]["resourceVersion"],
        ),
    )
    return ops, undo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["namespace", "cluster", "container", "image", "layers"]:
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--group", action="append", required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    cmd = ["kubectl", "-n", args.namespace]
    name = "raycluster/" + args.cluster
    obj = json.loads(subprocess.check_output([*cmd, "get", name, "-o", "json"]))
    ops, undo = patches(obj, args.group, args.container, args.image, args.root, args.layers)
    subprocess.run(
        [*cmd, "patch", name, "--type=json", "--patch", json.dumps(ops), "--dry-run=server"],
        check=True,
    )
    for filename, patch in [("deploy.json", ops), ("rollback.json", undo)]:
        Path(filename).write_text(json.dumps(patch, indent=2) + "\n")


if __name__ == "__main__":
    main()
