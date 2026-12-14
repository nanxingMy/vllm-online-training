"""Strict export by exact worker request IDs and expected processed length."""
import argparse
import json
import os
import tempfile
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file


def assemble(root, ids, length, output):
    parts = []
    contract = None
    for path in root.rglob("*.safetensors"):
        with safe_open(path, framework="pt") as f:
            meta = f.metadata() or {}
            if meta.get("schema") != "xds-hs-1":
                continue
            for i, rid in enumerate(json.loads(meta["request_ids"])):
                if rid not in ids:
                    continue
                a,b = f.get_tensor("offsets")[i:i+2].tolist()
                if a == b:
                    continue
                part = {k:f.get_slice(k)[a:b] for k in
                        ("token_ids","positions","hidden_states","computed_mask")}
                key = (meta["architecture"], meta["model"], meta["layers"],
                       part["hidden_states"].dtype, part["hidden_states"].shape[1:])
                if contract is not None and key != contract:
                    raise ValueError("Inconsistent model/layers/dtype/shape")
                contract = key
                parts.append(part)
    if not parts:
        raise ValueError("No matching chunks")
    result = {k:torch.cat([p[k] for p in parts]) for k in parts[0]}
    order = result["positions"].argsort()
    if not torch.equal(result["positions"][order],torch.arange(length)):
        raise ValueError("Missing, overlapping or unexpected token positions")
    if not result["computed_mask"].all():
        raise ValueError("Partial replay rows cannot form a complete sample")
    result = {k:v[order] for k,v in result.items()}
    result["layer_ids"] = torch.tensor(json.loads(contract[2]))
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as f:
        tmp = f.name
    try:
        save_file(result,tmp,metadata=dict(model=contract[1],architecture=contract[0],
                                        request_ids=json.dumps(ids),schema="xds-hs-assembled-1"))
        os.replace(tmp,output)
    finally:
        Path(tmp).unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("length",type=int)
    p.add_argument("request_ids",nargs="+")
    args = p.parse_args()
    assemble(args.root,args.request_ids,args.length,args.output)
