"""Export the aligned prefix using the response ID and usage.total_tokens."""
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
    keep = result["positions"] < length
    result = {k:v[keep] for k,v in result.items()}
    order = result["positions"].argsort()
    if not torch.equal(result["positions"][order],torch.arange(length)):
        raise ValueError("Missing, overlapping or unexpected token positions")
    if not result["computed_mask"].all():
        raise ValueError("Partial replay rows cannot form a complete sample")
    result = {k:v[order] for k,v in result.items()}
    result["layer_ids"] = torch.tensor(json.loads(contract[2]))
    x = result["hidden_states"]
    if not torch.isfinite(x).all() or not x.abs().sum(-1).gt(0).all():
        raise ValueError("Invalid hidden states")
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as f:
        tmp = f.name
    try:
        save_file(result,tmp,metadata=dict(model=contract[1],architecture=contract[0],
                                        request_ids=json.dumps(ids),schema="xds-hs-assembled-1"))
        os.replace(tmp,output)
    finally:
        Path(tmp).unlink(missing_ok=True)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("response_id")
    parser.add_argument("total_tokens",type=int)
    args=parser.parse_args()
    req=args.response_id
    if not req.isalnum() or args.total_tokens < 2:
        parser.error("Expected alphanumeric XDS response id and total_tokens >= 2")
    ids=set()
    for f in (args.root/"spool").glob("*/*.safetensors"):
        with safe_open(f,framework="pt") as h:
            ids.update(i for i in json.loads(h.metadata()["request_ids"])
                       if i==req or i.startswith(req+"-"))
    out=args.root/"verified"
    out.mkdir(exist_ok=True)
    dest=out/(req+".safetensors")
    assemble(args.root/"spool",sorted(ids),args.total_tokens-1,dest)
    print(dest)
