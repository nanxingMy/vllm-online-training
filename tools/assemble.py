"""Strict export by exact worker request IDs and expected processed length."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


class IncompleteLayerCoverage(ValueError):
    """Every token is present, but some requested layer outputs were not computed."""


def assemble(
    root: Path,
    ids: list[str],
    length: int,
    output: Path,
    *,
    response_id: str | None = None,
    paths: list[Path] | None = None,
) -> None:
    """Assemble exact worker IDs, or resolve an XDS response and crop speculative tails."""
    if length < 1 or (not ids and not response_id):
        raise ValueError("Expected a positive length and request identifiers")
    matched = set()
    parts = []
    contract = None
    for path in paths if paths is not None else root.rglob("*.safetensors"):
        with safe_open(path, framework="pt") as f:
            meta = f.metadata() or {}
            if meta.get("schema") != "xds-hs-1":
                continue
            request_ids = json.loads(meta["request_ids"])
            for i, rid in enumerate(request_ids):
                if rid not in ids and not (
                    response_id and (rid == response_id or rid.startswith(response_id + "-"))
                ):
                    continue
                matched.add(rid)
                offsets = f.get_tensor("offsets").tolist()
                if (
                    len(offsets) != len(request_ids) + 1
                    or offsets[0] != 0
                    or offsets[-1] != f.get_slice("hidden_states").get_shape()[0]
                    or any(a > b for a, b in zip(offsets, offsets[1:]))
                ):
                    raise ValueError("Invalid offsets")
                a, b = offsets[i : i + 2]
                if a == b:
                    continue
                part = {
                    k: f.get_slice(k)[a:b]
                    for k in ("token_ids", "positions", "hidden_states", "computed_mask")
                }
                shape = part["hidden_states"].shape
                layers = json.loads(meta["layers"])
                if (
                    len(shape) != 3
                    or not layers
                    or any(type(layer) is not int or layer < 1 for layer in layers)
                    or layers != sorted(set(layers))
                    or part["computed_mask"].dtype != torch.bool
                    or part["hidden_states"].dtype
                    not in (torch.float32, torch.float16, torch.bfloat16)
                    or any(
                        part[k].dtype not in (torch.int32, torch.int64)
                        for k in ("positions", "token_ids")
                    )
                    or (part["token_ids"] < 0).any()
                    or shape[:2] != (b - a, len(layers))
                    or f.get_tensor("layer_ids").tolist() != layers
                    or part["computed_mask"].shape != shape[:2]
                    or any(part[k].shape != (b - a,) for k in ("positions", "token_ids"))
                ):
                    raise ValueError("Invalid layer metadata or tensor shape")
                key = (
                    meta["architecture"],
                    meta["model"],
                    meta["layers"],
                    part["hidden_states"].dtype,
                    part["hidden_states"].shape[1:],
                )
                if contract is not None and key != contract:
                    raise ValueError("Inconsistent model/layers/dtype/shape")
                contract = key
                parts.append(part)
    if not set(ids).issubset(matched):
        raise ValueError("Missing worker request IDs")
    if not parts:
        raise ValueError("No matching chunks")
    result = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    if response_id:
        keep = result["positions"] < length
        result = {k: v[keep] for k, v in result.items()}
    order = result["positions"].argsort()
    if not torch.equal(result["positions"][order], torch.arange(length)):
        raise ValueError("Missing, overlapping or unexpected token positions")
    if not result["computed_mask"].all():
        raise IncompleteLayerCoverage("Partial replay rows cannot form a complete sample")
    result = {k: v[order] for k, v in result.items()}
    result["layer_ids"] = torch.tensor(json.loads(contract[2]))
    x = result["hidden_states"]
    if not torch.isfinite(x).all() or not x.abs().sum(-1).gt(0).all():
        raise ValueError("Invalid hidden states")
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as f:
        tmp = f.name
    try:
        save_file(
            result,
            tmp,
            metadata=dict(
                model=contract[1],
                architecture=contract[0],
                request_ids=json.dumps(sorted(matched)),
                schema="xds-hs-assembled-1",
            ),
        )
        os.replace(tmp, output)
    finally:
        Path(tmp).unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("length", type=int)
    p.add_argument("request_ids", nargs="+")
    args = p.parse_args()
    assemble(args.root, args.request_ids, args.length, args.output)
