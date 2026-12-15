"""Configuration independent of Torch, the serving framework and the model."""

import hashlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path


def model_identifier(source: str) -> str:
    """Keep local model directories private while distinguishing equal model names."""
    path = Path(source)
    if not path.is_absolute():
        return source
    digest = hashlib.sha256(source.encode()).hexdigest()
    name = path.name
    if name.startswith("v") and name[1:].isdigit() and path.parent.name:
        name = f"{path.parent.name}/{name}"
    return f"local-{digest}/{name}"


def resolve_layers(spec: str | None, depth: int) -> tuple[int, ...]:
    """Return sorted, one-based auxiliary boundaries for a model of any depth."""
    if depth < 1:
        raise ValueError("Model depth must be positive")
    if spec is None:
        return (8, 16, 26) if depth >= 26 else (depth,)
    layers = []
    for part in spec.split(","):
        part = part.strip()
        if part == "last":
            layers.append(depth)
        elif part.startswith("last:"):
            count = int(part[5:])
            if not 1 <= count <= depth:
                raise ValueError(f"Expected last:N with N in 1..{depth}")
            layers.extend(range(depth - count + 1, depth + 1))
        else:
            layers.append(int(part))
    if len(set(layers)) != len(layers) or not all(1 <= i <= depth for i in layers):
        raise ValueError(f"Expected unique layers in 1..{depth}")
    return tuple(sorted(layers))


@dataclass(frozen=True)
class CaptureConfig:
    root: Path
    layers: tuple[int, ...]
    batches: int = 16
    max_bytes: int = 2**31
    overflow: str = "block"
    marked_only: bool = False

    def __post_init__(self):
        if self.marked_only and self.overflow != "drop":
            raise ValueError("Marked capture requires nonblocking drop mode")
        if not self.root.is_absolute():
            object.__setattr__(self, "root", self.root.absolute())
        if self.batches < 1 or self.max_bytes < 1 or self.overflow not in {"drop", "block"}:
            raise ValueError("Invalid capture queue capacity or overflow policy")

    @classmethod
    def from_env(cls, root: Path, depth: int) -> "CaptureConfig":
        marked = os.getenv("VLLM_HS_MARKED_ONLY", "0")
        if marked not in ("0", "1"):
            raise ValueError("VLLM_HS_MARKED_ONLY must be 0 or 1")
        if "${" in str(root):
            raise ValueError("Expand VLLM_HS_DIR before deployment")
        overflow = os.getenv("VLLM_HS_OVERFLOW", "drop")
        if overflow == "block":
            logging.getLogger(__name__).warning(
                "Ignoring block mode for online capture; dropping on overflow"
            )
            overflow = "drop"
        return cls(
            root,
            resolve_layers(os.getenv("VLLM_HS_LAYERS") or None, depth),
            int(os.getenv("VLLM_HS_MAX_BATCHES", "16")),
            int(os.getenv("VLLM_HS_MAX_BYTES", str(2**31))),
            overflow,
            marked == "1",
        )
