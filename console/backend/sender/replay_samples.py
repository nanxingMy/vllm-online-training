"""Match completed replays by token content and the effective capture configuration."""

import hashlib
import json
import logging
import re
from dataclasses import dataclass

from safetensors import SafetensorError, safe_open

log = logging.getLogger(__name__)
_RESULT = re.compile(r"replay_([a-f0-9]{32})(?:_([a-f0-9]{64}))?\.safetensors")


@dataclass(frozen=True)
class ReplaySample:
    key: str
    tokens: list[int]
    layers: tuple[int, ...]
    digest: str

    @classmethod
    def from_record(cls, key, record, layers):
        prompt = record["prompt_token_ids"]
        output = record["output_token_ids"]
        # Keep the prompt/answer boundary even if the combined token stream is identical.
        identity = [record["model"], record["version"], prompt, output, layers]
        digest = hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()
        return cls(key, prompt + output, layers, digest)

    @property
    def filename(self):
        return f"replay_{self.key}_{self.digest}.safetensors"

    def matches(self, path):
        """Check the small tensors only. Full verification happens before atomic publication."""
        if path.is_symlink() or not path.is_file():
            return False
        try:
            with safe_open(path, framework="pt") as sample:
                return (
                    (sample.metadata() or {}).get("schema") == "xds-hs-assembled-1"
                    and tuple(sample.get_tensor("layer_ids").tolist()) == self.layers
                    and sample.get_tensor("token_ids").tolist() == self.tokens
                )
        except (SafetensorError, FileNotFoundError, TypeError):
            return False


def verified_index(root, layers, stop):
    """Index published results before dispatch, including older UUID-only filenames."""
    results = {}
    for path in (root / "verified").glob("replay_*.safetensors"):
        if stop.is_set():
            break
        match = _RESULT.fullmatch(path.name)
        if not match or path.is_symlink():
            continue
        key, digest = match.groups()
        if digest is None:
            source = root / "dataset" / f"{key}.json"
            if source.is_symlink() or not source.is_file():
                continue
            try:
                record = json.loads(source.read_text())
                digest = ReplaySample.from_record(key, record, layers).digest
            except (FileNotFoundError, ValueError, KeyError, TypeError):
                log.warning("Cannot identify legacy replay %s", key)
                continue
        results.setdefault(digest, []).append(path)
    return results
