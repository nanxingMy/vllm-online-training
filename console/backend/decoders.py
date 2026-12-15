"""Optional, local tokenizer profiles keyed by model identifier."""

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from tokenizers import Tokenizer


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


@dataclass(frozen=True)
class Profile:
    tokenizer: str
    user: str
    assistant: str
    end: str
    think_start: str = "<think>"
    think_end: str = "</think>"

    def __post_init__(self):
        if not all(isinstance(v, str) and v for v in vars(self).values()):
            raise ValueError("Profile values must be nonempty strings")

    def extract(self, text: str) -> tuple[str, str]:
        _, found, turn = text.rpartition(self.user)
        prompt, sep, reply = turn.partition(self.assistant)
        if not found or not sep:
            return "", ""
        reply = reply.partition(self.end)[0]
        if self.think_end in reply:
            reply = reply.rpartition(self.think_end)[2]
        if self.think_start in reply:
            reply = ""
        return prompt.strip(), reply.strip()


@lru_cache(maxsize=4)
def tokenizer(path: str):
    return Tokenizer.from_file(path)


def profiles_from_env(state: Path) -> dict[str, Profile]:
    if path := os.getenv("HS_PROFILES"):
        profiles = json.loads(Path(path).read_text(encoding="utf-8"))
        return {model_identifier(model): Profile(**values) for model, values in profiles.items()}
    if model := os.getenv("HS_MODEL"):
        return {
            model_identifier(model): Profile(
                str(os.getenv("HS_TOKENIZER", state / "tokenizer.json")),
                "<｜User｜>",
                "<｜Assistant｜>",
                "<｜end▁of▁sentence｜>",
            )
        }
    return {}


def decode(tokens, profile: Profile | None) -> tuple[str, str]:
    if profile and Path(profile.tokenizer).is_file():
        try:
            return profile.extract(
                tokenizer(profile.tokenizer).decode(tokens.tolist(), skip_special_tokens=False)
            )
        except Exception:
            logging.getLogger(__name__).warning("Text preview unavailable", exc_info=True)
    return "", ""
