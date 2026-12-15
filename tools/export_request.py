"""Export the aligned prefix using the response ID and usage.total_tokens."""

import argparse
import re
from pathlib import Path

from assemble import assemble

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("response_id")
    parser.add_argument("total_tokens", type=int)
    args = parser.parse_args()
    req = args.response_id
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,160}", req) or args.total_tokens < 2:
        parser.error("Expected valid XDS response id and total_tokens >= 2")
    out = args.root / "verified"
    out.mkdir(exist_ok=True)
    dest = out / (req + ".safetensors")
    assemble(args.root / "spool", [], args.total_tokens - 1, dest, response_id=req)
    print(dest.relative_to(args.root))
