"""Entrypoint for local use and WSGI."""

import os
import sys
from pathlib import Path

from waitress import serve

if __package__:
    from .backend import create_app
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from console.backend import create_app

app = create_app()
if __name__ == "__main__":
    serve(app, host="127.0.0.1", port=int(os.getenv("HS_PORT", "8765")), threads=4)
