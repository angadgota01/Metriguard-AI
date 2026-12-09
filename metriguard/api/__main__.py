"""``python -m metriguard.api`` - serve the API and web client."""

from __future__ import annotations

import argparse
import os

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the MetriGuard web application.")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    parser.add_argument("--reload", action="store_true", help="Auto-reload on code changes (development).")
    args = parser.parse_args()
    uvicorn.run("metriguard.api.app:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
