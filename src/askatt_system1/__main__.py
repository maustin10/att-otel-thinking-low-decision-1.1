"""Run with ``python -m askatt_system1``."""

from __future__ import annotations

import os

import uvicorn


def main() -> None:
    uvicorn.run(
        "askatt_system1.app:app",
        host=os.environ.get("ASKATT_HOST", "127.0.0.1"),
        port=int(os.environ.get("ASKATT_PORT", "8000")),
        access_log=os.environ.get("ASKATT_ACCESS_LOG", "0") == "1",
        reload=False,
    )


if __name__ == "__main__":
    main()
