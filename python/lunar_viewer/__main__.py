"""Run the local Engine 01 workstation application server via `python -m lunar_viewer`."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if not os.environ.get("PYTHONPATH") and sys.version_info[:2] == (3, 15):
    _py315_pkg = _REPO_ROOT / "cmake-build-py315/python"
    if _py315_pkg.is_dir() and str(_py315_pkg) not in sys.path:
        sys.path.insert(0, str(_py315_pkg))

from lunar_viewer import create_viewer_server, default_viewer_config  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Start the local Lunar Surface Mapping Engine 01 workstation server (127.0.0.1 only)."
    )
    parser.add_argument("--port", type=int, default=8765, help="Local TCP port on 127.0.0.1 (default: 8765).")
    args = parser.parse_args(argv)

    config = default_viewer_config(port=args.port)
    server = create_viewer_server(config)
    print(f"Lunar Surface Mapping — Engine 01 Viewer running at {server.base_url}", flush=True)
    print("Bound exclusively to 127.0.0.1. Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down local viewer server...", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
