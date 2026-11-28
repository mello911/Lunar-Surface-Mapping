"""Launch the local Interactive Engine Viewer (Step 01) on 127.0.0.1."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
_REPO_ROOT = Path(__file__).resolve().parent.parent

if os.environ.get("PYTHONPATH"):
    if _SCRIPT_DIR in sys.path:
        sys.path.remove(_SCRIPT_DIR)
        sys.path.append(_SCRIPT_DIR)
elif sys.version_info[:2] == (3, 15):
    _py315_pkg = _REPO_ROOT / "cmake-build-py315/python"
    if _py315_pkg.is_dir():
        sys.path.insert(0, str(_py315_pkg))

from lunar_viewer.__main__ import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
