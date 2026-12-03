"""Environment bootstrap for TabPFN 3.5 (package ``tabpfn==10.3.0``).

The main venv ships ``tabpfn 8.0.3`` (used elsewhere in the repo), so the
newer package that supports the v3.5 checkpoint is installed into an isolated,
git-ignored overlay directory (``.venv/tabpfn10_overlay``) and prepended to
``sys.path`` only by research code that calls :func:`activate`.

The Prior Labs API key is read from ``tabpfn_key.txt`` (git-ignored) into the
``TABPFN_TOKEN`` environment variable *in-process*. It is never printed,
logged or written anywhere else.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
OVERLAY_DIR = REPO_ROOT / ".venv" / "tabpfn10_overlay"
KEY_FILE = REPO_ROOT / "tabpfn_key.txt"
MODEL_VERSION = "v3.5"


def _load_token() -> None:
    if os.environ.get("TABPFN_TOKEN"):
        return
    if not KEY_FILE.exists():
        raise FileNotFoundError("tabpfn_key.txt not found at repo root")
    token = KEY_FILE.read_text(encoding="utf-8").strip()
    if not token:
        raise ValueError("tabpfn_key.txt is empty")
    os.environ["TABPFN_TOKEN"] = token


def activate() -> str:
    """Put the tabpfn 10.x overlay first on sys.path and load the token.

    Must be called before ``import tabpfn``. Returns the imported version.
    """
    if "tabpfn" in sys.modules:
        import tabpfn  # noqa: PLC0415

        return getattr(tabpfn, "__version__", "unknown")
    if not OVERLAY_DIR.exists():
        raise FileNotFoundError(
            f"TabPFN overlay missing: pip install --target {OVERLAY_DIR} "
            "--no-deps tabpfn==10.3.0 safetensors 'skrub>=0.7,<0.11'"
        )
    sys.path.insert(0, str(OVERLAY_DIR))
    os.environ.setdefault("TABPFN_NO_BROWSER", "1")
    os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
    _load_token()
    from importlib.metadata import version  # noqa: PLC0415

    import tabpfn  # noqa: F401, PLC0415

    try:
        return version("tabpfn")
    except Exception:  # noqa: BLE001
        return "unknown"
