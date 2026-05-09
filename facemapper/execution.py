"""Phase 4: optionally run the generated turtle script in a subprocess."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path


def run_generated_script(script_path: str | Path, *, python_executable: str | None = None) -> int:
    """
    Execute the generated file with the same Python interpreter by default.

    Returns the process exit code (0 typically means success).
    """
    exe = python_executable or sys.executable
    path = Path(script_path)
    if not path.is_file():
        raise FileNotFoundError(f"Script not found: {path}")

    env = os.environ.copy()
    # macOS Tahoe: Tcl/Tk aborts when Plist reports "16" to older-SDK binaries unless
    # compatibility shim is disabled so Tk sees the real OS version (see python/cpython#135675).
    if platform.system() == "Darwin" and "SYSTEM_VERSION_COMPAT" not in env:
        env["SYSTEM_VERSION_COMPAT"] = "0"

    result = subprocess.run([exe, str(path)], check=False, env=env)
    return result.returncode
