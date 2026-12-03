"""Windowless launcher for Gemma Notes Assistant (double-click without Command Prompt)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PYW = ROOT / ".venv" / "Scripts" / "pythonw.exe"


def main() -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    # If launched with a global Python instead of .venv, re-launch inside .venv cleanly.
    if VENV_PYW.exists() and Path(sys.executable).resolve() != VENV_PYW.resolve():
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        subprocess.Popen([str(VENV_PYW), "-m", "assistant.desktop"], cwd=str(ROOT), creationflags=flags)
        return

    try:
        from assistant.desktop import main as launch_desktop
    except ImportError:
        import tkinter as tk
        from tkinter import messagebox

        r = tk.Tk()
        r.withdraw()
        messagebox.showerror(
            "Setup needed",
            "Virtual environment (.venv) is not set up yet.\n\n"
            "Run this once in PowerShell:\n"
            "powershell -ExecutionPolicy Bypass -File .\\run.ps1 -App",
        )
        r.destroy()
        return

    os.chdir(ROOT)
    launch_desktop()


if __name__ == "__main__":
    main()
