#!/usr/bin/env python3
"""
start.py — one-command launcher that needs nothing but Python.

    python3 start.py

Creates .venv if missing, installs requirements.txt into it, makes .env from
.env.example, then starts the web UI. Use this instead of run_ui.sh if the
shell script won't run (no +x bit after unzipping, "permission denied",
"command not found", or you're on Windows).
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
PY_BIN = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(cmd, **kw):
    print("→", " ".join(str(c) for c in cmd))
    subprocess.check_call(cmd, **kw)


def main() -> int:
    if sys.version_info < (3, 9):
        print(f"Python 3.9+ required, found {sys.version.split()[0]}.")
        return 1

    if not PY_BIN.exists():
        print("→ creating .venv (one time)")
        run([sys.executable, "-m", "venv", str(VENV)])
        run([str(PY_BIN), "-m", "pip", "install", "-q", "--upgrade", "pip"])
        print("→ installing dependencies — a few minutes on the first run "
              "(torch is ~150 MB)")
        run([str(PY_BIN), "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")])

    stamp = VENV / ".req_stamp"
    req = (ROOT / "requirements.txt").read_text()
    if not stamp.exists() or stamp.read_text() != req:
        print("→ requirements changed — updating dependencies")
        run([str(PY_BIN), "-m", "pip", "install", "-q", "-r", str(ROOT / "requirements.txt")])
        stamp.write_text(req)

    env_file = ROOT / ".env"
    if not env_file.exists():
        env_file.write_text((ROOT / ".env.example").read_text())
        print("→ created .env — add your GROQ_API_KEY to it for full answers "
              "(it runs without one, in extractive mode)")

    port = os.getenv("PORT", "8000")
    print(f"\n→ starting on http://127.0.0.1:{port}")
    print("→ the FIRST run also downloads the embedding model (~90 MB); the "
          "page opens right away and shows 'warming up' until it's ready.\n")
    os.chdir(ROOT)
    return subprocess.call([str(PY_BIN), str(ROOT / "app.py")])


if __name__ == "__main__":
    sys.exit(main())
