#!/usr/bin/env bash
# Start the Cognitive Routing & RAG web UI.
#   ./run_ui.sh        (or:  bash run_ui.sh   if you get "permission denied")
# Pure-Python alternative that always works:  python3 start.py
set -euo pipefail
cd "$(dirname "$0")"
exec python3 start.py
