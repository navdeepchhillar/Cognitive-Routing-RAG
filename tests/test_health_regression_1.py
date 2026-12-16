# Regression: ISSUE-005 — on Vercel /api/health never reported embeddings_ready (background warm-up
# thread is frozen once a serverless response is sent), so the UI's Ask button stayed on "Loading…".
# Found by /qa on 2026-11-27 (live check of cognitive-routing-rag.vercel.app)
# Report: .gstack/qa-reports/qa-report-cognitive-rag-2026-11-27.md
import threading

import app as app_module


def test_health_reports_ready_without_background_thread(warm, monkeypatch):
    # Simulate a fresh serverless instance: nothing warmed in app state, and threads never get to run.
    monkeypatch.setattr(app_module, "_state", {"ready": False, "error": None, "started": False})

    class FrozenThread:
        def __init__(self, *a, **k):
            pass

        def start(self):
            pass   # a serverless host freezes it after the response

    monkeypatch.setattr(threading, "Thread", FrozenThread)
    body = app_module.health()
    assert body["embeddings_ready"] is True and body["embeddings_error"] is None
