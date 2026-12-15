# Regression: ISSUE-002 — questions asked while the model was loading each loaded it again (4 loads, 27 s answers)
# Found by /qa on 2026-11-27
# Report: .gstack/qa-reports/qa-report-cognitive-rag-2026-11-27.md
import threading
import time

import phase1_router
import pipeline


def _race(module, cache_attr, builder_attr, getter, monkeypatch):
    calls = []

    def slow_build():
        calls.append(1)
        time.sleep(0.3)
        return object()

    monkeypatch.setattr(module, cache_attr, None)
    monkeypatch.setattr(module, builder_attr, slow_build)
    results = []
    threads = [threading.Thread(target=lambda: results.append(getter())) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return calls, results


def test_persona_index_built_once_under_concurrent_first_use(warm, monkeypatch):
    calls, results = _race(phase1_router, "_index_cache", "_build_index", phase1_router._get_index, monkeypatch)
    assert len(calls) == 1 and len(results) == 6 and len(set(map(id, results))) == 1


def test_knowledge_index_built_once_under_concurrent_first_use(warm, monkeypatch):
    calls, results = _race(pipeline, "_kb_cache", "_build_kb_index", pipeline._get_kb_index, monkeypatch)
    assert len(calls) == 1 and len(results) == 6 and len(set(map(id, results))) == 1
