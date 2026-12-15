"""Shared fixtures. Run the suite with:  .venv/bin/python -m pytest -q"""
import os
import sys
from pathlib import Path

# Same native-library settings app.py applies, before torch / faiss are imported.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

# Read the real key once (for the opt-in live test), then strip all keys so every other
# test is deterministic and never spends OpenRouter credits.
from dotenv import dotenv_values  # noqa: E402

_REAL_ENV = dotenv_values(ROOT / ".env") if (ROOT / ".env").exists() else {}
LIVE_OPENROUTER_KEY = (_REAL_ENV.get("OPENROUTER_API_KEY") or "").strip()
if LIVE_OPENROUTER_KEY.startswith("your_"):
    LIVE_OPENROUTER_KEY = ""
LIVE_OPENROUTER_MODEL = (_REAL_ENV.get("OPENROUTER_MODEL") or "").strip()

KEY_VARS = ("OPENROUTER_API_KEY", "OPENROUTER_MODEL", "GROQ_API_KEY", "GROQ_MODEL")


@pytest.fixture(autouse=True)
def no_llm_keys(monkeypatch):
    for k in KEY_VARS:
        monkeypatch.setenv(k, "")   # set to empty so app.py's load_dotenv() cannot fill them in
    monkeypatch.setenv("WEB_SEARCH", "0")   # no live network in tests (test_web.py stubs it)
    yield


@pytest.fixture(scope="session")
def warm():
    import pipeline
    pipeline.warm_up()
    return pipeline


@pytest.fixture(scope="session")
def client(warm):
    from fastapi.testclient import TestClient
    import app as app_module
    with TestClient(app_module.app) as c:
        # startup thread warms too; with the model already cached it finishes at once
        for _ in range(100):
            if c.get("/api/health").json()["embeddings_ready"]:
                break
            import time
            time.sleep(0.05)
        yield c
