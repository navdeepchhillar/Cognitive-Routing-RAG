"""A rate-limited provider (OpenRouter 429) must fall through to Groq. All LLM calls are faked."""
import types

import pytest


class _FakeGroq:
    def __init__(self):
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        return types.SimpleNamespace(content="Groq answer [1]")


@pytest.fixture
def both_keys(monkeypatch, warm):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    groq = _FakeGroq()
    monkeypatch.setattr(warm, "_get_answer_llm", lambda: groq)
    return warm, groq


def _429(*a, **k):
    raise __import__("pipeline").LLMError("OpenRouter 429: Provider returned error", retry=True)


def test_provider_order_and_override(monkeypatch, warm):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    assert warm.llm_providers() == ["openrouter", "groq"]
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    assert warm.llm_providers() == ["groq", "openrouter"] and warm.llm_provider() == "groq"
    monkeypatch.setenv("GROQ_API_KEY", "")
    assert warm.llm_providers() == ["openrouter"]          # preference for an unconfigured provider is ignored


def test_openrouter_429_falls_back_to_groq(both_keys, monkeypatch):
    pl, groq = both_keys
    monkeypatch.setattr(pl, "_openrouter_chat", _429)
    r = pl.run_pipeline("what is the history of java", web=False)
    assert r["answer"]["mode"] == "llm" and r["answer"]["provider"] == "groq" and r["answer"]["error"] is None
    assert r["answer"]["text"] == "Groq answer [1]" and groq.calls == 1


def test_streaming_falls_back_to_groq(both_keys, monkeypatch):
    pl, groq = both_keys

    def boom(*a, **k):
        raise pl.LLMError("OpenRouter 429: Provider returned error", retry=True)
        yield  # pragma: no cover

    monkeypatch.setattr(pl, "_openrouter_stream", boom)
    done = [e for e in pl.stream_pipeline("what is the history of java", web=False) if e["type"] == "done"][0]
    assert done["answer"]["provider"] == "groq" and done["answer"]["error"] is None and groq.calls == 1


def test_error_reported_when_every_provider_fails(both_keys, monkeypatch):
    pl, groq = both_keys
    monkeypatch.setattr(pl, "_openrouter_chat", _429)
    groq.invoke = lambda m: (_ for _ in ()).throw(RuntimeError("groq down"))
    r = pl.run_pipeline("what is the history of java", web=False)
    assert r["answer"]["mode"] == "extractive" and "LLM call failed" in r["answer"]["error"]
