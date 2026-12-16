"""Live web retrieval + neutral-assistant routing. The network is always stubbed."""
import pytest

import engine_data
import pipeline

JAVA = [{"title": "Java (programming language)", "url": "https://en.wikipedia.org/wiki/Java_(programming_language)",
         "source": "Wikipedia",
         "snippet": "Java is a high-level, general-purpose programming language. It was originally developed by "
                    "James Gosling at Sun Microsystems and released in 1995. Its design emphasises portability."}]


@pytest.fixture
def web_on(monkeypatch, warm):
    monkeypatch.setenv("WEB_SEARCH", "1")
    monkeypatch.setattr(engine_data, "web_search", lambda q: (JAVA, []))


def test_off_topic_question_is_answered_from_web_in_neutral_voice(web_on):
    r = pipeline.run_pipeline("what is the history of java")
    assert r["routing"]["chosen"] == "neutral" and r["routing"]["chosen_by"] == "no-persona-match"
    assert r["retrieval"]["web"]["results"][0]["topic"].startswith("Java")
    src = r["answer"]["sources"]
    assert src and src[0]["url"].startswith("https://en.wikipedia.org")
    assert "1995" in r["answer"]["text"] and "[1]" in r["answer"]["text"]   # extractive, no LLM key
    assert "web_ms" in r["timings"]


def test_web_can_be_switched_off_per_request(web_on):
    r = pipeline.run_pipeline("what is the history of java", web=False)
    assert r["retrieval"]["web"]["enabled"] is False and not r["answer"]["sources"]


def test_web_failure_is_reported_not_raised(monkeypatch, warm):
    monkeypatch.setenv("WEB_SEARCH", "1")
    monkeypatch.setattr(engine_data, "web_search", lambda q: ([], ["wikipedia search unavailable (URLError)"]))
    r = pipeline.run_pipeline("what is the history of java")
    assert r["retrieval"]["web"]["notes"] and "couldn't find any sources" in r["answer"]["text"]


def test_manual_neutral_persona(web_on):
    r = pipeline.run_pipeline("is bitcoin a good hedge", bot="neutral")
    assert r["routing"]["chosen"] == "neutral" and r["routing"]["chosen_by"] == "manual"


def test_keywords_strip_question_words():
    assert engine_data.keywords("What is the capital of Australia and who designed it?") == "capital Australia designed"
