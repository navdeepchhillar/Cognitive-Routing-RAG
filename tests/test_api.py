"""HTTP contract of the web API (app.py), with no LLM key: extractive answers."""
import pytest


def test_index_serves_the_ui(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Cognitive Routing RAG" in r.text and "<script>" in r.text


def test_health_reports_ready_and_no_llm(client):
    h = client.get("/api/health").json()
    assert h["embeddings_ready"] is True and h["embeddings_error"] is None
    assert h["llm_configured"] is False and h["llm_provider"] == "none"
    assert h["knowledge_passages"] == 15


def test_personas_and_knowledge(client):
    personas = client.get("/api/personas").json()["personas"]
    assert [p["bot_id"] for p in personas] == ["bot_a", "bot_b", "bot_c"]
    passages = client.get("/api/knowledge").json()["passages"]
    assert len(passages) == 15 and len({p["id"] for p in passages}) == 15


@pytest.mark.parametrize("body", [
    {},                                                   # prompt missing
    {"prompt": ""},                                       # empty
    {"prompt": "x" * 2001},                               # too long
    {"prompt": "hi", "top_k": 0},
    {"prompt": "hi", "top_k": 11},
    {"prompt": "hi", "threshold": -0.1},
    {"prompt": "hi", "threshold": 1.5},
    {"prompt": "hi", "min_context_score": 2},
    {"prompt": "hi", "history": [{"role": "system", "text": "x"}]},
    {"prompt": "hi", "history": "not a list"},
])
def test_ask_rejects_bad_input(client, body):
    assert client.post("/api/ask", json=body).status_code == 422


def test_ask_rejects_whitespace_only_prompt(client):
    r = client.post("/api/ask", json={"prompt": "   \n  "})
    assert r.status_code == 400 and "empty" in r.json()["detail"].lower()


def test_ask_full_response_shape(client):
    r = client.post("/api/ask", json={"prompt": "What did the Fed do with interest rates?"})
    assert r.status_code == 200
    d = r.json()
    assert set(d) == {"prompt", "safety", "routing", "retrieval", "answer", "timings"}
    assert set(d["timings"]) == {"safety_ms", "embed_ms", "route_ms", "retrieve_ms", "answer_ms"}
    assert d["answer"]["mode"] == "extractive" and d["answer"]["error"] is None
    scores = [s["score"] for s in d["routing"]["scores"]]
    assert scores == sorted(scores, reverse=True)
    assert d["routing"]["chosen"] == d["routing"]["scores"][0]["bot_id"]


def test_manual_persona_overrides_routing(client):
    d = client.post("/api/ask", json={"prompt": "Bitcoin ETF news", "bot": "bot_b"}).json()
    assert d["routing"]["chosen"] == "bot_b" and d["routing"]["chosen_by"] == "manual"


def test_unknown_persona_falls_back_to_auto(client):
    d = client.post("/api/ask", json={"prompt": "Bitcoin ETF news", "bot": "nope"}).json()
    assert d["routing"]["chosen_by"] in ("similarity", "best-below-threshold")


def test_prompt_is_returned_verbatim_not_rendered(client):
    evil = '<img src=x onerror="alert(1)"> what about bitcoin?'
    d = client.post("/api/ask", json={"prompt": evil}).json()
    assert d["prompt"] == evil   # the UI escapes it; the API must not alter it


def test_history_is_accepted(client):
    hist = [{"role": "user", "text": "Tell me about rates"}, {"role": "bot", "text": "Fed held at 5.25% [1]"}] * 5
    r = client.post("/api/ask", json={"prompt": "and the bond yield curve?", "history": hist})
    assert r.status_code == 200
