# Cognitive Routing & RAG — Vercel edition (NumPy vector search)

> **Stack:** Python 3.10–3.12 · FastAPI · all-MiniLM-L6-v2 on ONNX Runtime · **NumPy exact vector search** · Wikipedia + DuckDuckGo retrieval · Groq (Llama) or OpenRouter · deploys to **Vercel**

An any-topic Q&A assistant with a visible pipeline. Ask about anything: each question is safety-checked, routed, grounded in sources, and answered with numbered citations. Opinion-style questions (AI, crypto, markets, privacy, EVs) go to persona bots; everything else goes to a neutral assistant.

---

## What it can do

| Capability | How it works |
|---|---|
| **Answer any topic** | Every question also searches **Wikipedia** and **DuckDuckGo** (in parallel, 4 s cap) and cites results as `[1]`, `[2]` with links. |
| **Persona routing** | The prompt is embedded and compared by cosine similarity with 3 personas (Tech Maximalist, Doomer / Skeptic, Finance Bro). A persona answers only if its score ≥ threshold (default 0.30). |
| **Neutral assistant** | If no persona matches, a plain "Assistant" answers. It cites sources and marks anything from general knowledge as *"Not from the sources:"*. Also selectable manually. |
| **Local knowledge base** | 15 built-in passages, searched by the same embeddings (top-k 4, minimum cosine 0.20). |
| **Prompt-injection check** | A regex heuristic flags attempts like "ignore all previous instructions" and the answer step is told to ignore them. |
| **Chat memory** | The last 6 turns are sent with each request, so follow-up questions work. |
| **LLM failover** | If the first provider fails (for example OpenRouter's free models returning HTTP 429), the next configured provider (Groq) answers automatically. |
| **Works without an LLM** | With no key (or if the LLM call fails) you get the most relevant sentences from the sources, quoted and cited. |
| **Transparent trace** | The right-hand panel shows every step: safety → routing scores → retrieved passages and web results → answer, with timings. |
| **Voice** | Microphone input and spoken answers (browser features). |

---

## Why NumPy instead of FAISS (the Vercel size fix)

Vercel limits a Python function bundle to **500 MB**. With `faiss-cpu` and `ddgs` the install was about **511 MB** (424 MB packages + 87 MB model), so deploys failed and Vercel kept serving the previous version.

This edition removes both from `requirements.txt`:

| | Before | After |
|---|---|---|
| `faiss-cpu` | 111 MB | optional (not installed) |
| `ddgs` (+ `primp`, `lxml`) | 29 MB | optional (not installed) |
| **Total bundle** | **~511 MB** | **~369 MB** |

`vindex.py` provides a drop-in flat inner-product index:

- If `faiss` is installed it uses `faiss.IndexFlatIP`.
- Otherwise it uses `NumpyFlatIP`, an exact brute-force search (`queries @ vectors.T`, then sort).
- The project searches only **3 persona vectors** and **15 passages**, so the result is the same as FAISS: identical rankings and scores to within floating-point tolerance (checked by `tests/test_vindex.py`).
- Force NumPy with `VINDEX_BACKEND=numpy`. `GET /api/health` reports `"vector_index": "NumPy"` or `"FAISS"`.

> Honest caveat: NumPy brute force is ideal at this scale. For millions of vectors you would want FAISS (or another ANN index).

Web search still works without `ddgs`: Wikipedia and DuckDuckGo's instant-answer API use only the standard library. Installing `ddgs` (local only) adds full DuckDuckGo text search.

---

## Run locally

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt     # lean install, same as Vercel
cp .env.example .env                # then add your key (see below)
python -m uvicorn app:app --port 8000
```

Open http://127.0.0.1:8000. Check `http://127.0.0.1:8000/api/health` — it should list `"web_search": true` and `"vector_index": "NumPy"`.

Optional extras for local use: `pip install -r requirements-dev.txt` (adds pytest, `faiss-cpu`, `ddgs`).

### Environment variables

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | Groq key (`gsk_…`). Default model `llama-3.1-8b-instant`. |
| `GROQ_MODEL` | Optional: another Groq chat model. |
| `OPENROUTER_API_KEY` | OpenRouter key (`sk-or-…`). Tried first by default; set `LLM_PROVIDER=groq` to prefer Groq. |
| `OPENROUTER_MODEL` | Optional: OpenRouter model id. |
| `LLM_PROVIDER` | `groq` or `openrouter`: which provider to try first. Any other configured provider is the automatic fallback. |
| `LLM_TIMEOUT_S` | Hard cap on the LLM step (default 8 s). |
| `WEB_SEARCH` | `0` turns web search off for the whole server. |
| `WEB_TIMEOUT_S` | Max wait for web results (default 4 s). |
| `VINDEX_BACKEND` | `numpy` forces the NumPy index. |

---

## Deploy to Vercel

1. Push the repo to GitHub (never commit `.env`).
2. Import it in Vercel. `vercel.json` already sets `maxDuration: 60` and excludes tests/docs from the bundle.
3. **Settings → Environment Variables:** add `GROQ_API_KEY` (and remove `OPENROUTER_API_KEY` if you only use Groq).
4. Push to your **production branch** (usually `main`). Other branches only create preview URLs.
5. In **Deployments**, confirm the newest one is **Ready**. A failed build leaves the previous deployment live.
6. Open `https://<your-site>/api/health` and check for `"web_search": true`.

---

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | The web UI |
| GET | `/api/health` | Embeddings / LLM / web-search / vector-index status |
| GET | `/api/knowledge` | The 15 built-in passages |
| GET | `/api/personas` | The 3 personas |
| POST | `/api/ask` | One-shot answer + full trace |
| POST | `/api/ask/stream` | Server-sent events: trace first, then the answer |

`POST` body: `prompt` (required), `bot` (`auto`, `neutral`, or a persona id), `threshold`, `top_k`, `min_context_score`, `history` (list of `{role, content}`), `web` (bool).

---

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

- Without FAISS installed: **92 passed, 2 skipped**. With FAISS: **93 passed, 1 skipped**.
- The network is always stubbed in tests (`WEB_SEARCH=0` in `tests/conftest.py`; `tests/test_web.py` stubs the search).

---

## Known limitations

- **Answer quality** depends on the LLM and on what Wikipedia/DuckDuckGo return. The neutral assistant can still be wrong; check the cited sources.
- **DuckDuckGo text search** (`ddgs`) is not bundled here, and instant answers cover only well-known topics. Wikipedia is the dependable source.
- **Token streaming** works with OpenRouter; Groq answers arrive all at once.
- **Injection detection** is a regex heuristic: it misses paraphrases and other languages.
- The 3 personas cover only tech, finance and skepticism; other topics use the neutral assistant.
- Free LLM tiers have rate limits; on failure the app falls back to cited source sentences and shows the error in the trace.
