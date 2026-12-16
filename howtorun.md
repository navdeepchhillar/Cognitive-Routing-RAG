# How to run Cognitive Routing RAG

This project takes a prompt, finds the most relevant persona and facts by **vector similarity search**,
and produces a grounded answer. You can use it two ways: the **web UI** (interactive) or the original
**command-line demo** (`main.py`).

---

## 1. Requirements

- **Python 3.10–3.12** (3.11 or 3.12 recommended). Check with `python3 --version`.
- About **300 MB of disk** for the Python packages. No PyTorch: embeddings run on **ONNX Runtime**.
- The embedding model ships with the project in `models/all-MiniLM-L6-v2/` (`model.onnx` 90 MB +
  `tokenizer.json`), so nothing is downloaded at run time. It gives the same vectors as the original
  sentence-transformers model (cosine 1.0000 on every test text).
- *(Optional)* an LLM key for written answers — **one** of:
  - an **OpenRouter key** (<https://openrouter.ai/keys>, starts with `sk-or-`) to use **Grok** or any other
    OpenRouter model (paid per request from your OpenRouter credits), or
  - a free **Groq key** (<https://console.groq.com>, starts with `gsk_`; Groq ≠ Grok — Groq is a fast host for Llama).

  Without a key the app still runs: the similarity search works and answers are built from the retrieved passages.

---

## 2. One-time setup

Open a terminal in the project folder (the one containing `app.py`).

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

**Windows (PowerShell)**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Then open `.env` and put your key in it (skip this step to use extractive answers).

**Grok via OpenRouter**

```
OPENROUTER_API_KEY=sk-or-your_real_key_here
# OPENROUTER_MODEL=x-ai/grok-4.3      (optional; any id from openrouter.ai/models)
```

**Llama via Groq**

```
GROQ_API_KEY=gsk_your_real_key_here
# GROQ_MODEL=llama-3.1-8b-instant   (optional, any Groq chat model)
```

If both keys are set, the web UI uses OpenRouter. The command-line demo (`main.py` phases 2 and 3) always uses Groq.

| Provider / model | Typical answer time | Cost |
|---|---|---|
| Groq · `llama-3.1-8b-instant` | ~0.3–1 s | free tier (rate-limited) |
| OpenRouter · `x-ai/grok-4.3` | ~1–3 s (+ thinking time on reasoning models) | ~$1.25 / M input, $2.50 / M output tokens |
| No key (extractive) | instant | free |

Retrieval itself (safety check + similarity search) takes ~20–70 ms in every mode.

---

## 3. Run the web UI

```bash
uvicorn app:app --port 8000
```

Open **<http://127.0.0.1:8000>** in your browser.

- The status pills at the top show **"Loading embedding model…"** for 1–3 seconds after the server starts (the Ask button waits for it),
  then **"Embeddings ready"**. The LLM pill shows which provider key (OpenRouter or Groq) was found.
- Type a prompt and press **Enter** (Shift+Enter for a new line), or click one of the example chips.
- The left panel is the conversation. The right panel shows **how the answer was built**.
  Click any earlier answer to bring its trace back.

To stop the server press `Ctrl+C`. After changing `.env`, restart the server.

### Voice and streaming

- **🎤 Mic button** (next to Ask): speak your question; it is typed into the box and sent when you pause.
  The answer is then **read aloud** automatically. Uses the browser's own speech recognition:
  Chrome, Edge and Safari (not Firefox). Allow the microphone when the browser asks.
- **🔊 on each answer**: read it aloud (click again to stop). **Speak answers** reads every answer.
  No API key is needed for voice; it runs in the browser.
- **Streaming**: the pipeline trace appears at once and the answer is written word by word
  (`POST /api/ask/stream`, Server-Sent Events). Under each answer a timing bar shows
  search time, time to the first word, total time and which model answered.

### Settings under the prompt box

| Setting | What it does |
|---|---|
| **Persona** | `Auto` picks the persona with the highest similarity. Or force one of the three bots. |
| **Routing threshold** | Minimum cosine similarity for a persona to count as a match (default 0.30, tuned for MiniLM). |
| **Top-k** | How many passages the similarity search returns (1–10). |
| **Context min** | Passages scoring below this are shown but **not** given to the answer step (default 0.20). |

---

## 4. What happens to a prompt

```
prompt
  │
  ├─ 1. Safety check ─────── Phase 3 regex detector flags prompt-injection phrasing
  │                          ("ignore all previous instructions", "you are now a …").
  │
  ├─ 2. Persona routing ──── Phase 1: the prompt is embedded with all-MiniLM-L6-v2
  │                          (384-dim, L2-normalised) and searched against the FAISS
  │                          persona index (inner product = cosine similarity).
  │                          The best match becomes the voice of the answer.
  │
  ├─ 3. Context retrieval ── The same embedding is searched against a second FAISS index
  │                          built from the knowledge base (Phase 2's news headlines and
  │                          Phase 3's EV debate facts). Top-k passages come back with scores.
  │
  └─ 4. Grounded answer ──── The LLM gets the persona (locked, Phase 3 style), the retrieved
                             passages, and the last few chat turns. It must use only those
                             passages and cite them as [1], [2]. Low temperature (0.2) for
                             accuracy. If an injection was detected, a system-level alert
                             tells it to ignore the injected instructions.
```

Click a citation like **[1]** in an answer to jump to the passage it came from.

---

## 5. Command-line demo (original assignment)

```bash
python main.py        # all three phases
python main.py 1      # Phase 1 only — persona routing (no API key needed)
python main.py 2      # Phase 2 only — LangGraph content engine (needs GROQ_API_KEY)
python main.py 3      # Phase 3 only — combat engine + injection defence (needs GROQ_API_KEY)
```

---

## 6. API (used by the UI, handy for testing)

```bash
curl http://127.0.0.1:8000/api/health

curl -X POST http://127.0.0.1:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What did the Fed do with interest rates?", "top_k": 4}'
```

`/api/ask` (whole answer) and `/api/ask/stream` (Server-Sent Events: `trace`, `token`…, `done`) accept `prompt`, `bot` (`auto`, `bot_a`, `bot_b`, `bot_c`), `threshold`, `top_k`,
`min_context_score`, and `history` (a list of `{"role": "user"|"bot", "text": …}`).
It returns every stage: `safety`, `routing`, `retrieval`, `answer`, and `timings`.

---

## 7. Run the tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q          # ~10 s; add -s to print latency numbers
```

The suite covers the API contract and input validation, retrieval accuracy on 8 topics, persona routing,
injection detection, the OpenRouter path against a simulated OpenRouter (success, bad key, no credits, rate
limit, network errors), latency (p95 < 150 ms for the pipeline), and 20 concurrent requests.
It never spends credits, except `test_live_openrouter_answer`, which runs one real Grok call only when
`OPENROUTER_API_KEY` is set in `.env` (otherwise it is skipped).

---

## 8. Adding your own knowledge

The searchable passages live in `KNOWLEDGE_BASE` in `pipeline.py` (it starts from `MOCK_NEWS_DB`
in `phase2_content_engine.py`). Add entries like:

```python
{"id": "my-fact-1", "topic": "ai", "source": "My notes", "text": "One fact per entry works best."},
```

Restart the server; the index is rebuilt at start-up.

---

## 9. Deploy to Vercel

The app is sized for Vercel's Python runtime (500 MB bundle limit): about 310 MB of packages
(measured for Linux / Python 3.12) + the 90 MB ONNX model ≈ 400 MB. Vercel detects the FastAPI
`app` in `app.py` and installs `requirements.txt`. `vercel.json` keeps tests out of the bundle.

1. Push the project to GitHub (`.gitignore` already keeps `.env`, `.venv` and QA files out).
   `models/all-MiniLM-L6-v2/model.onnx` is 90 MB: GitHub accepts it (limit 100 MB per file) but prints a
   "large file" warning; that is expected.
2. In Vercel: **Add New → Project →** import the repo. Framework preset: **FastAPI** (auto-detected).
   If the project sits in a sub-folder of the repo, set **Root Directory** to it.
3. **Settings → Environment Variables:** add `OPENROUTER_API_KEY` (and optionally `OPENROUTER_MODEL`).
   Never commit `.env`.
4. Deploy. Open the URL: the top pills show "Embeddings ready" within a few seconds, and
   "LLM: OpenRouter · x-ai/grok-4.3" if the key was picked up. Env var changes need a **redeploy**.

Cold start (new instance): ~1 s to import + ~0.8 s to load the model; warm answers ~10 ms before the LLM.

---

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | The virtual environment isn't active. Run `source .venv/bin/activate` (or the Windows line), then retry. |
| Stuck on "Loading embedding model…" | Check the terminal. `ONNX model not found` means `models/all-MiniLM-L6-v2/model.onnx` is missing: restore it from git (see §11, *Model files*). |
| "LLM off: extractive answers" | No key in `.env`, or the server was started before you added it. Add `OPENROUTER_API_KEY` or `GROQ_API_KEY`, restart. |
| `OpenRouter 401` | The OpenRouter key is wrong or revoked — make a new one at openrouter.ai/keys. |
| `OpenRouter 402` | Your OpenRouter credit balance is empty — top up, or pick a model whose id ends in `:free`. |
| `OpenRouter 400 … not a valid model ID` | Check `OPENROUTER_MODEL` against openrouter.ai/models (copy the id exactly, e.g. `x-ai/grok-4.3`). |
| OpenRouter key put in `GROQ_API_KEY` (or vice versa) | Each key only works with its own provider: `sk-or-…` → `OPENROUTER_API_KEY`, `gsk_…` → `GROQ_API_KEY`. |
| `LLM call failed … model_decommissioned` | Set `GROQ_MODEL` in `.env` to a current Groq model (see console.groq.com/docs/models). |
| `LLM call failed … 401` | The Groq key is wrong or revoked. Create a new one. |
| Server quits silently while loading (macOS) | An OpenMP clash between native libraries. `app.py` already sets `KMP_DUPLICATE_LIB_OK`, `OMP_NUM_THREADS=1` and `TOKENIZERS_PARALLELISM=false`; if you import `pipeline` from your own script, set those three env vars first. |
| Port 8000 already in use | Run on another port: `uvicorn app:app --port 8010`. |
| `pip install` fails on `faiss-cpu` / `onnxruntime` | Use Python 3.10–3.12; very new Python versions may not have wheels yet. |

---

## 11. Files added for the UI

| File | Purpose |
|---|---|
| `app.py` | FastAPI server: serves the page and the `/api/*` endpoints (Vercel entry point). |
| `embedder.py` | all-MiniLM-L6-v2 on ONNX Runtime: drop-in for `SentenceTransformer.encode`, no PyTorch. |
| `models/all-MiniLM-L6-v2/` | *Model files:* `model.onnx` + `tokenizer.json` + `config.json`, from Hugging Face `Xenova/all-MiniLM-L6-v2`. |
| `engine_data.py` | The Phase 2 headlines + Phase 3 injection patterns as plain data (the web app uses them without loading LangGraph). |
| `vercel.json`, `.vercelignore`, `.gitignore` | Deployment and repo hygiene. |
| `requirements-dev.txt` | Runtime requirements + pytest. |
| `tests/` | 64 automated tests (see §7). |
| `pipeline.py` | The prompt → safety → routing → retrieval → answer flow, reusing the three phase modules. |
| `ui/index.html` | The interactive page (no build step, no external libraries). |
| `howtorun.md` | This guide. |

## Any-topic answers: live web search and the neutral assistant

- **Web search** (checkbox in the UI, on by default): every question also searches Wikipedia and DuckDuckGo.
  Results are numbered, cited as [1], [2] and shown in step 3 of the trace panel. It waits at most
  `WEB_TIMEOUT_S` seconds (default 4). Set `WEB_SEARCH=0` to switch it off for the whole server.
- **Neutral assistant**: if no persona matches the question, a plain "Assistant" answers instead of the
  closest persona (choose it manually in the Persona dropdown too). It cites sources and marks anything
  from general knowledge as "Not from the sources:".
- **No LLM key / LLM failure**: you get the most relevant sentences from the sources, cited.
- `ddgs` is optional (`pip install ddgs`, listed in `requirements-dev.txt`): it adds DuckDuckGo text search.
  Without it, Wikipedia and DuckDuckGo instant answers (standard library only) still work. It is not in
  `requirements.txt` because Vercel's bundle limit is 500 MB.
- **Vercel size:** `faiss-cpu` (111 MB) is also optional. `vindex.py` uses FAISS if installed, otherwise an
  exact NumPy search (identical results for 3 personas / 15 passages). Bundle is ~370 MB instead of ~510 MB.
