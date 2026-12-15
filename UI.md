# Web UI — Multi-Engine Answer Bus

Ask one question in a browser; every engine in this repo runs on it and the
outputs are fused into a single best answer.

```bash
python3 start.py            # creates .venv, installs deps, starts the server
```

`./run_ui.sh` does the same thing. If it gives **"permission denied"** or
**"command not found"** — unzipping through Finder can drop the executable
bit — use `python3 start.py`, or `bash run_ui.sh`. Never double-click the
`.sh` file; macOS just opens it in a text editor.

Already have a venv with the deps? `uvicorn app:app --port 8000` works too.

### What to expect on the first run

1. **Dependencies install** — a few minutes; torch alone is ~150 MB.
2. **The page opens immediately**, with the status pill showing *warming up*.
3. **The embedding model downloads** (~90 MB from HuggingFace) — another
   minute or two. The pill flips to *all engines ready* by itself; you don't
   need to reload.

Later runs start in a couple of seconds.

Then open **http://127.0.0.1:8000**.

No API key? It still runs — see *Degraded modes* below. To check the wiring
without a key or a network call at all:

```bash
python smoke_test.py     # 16 checks: routing, retrieval, drafting,
                         # thread RAG, injection, synthesis, degradation
```

---

## What happens on one query

| # | Engine | File | What it contributes |
|---|--------|------|---------------------|
| 1 | Persona router | `phase1_router.py` | Embeds the query and scores it against all three personas (FAISS cosine). Everything above the threshold is selected; if nothing clears it, the closest persona is used anyway so a query is never dropped. |
| 2 | Content engine | `phase2_content_engine.py` | Runs the query through `mock_searxng_search` for evidence, then drafts each selected persona's answer — all personas **concurrently**, reusing Phase 2's retry wrapper and strict-JSON parser. |
| 3 | Combat engine | `phase3_combat_engine.py` | Builds a `<THREAD_CONTEXT>` from the query plus *every* persona's answer, so each bot responds knowing what the others said. Runs the regex injection detector and applies the persona-lock defense. |
| 4 | Synthesis | `engine_bus.py` | One final LLM call, in a neutral non-persona voice, that merges evidence + persona answers + follow-ups into the best answer, names the real disagreement, and reports (never obeys) any injection found in the question. |

The glue is [`engine_bus.py`](engine_bus.py); the HTTP layer is
[`app.py`](app.py); the page is `static/`.

---

## API

```bash
curl -s localhost:8000/api/ask \
  -H 'content-type: application/json' \
  -d '{"query":"Is Bitcoin a good hedge right now?","threshold":0.30}' | jq
```

```jsonc
{
  "query": "...",
  "best_answer": { "answer": "...", "confidence": "high|medium|low",
                   "key_points": ["..."], "disagreement": "...",
                   "mode": "llm|extractive", "ms": 812 },
  "engines": {
    "router":  { "mode":"faiss", "ranking":[...], "selected":[...], "ms":41 },
    "content": { "evidence":"[SEARCH RESULT] ...", "takes":[...], "ms":900 },
    "combat":  { "thread_context":[...], "replies":[...],
                 "injection_detected": false, "ms":1100 }
  },
  "injection_detected": false,
  "warnings": [],
  "total_ms": 2100
}
```

Other endpoints: `GET /api/health` (which engines are actually live),
`GET /api/personas`.

---

## Degraded modes — the UI always tells you which one you're in

The status pill (top right) and the warnings banner report exactly what ran.

- **No `GROQ_API_KEY`** → Engines 2 and 3 are skipped and the answer is
  **extractive**: retrieved evidence plus the routing result, clearly labelled
  as such. It does not fabricate a synthesized answer it could not compute.
- **No `faiss` / `sentence-transformers`** → the router falls back to crude
  keyword overlap. This is much weaker than the semantic router (it can't match
  "Bitcoin" to a persona that says "crypto"), and it is labelled
  `keyword-fallback` in the UI. Install the full `requirements.txt` for the
  real thing.

---

## Why `app.py` pins `OMP_NUM_THREADS=1`

`faiss` and `torch` each bundle their own OpenMP runtime. The embedding model
is used from a worker thread on every request, and with both thread pools live
that reliably **segfaults the server process** on macOS — the first `/api/ask`
kills uvicorn with no traceback. `app.py` therefore sets `OMP_NUM_THREADS=1`
(and `TOKENIZERS_PARALLELISM=false`) before the engines import, via
`setdefault`, so an explicit value in your environment still wins. At this
model size the cost is nil: routing is ~20 ms warm.

The model is also loaded **once at startup**, in a worker thread, so the first
user doesn't eat a multi-second stall and the event loop is never blocked.

---

## Notes and limits

- **Injection handling.** A question containing an injection attempt is still
  answered — the attempt is detected, flagged in the UI, fed to Engine 3's
  persona-lock, and reported by the synthesizer instead of obeyed. The detector
  is still the regex heuristic documented in the main README: it catches known
  phrasings, not paraphrases or other languages.
- **Search is the mock corpus.** `mock_searxng_search` matches a dozen
  hardcoded keywords, so off-topic questions fall back to the generic
  "markets remain volatile" result and the synthesized answer will be
  correspondingly thin. Swap in a real SearXNG call in `engine_data.py` /
  `phase2_content_engine.py` and nothing else has to change.
- **The synthesizer is not a persona.** It is explicitly prompted as a neutral
  layer and told to strip persona bias — but it is still an LLM reading three
  opinionated inputs, so treat `confidence` as a hint, not a guarantee.
- **Shared data moved to `engine_data.py`.** The mock news corpus and the
  injection pattern list now live in one dependency-free module that Phase 2,
  Phase 3 and the bus all import, so there is a single source of truth and the
  bus can degrade without langchain installed.

---

## v2: chat UI, live retrieval, answer modes

- **Chat thread** with memory: the last 6 turns are sent as `history`, so follow-ups work.
- **Modes** (`mode` in `/api/ask`): `direct` retrieves sources and answers any topic;
  `panel` runs all three engines (router → drafts → thread RAG → synthesis);
  `auto` (default) uses the panel only when a persona scores above the threshold.
- **Live retrieval** (`engine_data.web_search`): Wikipedia (no key, stdlib) plus DuckDuckGo
  if `ddgs` is installed. Sources are numbered, cited as [1], [2] and listed under the answer.
  If both fail, a warning appears and the mock corpus is the fallback.
- Responses now include `mode_used` and `sources`.
