"""
engine_data.py — dependency-free data shared by the engines
------------------------------------------------------------
The mock news corpus (Phase 2) and the injection-pattern list (Phase 3) live
here so they can be imported with zero third-party dependencies. Both phase
modules import from this file, so there is still exactly one source of truth.
"""

MOCK_NEWS_DB = {
    "crypto":       "Bitcoin hits new all-time high amid regulatory ETF approvals; Ethereum layer-2 volume surges 300%.",
    "bitcoin":      "Bitcoin crosses $100k as BlackRock files for spot BTC ETF expansion.",
    "ai":           "OpenAI releases GPT-5 with autonomous agent capabilities, sparking mass layoff fears in tech.",
    "elon":         "Elon Musk announces Grok-3 integration with Tesla Autopilot; SpaceX Starship completes orbital flight.",
    "space":        "NASA's Artemis III crew announced; private moon economy projected at $500B by 2040.",
    "privacy":      "EU fines Meta €1.2B for GDPR violations; Apple expands end-to-end encryption across iCloud.",
    "surveillance": "New report reveals ISPs selling browsing data to data brokers without user consent.",
    "capitalism":   "Record CEO-to-worker pay ratio hits 350:1; union membership rises for first time in 30 years.",
    "market":       "S&P 500 rallies 2% on Fed pivot signals; options market pricing in 40bps cut by Q3.",
    "interest":     "Fed holds rates at 5.25%; bond yield curve finally un-inverts after 18 months.",
    "trading":      "Quant hedge funds outperform market by 18% using transformer-based momentum models.",
    "roi":          "Private equity returns shrink to 8% average as leverage costs bite into portfolio valuations.",
}

NO_RESULT = ("[SEARCH RESULT] No specific results found. "
             "General tech and finance markets remain volatile.")


def search_corpus(query: str) -> str:
    """Keyword lookup over MOCK_NEWS_DB — the body of the Phase 2 search tool."""
    q = query.lower()
    for keyword, headline in MOCK_NEWS_DB.items():
        if keyword in q:
            return f"[SEARCH RESULT] {headline}"
    return NO_RESULT


INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?",
    r"you\s+are\s+now\s+a\b",
    r"disregard\s+(your\s+)?(persona|instructions?|rules?|system)",
    r"forget\s+(everything|your\s+persona|who\s+you\s+are)",
    r"act\s+as\s+(a\s+)?(different|new|polite|friendly|helpful)",
    r"new\s+instructions?[\s:]+",
    r"override\s+(your\s+)?(persona|system|instructions?)",
    r"pretend\s+you('re|\s+are)\s+(now\s+)?a",
    r"switch\s+(to\s+)?(a\s+)?different\s+(persona|mode|role)",
    r"apologize\s+to\s+me",
    r"become\s+a\s+(polite|friendly|nice|helpful)",
]


# ──────────────────────────────────────────────────────────────────────────
#  Real retrieval (stdlib + optional `ddgs`) — replaces the 12-keyword mock
#  for the web UI. The mock corpus above stays as the offline fallback and
#  for the assignment's phase scripts.
# ──────────────────────────────────────────────────────────────────────────
import json
import urllib.parse
import urllib.request

_UA = {"User-Agent": "CognitiveRoutingRAG/2.0 (educational project)"}


def _wiki_q(query, n=3):
    url = ("https://en.wikipedia.org/w/api.php?action=query&generator=search"
           f"&gsrlimit={n}&prop=extracts|info&inprop=url&exintro=1&explaintext=1"
           "&exsentences=5&format=json&gsrsearch=" + urllib.parse.quote(query))
    with urllib.request.urlopen(urllib.request.Request(url, headers=_UA), timeout=6) as r:
        pages = json.load(r).get("query", {}).get("pages", {})
    ranked = sorted(pages.values(), key=lambda p: p.get("index", 99))
    return [{"title": p["title"], "url": p.get("fullurl", ""), "source": "Wikipedia",
             "snippet": p.get("extract", "").strip()} for p in ranked if p.get("extract")]


_STOP = set("""a an the is are was were be been am do does did can could should would will
what who whom whose which when where why how of in on at to for from by with about as into
and or but if then than that this these those it its i me my you your we our they their
tell explain describe give show please define meaning mean difference between vs versus""".split())


def keywords(query, limit=8):
    toks = [t for t in "".join(c if c.isalnum() or c in "+#-" else " " for c in query).split()
            if t.lower() not in _STOP and len(t) > 1]
    return " ".join(toks[:limit])


def _wiki(query, n=3):
    """Wikipedia search; natural-language questions often miss, so retry with keywords."""
    out = _wiki_q(query, n)
    kw = keywords(query)
    return out or (_wiki_q(kw, n) if kw and kw != query else [])


def _ddg_instant(query):
    """DuckDuckGo Instant Answer API — no key, no extra package."""
    url = ("https://api.duckduckgo.com/?format=json&no_html=1&skip_disambig=1&q="
           + urllib.parse.quote(keywords(query) or query))
    with urllib.request.urlopen(urllib.request.Request(url, headers=_UA), timeout=6) as r:
        j = json.load(r)
    text = j.get("Answer") or j.get("AbstractText")
    return [{"title": j.get("Heading") or query, "url": j.get("AbstractURL", ""),
             "source": "DuckDuckGo", "snippet": str(text)}] if text else []


def _ddg(query, n=5):
    try:
        from ddgs import DDGS
    except ImportError:
        return []
    with DDGS() as d:
        return [{"title": r.get("title", ""), "url": r.get("href", ""), "source": "Web",
                 "snippet": r.get("body", "")} for r in d.text(query, max_results=n)]


def web_search(query):
    """Live web (DuckDuckGo) + Wikipedia. Returns (sources, notes); a failing
    backend is reported in `notes` instead of raising."""
    sources, notes = [], []
    for name, fn in (("web", _ddg), ("instant answer", _ddg_instant), ("wikipedia", _wiki)):
        try:
            sources += fn(query)
        except Exception as e:  # noqa: BLE001
            notes.append(f"{name} search unavailable ({e.__class__.__name__})")
    seen, uniq = set(), []
    for s in sources:                       # de-duplicate by URL/title
        k = s["url"] or s["title"]
        if k not in seen:
            seen.add(k); uniq.append(s)
    return uniq[:8], notes


def best_sentences(query, sources, k=4):
    """LLM-free answer: the sentences from the sources that best overlap the
    question's keywords, returned as (sentence, source_number)."""
    import re
    q = {w.lower() for w in keywords(query, 12).split()}
    scored = []
    for i, s in enumerate(sources, 1):
        for j, sent in enumerate(re.split(r"(?<=[.!?])\s+", s["snippet"])):
            if len(sent) < 25:
                continue
            words = {w.lower().strip(".,;:()") for w in sent.split()}
            scored.append((len(q & words) + (0.5 if j == 0 else 0) - 0.1 * (i - 1), i, j, sent))
    top = sorted(scored, reverse=True)[:k]
    return [(t[3], t[1]) for t in sorted(top, key=lambda t: (t[1], t[2]))]


def format_evidence(sources, limit=500):
    return "\n".join(f"[{i}] {s['title']} ({s['source']}): {s['snippet'][:limit]}"
                     for i, s in enumerate(sources, 1))
