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


def _wiki(query, n=3):
    url = ("https://en.wikipedia.org/w/api.php?action=query&generator=search"
           f"&gsrlimit={n}&prop=extracts|info&inprop=url&exintro=1&explaintext=1"
           "&exsentences=5&format=json&gsrsearch=" + urllib.parse.quote(query))
    with urllib.request.urlopen(urllib.request.Request(url, headers=_UA), timeout=6) as r:
        pages = json.load(r).get("query", {}).get("pages", {})
    ranked = sorted(pages.values(), key=lambda p: p.get("index", 99))
    return [{"title": p["title"], "url": p.get("fullurl", ""), "source": "Wikipedia",
             "snippet": p.get("extract", "").strip()} for p in ranked if p.get("extract")]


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
    for name, fn in (("web", _ddg), ("wikipedia", _wiki)):
        try:
            sources += fn(query)
        except Exception as e:  # noqa: BLE001
            notes.append(f"{name} search unavailable ({e.__class__.__name__})")
    return sources[:8], notes


def format_evidence(sources, limit=500):
    return "\n".join(f"[{i}] {s['title']} ({s['source']}): {s['snippet'][:limit]}"
                     for i, s in enumerate(sources, 1))
