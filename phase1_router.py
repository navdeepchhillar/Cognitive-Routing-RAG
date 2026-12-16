"""
Phase 1: Vector-Based Persona Matching (The Router)
----------------------------------------------------
Uses FAISS + sentence-transformers to embed bot personas and route
incoming posts to the bots most likely to "care" about the topic.

Optimizations vs. v1:
  - Model + index are lazy-loaded (module import no longer pays the
    ~90MB model-load cost unless routing is actually used).
  - route_posts_to_bots() batch-encodes many posts in a single call
    instead of one encode() per post.
"""

import threading
from typing import List, Tuple, Dict

BOT_PERSONAS = {
    "bot_a": {
        "name": "Tech Maximalist",
        "description": (
            "I believe AI and crypto will solve all human problems. I am highly optimistic "
            "about technology, Elon Musk, and space exploration. I dismiss regulatory concerns."
        ),
    },
    "bot_b": {
        "name": "Doomer / Skeptic",
        "description": (
            "I believe late-stage capitalism and tech monopolies are destroying society. "
            "I am highly critical of AI, social media, and billionaires. I value privacy and nature."
        ),
    },
    "bot_c": {
        "name": "Finance Bro",
        "description": (
            "I strictly care about markets, interest rates, trading algorithms, and making money. "
            "I speak in finance jargon and view everything through the lens of ROI."
        ),
    },
}

_bot_ids: List[str] = list(BOT_PERSONAS.keys())
_persona_texts: List[str] = [BOT_PERSONAS[bid]["description"] for bid in _bot_ids]


_index_lock = threading.Lock()
_index_cache = None


def _get_index():
    """
    Lazily build the embedding model + FAISS index on first use, and cache
    it for the lifetime of the process. Nothing in this module runs at
    import time, so importing phase1_router (e.g. from main.py) is free
    until routing is actually requested.

    Single-flight: when several threads (web requests) arrive before the
    model is loaded, exactly one loads it and the others wait. lru_cache
    alone let every caller load its own copy (4 loads, 27 s answers).
    """
    global _index_cache
    if _index_cache is None:
        with _index_lock:
            if _index_cache is None:
                _index_cache = _build_index()
    return _index_cache


def _build_index():
    from vindex import backend_name, flat_ip_index
    from embedder import OnnxEmbedder   # all-MiniLM-L6-v2 on ONNX Runtime (no PyTorch)

    print("[Phase 1] Loading embedding model (all-MiniLM-L6-v2, ONNX)…")
    model = OnnxEmbedder()

    persona_embeddings = model.encode(
        _persona_texts, normalize_embeddings=True, show_progress_bar=False
    ).astype("float32")

    dim = persona_embeddings.shape[1]
    index = flat_ip_index(dim)
    index.add(persona_embeddings)
    print(f"[Phase 1] {backend_name()} index built — {index.ntotal} persona vectors stored.\n")
    return model, index


def route_post_to_bots(
    post_content: str,
    threshold: float = 0.30,   # lowered for all-MiniLM-L6-v2 (typical range 0.20-0.60)
) -> List[Tuple[str, str, float]]:
    """Route a single post. Kept for backwards compatibility; prefer
    route_posts_to_bots() when routing several posts at once."""
    return route_posts_to_bots([post_content], threshold)[post_content]


def route_posts_to_bots(
    posts: List[str],
    threshold: float = 0.30,
) -> Dict[str, List[Tuple[str, str, float]]]:
    """
    Batch-route many posts in a single encode() call (meaningfully faster
    on CPU than encoding one post at a time in a Python loop).

    Returns
    -------
    Dict mapping each post -> list of (bot_id, bot_name, score) tuples,
    sorted descending by score.
    """
    model, index = _get_index()

    post_vecs = model.encode(
        posts, normalize_embeddings=True, show_progress_bar=False
    ).astype("float32")

    scores, indices = index.search(post_vecs, k=len(_bot_ids))

    results: Dict[str, List[Tuple[str, str, float]]] = {}
    for post, post_scores, post_indices in zip(posts, scores, indices):
        matches = []
        for score, idx in zip(post_scores, post_indices):
            if score >= threshold:
                bot_id = _bot_ids[idx]
                matches.append((bot_id, BOT_PERSONAS[bot_id]["name"], float(score)))
        matches.sort(key=lambda x: x[2], reverse=True)
        results[post] = matches
    return results


if __name__ == "__main__":
    test_posts = [
        "OpenAI just released a new model that might replace junior developers.",
        "Bitcoin hits new all-time high as the SEC approves another crypto ETF.",
        "Interest rates are rising — here's what it means for your bond portfolio.",
        "Big Tech is lobbying to weaken privacy laws and collect more of your data.",
        "NASA announces a crewed Mars mission powered by SpaceX's Starship.",
    ]

    print("=" * 65)
    print("PHASE 1 — POST ROUTING RESULTS")
    print("=" * 65)

    all_results = route_posts_to_bots(test_posts)
    for post in test_posts:
        print(f"\nPost : \"{post}\"")
        matches = all_results[post]
        if matches:
            for bot_id, bot_name, score in matches:
                print(f"  ✓  {bot_id} ({bot_name})  —  similarity: {score:.4f}")
        else:
            print("  ✗  No bots matched (below threshold).")
    print()
