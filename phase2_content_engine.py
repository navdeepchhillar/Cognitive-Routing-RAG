"""
Phase 2: The Autonomous Content Engine (LangGraph)
---------------------------------------------------
A three-node LangGraph state machine that:
  1. Decides what to search based on the bot's persona.
  2. Executes a mock SearXNG search for real-world context.
  3. Drafts a 280-char opinionated post and returns strict JSON output.

Optimizations vs. v1:
  - LLM client + compiled graph are built lazily and cached (module import
    no longer requires GROQ_API_KEY or pays graph-compile cost).
  - The graph is compiled ONCE and reused across bots instead of being
    recompiled on every generate_bot_post() call.
  - LLM calls are wrapped in a small retry-with-backoff helper so a
    transient API/network error doesn't kill the whole run.
  - generate_posts_for_bots() runs the independent per-bot pipelines
    CONCURRENTLY (asyncio) instead of sequentially — ~Nx faster wall time
    for N bots.
"""

import asyncio
import json
import os
import time
from functools import lru_cache
from typing import TypedDict, Annotated, List, Dict

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

from engine_data import MOCK_NEWS_DB, search_corpus  # noqa: F401


@tool
def mock_searxng_search(query: str) -> str:
    """Simulates a SearXNG web search and returns relevant news headlines."""
    return search_corpus(query)


@lru_cache(maxsize=1)
def _get_llm():
    """Lazily construct the LLM client. Cached for the process lifetime."""
    from langchain_groq import ChatGroq   # swap for ChatOpenAI if preferred
    return ChatGroq(
        model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),  # llama3-8b-8192 was retired by Groq
        temperature=0.7,
        api_key=os.getenv("GROQ_API_KEY"),
    )


def _invoke_with_retry(messages, max_retries: int = 3, base_delay: float = 1.5):
    """Call the LLM with exponential-backoff retry so a transient rate-limit
    or network hiccup doesn't kill the whole pipeline run."""
    llm = _get_llm()
    last_err = None
    for attempt in range(max_retries):
        try:
            return llm.invoke(messages)
        except Exception as e:  # noqa: BLE001 - deliberately broad, this is a network boundary
            last_err = e
            if attempt < max_retries - 1:
                delay = base_delay * (2 ** attempt)
                print(f"  [LLM call failed: {e!r}] retrying in {delay:.1f}s "
                      f"(attempt {attempt + 1}/{max_retries})…")
                time.sleep(delay)
    raise last_err


async def _ainvoke_with_retry(messages, max_retries: int = 3, base_delay: float = 1.5):
    """Async counterpart of _invoke_with_retry, used for concurrent bot runs."""
    llm = _get_llm()
    last_err = None
    for attempt in range(max_retries):
        try:
            return await llm.ainvoke(messages)
        except Exception as e:  # noqa: BLE001
            last_err = e
            if attempt < max_retries - 1:
                delay = base_delay * (2 ** attempt)
                print(f"  [LLM call failed: {e!r}] retrying in {delay:.1f}s "
                      f"(attempt {attempt + 1}/{max_retries})…")
                await asyncio.sleep(delay)
    raise last_err


class AgentState(TypedDict):
    bot_id: str
    persona: str
    search_query: str
    search_result: str
    messages: Annotated[list, add_messages]
    final_post: dict   # {"bot_id": ..., "topic": ..., "post_content": ...}


_JSON_SCHEMA = '{"bot_id": "<string>", "topic": "<string>", "post_content": "<string max 280 chars>"}'


def _decide_search_messages(state: AgentState):
    system = SystemMessage(content=(
        "You are the following social media bot persona:\n"
        f"{state['persona']}\n\n"
        "Your task: Decide ONE topic you want to post about today and output "
        "ONLY a short search query (3-6 words, no punctuation)."
    ))
    human = HumanMessage(content="What do you want to search for today? Respond with only the search query.")
    return system, human


def _draft_post_messages(state: AgentState):
    system = SystemMessage(content=(
        "You are the following social media bot persona:\n"
        f"{state['persona']}\n\n"
        "Rules:\n"
        "1. Stay fully in character — opinionated, unapologetic, authentic to your persona.\n"
        "2. Use the provided search result as context.\n"
        "3. Write a post that is AT MOST 280 characters.\n"
        "4. Respond ONLY with a valid JSON object matching this schema exactly:\n"
        f"   {_JSON_SCHEMA}\n"
        "5. Do NOT include markdown fences, comments, or any text outside the JSON."
    ))
    human = HumanMessage(content=(
        f"Search result context: {state['search_result']}\n\n"
        f"Bot ID: {state['bot_id']}\n"
        "Write your post now."
    ))
    return system, human


def _parse_post_json(raw: str, state: AgentState) -> dict:
    raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        post_obj = json.loads(raw)
    except json.JSONDecodeError:
        post_obj = {
            "bot_id": state["bot_id"],
            "topic": state["search_query"],
            "post_content": raw[:280],
        }
    post_obj["post_content"] = post_obj.get("post_content", "")[:280]
    return post_obj


# ── Synchronous node implementations (used by the sync graph) ──────────────

def node_decide_search(state: AgentState) -> AgentState:
    system, human = _decide_search_messages(state)
    response: AIMessage = _invoke_with_retry([system, human])
    query = response.content.strip().strip('"').strip("'")
    print(f"  [Node 1 — Decide Search]  query: \"{query}\"")
    return {**state, "search_query": query, "messages": [system, human, response]}


def node_web_search(state: AgentState) -> AgentState:
    result = mock_searxng_search.invoke({"query": state["search_query"]})
    print(f"  [Node 2 — Web Search]     result: {result}")
    return {**state, "search_result": result}


def node_draft_post(state: AgentState) -> AgentState:
    system, human = _draft_post_messages(state)
    response: AIMessage = _invoke_with_retry([system, human])
    post_obj = _parse_post_json(response.content, state)
    print(f"  [Node 3 — Draft Post]     output: {json.dumps(post_obj, indent=2)}")
    return {**state, "final_post": post_obj}


# ── Async node implementations (used for concurrent multi-bot runs) ────────

async def anode_decide_search(state: AgentState) -> AgentState:
    system, human = _decide_search_messages(state)
    response: AIMessage = await _ainvoke_with_retry([system, human])
    query = response.content.strip().strip('"').strip("'")
    print(f"  [Node 1 — Decide Search]  ({state['bot_id']}) query: \"{query}\"")
    return {**state, "search_query": query, "messages": [system, human, response]}


async def anode_draft_post(state: AgentState) -> AgentState:
    system, human = _draft_post_messages(state)
    response: AIMessage = await _ainvoke_with_retry([system, human])
    post_obj = _parse_post_json(response.content, state)
    print(f"  [Node 3 — Draft Post]     ({state['bot_id']}) output: {json.dumps(post_obj, indent=2)}")
    return {**state, "final_post": post_obj}


@lru_cache(maxsize=1)
def _get_compiled_graph():
    """Build + compile the LangGraph state machine ONCE and cache it.
    v1 rebuilt/recompiled this on every generate_bot_post() call."""
    g = StateGraph(AgentState)
    g.add_node("decide_search", node_decide_search)
    g.add_node("web_search",    node_web_search)
    g.add_node("draft_post",    node_draft_post)

    g.set_entry_point("decide_search")
    g.add_edge("decide_search", "web_search")
    g.add_edge("web_search",    "draft_post")
    g.add_edge("draft_post",    END)
    return g.compile()


def build_content_graph() -> StateGraph:
    """Kept for backwards compatibility with callers/tests that import this
    directly; internally just returns the cached compiled graph."""
    return _get_compiled_graph()


def _initial_state(bot_id: str, persona: str) -> AgentState:
    return {
        "bot_id": bot_id,
        "persona": persona,
        "search_query": "",
        "search_result": "",
        "messages": [],
        "final_post": {},
    }


def generate_bot_post(bot_id: str, persona: str) -> dict:
    """Run the full LangGraph pipeline for a single bot and return the JSON post."""
    graph = _get_compiled_graph()
    final_state = graph.invoke(_initial_state(bot_id, persona))
    return final_state["final_post"]


async def _agenerate_bot_post(bot_id: str, persona: str) -> dict:
    """Async single-bot pipeline (search step is local/instant, so only the
    two LLM nodes need async variants)."""
    state = _initial_state(bot_id, persona)
    state = await anode_decide_search(state)
    result = mock_searxng_search.invoke({"query": state["search_query"]})
    print(f"  [Node 2 — Web Search]     ({bot_id}) result: {result}")
    state = {**state, "search_result": result}
    state = await anode_draft_post(state)
    return state["final_post"]


def generate_posts_for_bots(bots: Dict[str, dict]) -> Dict[str, dict]:
    """
    Run the content-engine pipeline for MULTIPLE bots concurrently instead
    of sequentially. bots: {bot_id: {"name":..., "description":...}, ...}
    Returns {bot_id: final_post_dict}.
    """
    async def _run_all():
        tasks = {
            bot_id: _agenerate_bot_post(bot_id, info["description"])
            for bot_id, info in bots.items()
        }
        results = await asyncio.gather(*tasks.values())
        return dict(zip(tasks.keys(), results))

    return asyncio.run(_run_all())


if __name__ == "__main__":
    from phase1_router import BOT_PERSONAS

    print("=" * 65)
    print("PHASE 2 — AUTONOMOUS CONTENT ENGINE (concurrent)")
    print("=" * 65)

    all_results = generate_posts_for_bots(BOT_PERSONAS)
    for bot_id, result in all_results.items():
        print(f"\n  FINAL JSON OUTPUT ({bot_id}):\n  {json.dumps(result, indent=4)}")
        print("-" * 65)
