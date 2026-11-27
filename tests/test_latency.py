"""Speed and concurrency: the retrieval pipeline must never be the source of lag."""
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

PROMPTS = [
    "What did the Fed do with interest rates?", "Do EV batteries really die in 3 years?",
    "Are ISPs selling my browsing data?", "Did Bitcoin cross 100k?", "Who is on the Artemis moon crew?",
]


def test_pipeline_p95_under_150ms_without_llm(warm):
    warm.run_pipeline("warm-up")
    times = []
    for i in range(40):
        t = time.perf_counter()
        warm.run_pipeline(PROMPTS[i % len(PROMPTS)])
        times.append((time.perf_counter() - t) * 1000)
    p95 = statistics.quantiles(times, n=20)[18]
    print(f"\npipeline ms: median {statistics.median(times):.1f}, p95 {p95:.1f}, max {max(times):.1f}")
    assert p95 < 150


def test_api_round_trip_p95_under_250ms(client):
    times = []
    for i in range(30):
        t = time.perf_counter()
        assert client.post("/api/ask", json={"prompt": PROMPTS[i % len(PROMPTS)]}).status_code == 200
        times.append((time.perf_counter() - t) * 1000)
    p95 = statistics.quantiles(times, n=20)[18]
    print(f"\n/api/ask ms: median {statistics.median(times):.1f}, p95 {p95:.1f}")
    assert p95 < 250


def test_concurrent_requests_all_succeed_and_are_correct(client):
    expected = {"What did the Fed do with interest rates?": "news-interest", "Did Bitcoin cross 100k?": "news-bitcoin"}
    jobs = list(expected) * 10
    t = time.perf_counter()
    with ThreadPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(lambda p: client.post("/api/ask", json={"prompt": p}), jobs))
    took = time.perf_counter() - t
    print(f"\n20 concurrent asks: {took*1000:.0f} ms total")
    for prompt, r in zip(jobs, results):
        assert r.status_code == 200
        assert r.json()["retrieval"]["hits"][0]["id"] == expected[prompt]
    assert took < 5
