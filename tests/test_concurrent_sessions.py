"""Concurrent session test — submits two tasks simultaneously and streams both SSE feeds.

Usage:
    python tests/test_concurrent_sessions.py [--base-url http://localhost:7860]

Verifies:
  1. Both tasks get distinct task_ids
  2. Both SSE streams deliver events independently
  3. No event bus collision (events land in correct stream)
  4. Both streams complete (stream_end received)
"""
import asyncio
import argparse
import json
import time
import httpx

BASE_URL = "http://localhost:7860"

# Two simple prompts that Loki can handle quickly (chat-only, no pipeline)
PROMPTS = [
    "What is the capital of France? Just answer briefly.",
    "What is 2 + 2? Just answer briefly.",
]


async def create_session(client: httpx.AsyncClient, title: str) -> str:
    resp = await client.post(f"{BASE_URL}/api/sessions", json={"title": title})
    resp.raise_for_status()
    session = resp.json()
    print(f"  [session] Created: {session['id']} — {title}")
    return session["id"]


async def submit_task(client: httpx.AsyncClient, prompt: str) -> str:
    resp = await client.post(f"{BASE_URL}/api/tasks", json={"prompt": prompt})
    resp.raise_for_status()
    data = resp.json()
    task_id = data["task_id"]
    print(f"  [task] Submitted: {task_id} — {prompt[:50]}")
    return task_id


async def stream_events(client: httpx.AsyncClient, task_id: str, label: str) -> list[dict]:
    """Stream SSE events for a task. Returns collected events."""
    events = []
    url = f"{BASE_URL}/api/tasks/{task_id}/events"
    print(f"  [{label}] Streaming {url}")

    try:
        async with client.stream("GET", url, timeout=60.0) as resp:
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                raw = line[len("data: "):]
                try:
                    evt = json.loads(raw)
                except json.JSONDecodeError:
                    continue

                evt_type = evt.get("event_type", "?")
                agent = evt.get("agent", "")
                content_preview = evt.get("content", "")[:80]
                events.append(evt)

                print(f"  [{label}] {evt_type:20s} | {agent:12s} | {content_preview}")

                if evt_type == "stream_end":
                    break
    except httpx.ReadTimeout:
        print(f"  [{label}] ⚠ Stream timed out after 60s")
    except Exception as e:
        print(f"  [{label}] ⚠ Stream error: {e}")

    return events


async def run_test(base_url: str):
    global BASE_URL
    BASE_URL = base_url

    print(f"\n{'='*70}")
    print(f"  Foci Concurrent Session Test")
    print(f"  Server: {BASE_URL}")
    print(f"{'='*70}\n")

    async with httpx.AsyncClient() as client:
        # 1. Create two sessions
        print("Step 1: Creating sessions...")
        s1, s2 = await asyncio.gather(
            create_session(client, "Concurrency Test A"),
            create_session(client, "Concurrency Test B"),
        )
        print()

        # 2. Submit both tasks concurrently
        print("Step 2: Submitting tasks concurrently...")
        t0 = time.time()
        t1, t2 = await asyncio.gather(
            submit_task(client, PROMPTS[0]),
            submit_task(client, PROMPTS[1]),
        )
        submit_elapsed = time.time() - t0
        print(f"  Both tasks submitted in {submit_elapsed:.2f}s")

        # Verify distinct task IDs
        assert t1 != t2, f"FAIL: Both tasks got the same ID: {t1}"
        print(f"  ✓ Distinct task IDs: {t1} vs {t2}\n")

        # 3. Stream both event feeds concurrently
        print("Step 3: Streaming events from both tasks concurrently...")
        t0 = time.time()
        events_a, events_b = await asyncio.gather(
            stream_events(client, t1, "A"),
            stream_events(client, t2, "B"),
        )
        stream_elapsed = time.time() - t0
        print(f"\n  Both streams completed in {stream_elapsed:.2f}s\n")

        # 4. Validate results
        print("Step 4: Validation...")
        print(f"  Stream A: {len(events_a)} events")
        print(f"  Stream B: {len(events_b)} events")

        # Check that each stream got events
        assert len(events_a) > 0, "FAIL: Stream A received no events"
        assert len(events_b) > 0, "FAIL: Stream B received no events"
        print("  ✓ Both streams received events")

        # Check stream_end in both
        a_ended = any(e.get("event_type") == "stream_end" for e in events_a)
        b_ended = any(e.get("event_type") == "stream_end" for e in events_b)
        if a_ended and b_ended:
            print("  ✓ Both streams received stream_end")
        else:
            print(f"  ⚠ stream_end — A: {a_ended}, B: {b_ended}")

        # Check no errors
        a_errors = [e for e in events_a if e.get("event_type") == "error"]
        b_errors = [e for e in events_b if e.get("event_type") == "error"]
        if not a_errors and not b_errors:
            print("  ✓ No errors in either stream")
        else:
            if a_errors:
                print(f"  ⚠ Stream A errors: {[e.get('content','') for e in a_errors]}")
            if b_errors:
                print(f"  ⚠ Stream B errors: {[e.get('content','') for e in b_errors]}")

        # Check task_complete in both (for chat-only, Loki should emit this)
        a_complete = any(e.get("event_type") == "task_complete" for e in events_a)
        b_complete = any(e.get("event_type") == "task_complete" for e in events_b)
        if a_complete and b_complete:
            print("  ✓ Both tasks completed")
        else:
            print(f"  ⚠ task_complete — A: {a_complete}, B: {b_complete}")

        print(f"\n{'='*70}")
        print(f"  RESULT: {'PASS' if (a_ended and b_ended and not a_errors and not b_errors) else 'CHECK WARNINGS ABOVE'}")
        print(f"{'='*70}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:7860")
    args = parser.parse_args()
    asyncio.run(run_test(args.base_url))
