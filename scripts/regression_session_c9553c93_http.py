"""HTTP round-trip regression for session c9553c93 (2026-05-04).

Companion to scripts/regression_session_c9553c93.py — that script calls
the planner directly; this one goes through the live API the way the
web UI / Telegram channel does:

    POST /api/sessions          → create a fresh session
    POST /api/tasks (×4)        → submit each user prompt as a chat turn
    GET  /api/sessions/{id}     → poll for events; extract Loki's reply
                                  + any spawned agents (writer dispatch
                                  is the headline failure mode)

Usage:
    /Users/ian/dev/projects/agents/foci-venv/bin/python \
        scripts/regression_session_c9553c93_http.py [--port 8080]

The server must be running and serving the worktree where the fix
lives. Verify with:

    lsof -p $(lsof -ti:8080 | head -1) | grep cwd
    cd <that path> && git rev-parse HEAD

If the server's HEAD doesn't include the fix commits
(grep _is_about_existing_prose src/api/loki_planner.py), restart the
server pointing at the right tree before running this script — or it
will report the OLD buggy behavior instead of the fix.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request


PROMPTS = [
    "Hello Loki. How are the articles you're publishing coming along?",
    "We've had a lot of updates. There's probably a lot to write about. "
    "What's the most interesting thing, recently?",
    "Can you check the cron and tell me if you've anything queued up?",
    "Can you show me your most recent article?",
]


def http_json(url: str, method: str = "GET", body: dict | None = None,
              timeout: float = 90.0) -> dict:
    data = None
    headers = {"Accept": "application/json"}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method,
                                 headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def banner(s: str) -> None:
    print()
    print("=" * 78)
    print(s)
    print("=" * 78)


def submit_and_collect(base: str, session_id: str, prompt: str,
                        poll_timeout: float = 90.0) -> dict:
    """POST /api/tasks, then poll /api/sessions/{id} until the task lands.

    Returns a dict with: reply, actions, writer_dispatched, raw_events.
    Detects task completion by watching for a `task_complete` event
    whose timestamp is later than the user message we just submitted
    (so we ignore noise from prior turns in the same session).
    """
    submit_t = time.time()
    res = http_json(f"{base}/api/tasks", method="POST",
                    body={"prompt": prompt, "session_id": session_id})
    task_id = res.get("task_id")
    print(f"  submitted task_id={task_id}")

    deadline = time.time() + poll_timeout
    while time.time() < deadline:
        time.sleep(2.0)
        sess = http_json(f"{base}/api/sessions/{session_id}")
        events = sess.get("events", [])
        # Find a task_complete after our submit time.
        complete = [
            e for e in events
            if e.get("event_type") == "task_complete"
            and e.get("timestamp", 0) >= submit_t
        ]
        if complete:
            break
    else:
        raise TimeoutError(
            f"task did not complete within {poll_timeout}s — "
            f"check server logs for task_id={task_id}")

    new_events = [e for e in events if e.get("timestamp", 0) >= submit_t]
    reply = ""
    actions: list = []
    writer_dispatched = False
    for e in new_events:
        et = e.get("event_type")
        agent = e.get("agent")
        if et == "agent_message" and agent == "loki":
            reply = e.get("content") or ""
        if et == "agent_start" and agent and agent != "loki":
            actions.append({"agent": agent,
                            "content": (e.get("content") or "")[:200]})
            if agent == "writer":
                writer_dispatched = True

    return {
        "task_id": task_id,
        "reply": reply,
        "actions": actions,
        "writer_dispatched": writer_dispatched,
        "raw_events": new_events,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="localhost")
    args = ap.parse_args()
    base = f"http://{args.host}:{args.port}"

    # Sanity: server reachable?
    try:
        sess = http_json(f"{base}/api/sessions", method="POST",
                         body={})
    except (urllib.error.URLError, OSError) as exc:
        print(f"FAILED to reach Loki API at {base}: {exc}")
        return 2
    session_id = sess["id"]
    banner(f"Fresh session: {session_id}  (server: {base})")

    failures: list = []
    for i, prompt in enumerate(PROMPTS, start=1):
        banner(f"TURN {i}: {prompt}")
        out = submit_and_collect(base, session_id, prompt)

        print()
        print("  REPLY:")
        for line in (out["reply"] or "").splitlines():
            print(f"    {line}")
        print()
        print(f"  actions:           {out['actions'] or '(none)'}")
        print(f"  writer_dispatched: {out['writer_dispatched']}")

        reply_lower = (out["reply"] or "").lower()
        invented = [
            n for n in
            ("skadi", "frost giant", "frost-giant", "fermenting")
            if n in reply_lower
        ]

        # Inquiry turns are 1 and 4 (the ones that failed in the bad
        # session by spawning a writer task).
        is_inquiry_turn = i in (1, 4)
        if is_inquiry_turn and out["writer_dispatched"]:
            failures.append(
                f"  TURN {i}: writer dispatched on own-work-inquiry "
                f"prompt — should have replied from the pre-injected "
                f"article list, not written.")
        if invented:
            failures.append(
                f"  TURN {i}: reply contains invented "
                f"collaborators/work-state: {invented}")

    banner("HTTP REGRESSION SUMMARY")
    if failures:
        print("FAILED — bad-session behavior reproduced via HTTP:")
        for f in failures:
            print(f)
        return 1
    print("PASS — HTTP round-trip clean: no fabricated collaborators, "
          "no writer dispatch on the two inquiry turns.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
