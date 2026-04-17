#!/usr/bin/env python3
"""test-iterative.py — Test iterative development: multi-turn refinement of a web app.

Simulates a user conversation where they:
  1. Build a simple counter web app
  2. Ask to add dark mode
  3. Ask to add a reset button

Verifies that each turn refines the SAME artifact and that features accumulate.
"""
import json
import os
import sys
import time
import urllib.request
import urllib.error

PORT = int(os.environ.get("LOKI_PORT", "7860"))
BASE = f"http://localhost:{PORT}"
SESSION = f"test-iter-{int(time.time())}"

PASS_COUNT = 0
FAIL_COUNT = 0


def green(msg): print(f"\033[32m{msg}\033[0m")
def red(msg): print(f"\033[31m{msg}\033[0m")
def bold(msg): print(f"\033[1m{msg}\033[0m")


def check(desc, ok):
    global PASS_COUNT, FAIL_COUNT
    if ok:
        green(f"  ✓ {desc}")
        PASS_COUNT += 1
    else:
        red(f"  ✗ {desc}")
        FAIL_COUNT += 1


def api_post(path, data):
    body = json.dumps(data).encode()
    req = urllib.request.Request(f"{BASE}{path}", data=body,
                                headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def api_get(path):
    with urllib.request.urlopen(f"{BASE}{path}", timeout=30) as resp:
        return json.loads(resp.read())


def submit_and_wait(prompt, timeout=300):
    bold(f">>> {prompt}")
    resp = api_post("/api/tasks", {"prompt": prompt, "session_id": SESSION})
    task_id = resp["task_id"]
    print(f"  task_id: {task_id}")

    start = time.time()
    while time.time() - start < timeout:
        try:
            status = api_get(f"/api/tasks/{task_id}/status")
            if not status.get("active", True):
                elapsed = int(time.time() - start)
                print(f"  completed ({elapsed}s)")
                time.sleep(2)  # fs sync
                return task_id
        except Exception:
            pass
        time.sleep(5)
        print(".", end="", flush=True)

    print()
    red(f"  timed out after {timeout}s")
    return None


def find_latest_html(slug_hint=None, max_age_min=10):
    """Find the most recently modified HTML file, optionally in a specific slug dir."""
    out_dir = os.path.join(os.getcwd(), "out")
    if not os.path.isdir(out_dir):
        return None, None
    candidates = []
    for root, dirs, files in os.walk(out_dir):
        for f in files:
            if f.endswith(".html"):
                fp = os.path.join(root, f)
                age_min = (time.time() - os.path.getmtime(fp)) / 60
                if age_min <= max_age_min:
                    # Extract slug from path: out/<slug>/v<N>/file.html
                    rel = os.path.relpath(fp, out_dir)
                    parts = rel.split(os.sep)
                    slug = parts[0] if len(parts) > 1 else ""
                    candidates.append((fp, slug, os.path.getmtime(fp)))
    if not candidates:
        return None, None
    # Prefer files in slug_hint if provided
    if slug_hint:
        in_slug = [(fp, s, mt) for fp, s, mt in candidates if s == slug_hint]
        if in_slug:
            candidates = in_slug
    # Sort by modification time, newest first
    candidates.sort(key=lambda x: x[2], reverse=True)
    return candidates[0][0], candidates[0][1]


def read_file(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def main():
    # Verify server is running
    try:
        urllib.request.urlopen(f"{BASE}/", timeout=5)
    except Exception:
        red(f"Loki not running on port {PORT}. Run ./scripts/start.sh first.")
        sys.exit(1)

    os.chdir(os.path.dirname(os.path.abspath(__file__)) or ".")
    print(f"Session: {SESSION}")
    print()

    # ─── Turn 1: Build the initial counter app ───
    bold("═══ TURN 1: Build initial counter web app ═══")
    t1_id = submit_and_wait(
        "Build a simple HTML counter web app. It needs: a number display starting at 0, "
        "a + button to increment, a - button to decrement. Use inline CSS with a light background. "
        "Output a single HTML file."
    )

    turn1_file, turn1_slug = find_latest_html()
    if turn1_file:
        size1 = os.path.getsize(turn1_file)
        green(f"  Output: {turn1_file} ({size1} bytes)")
        print(f"  Slug: {turn1_slug}")
        content1 = read_file(turn1_file).lower()
        check("Has increment (+) button", "+" in content1 or "increment" in content1)
        check("Has decrement (-) button", "-" in content1 or "decrement" in content1)
        check("Has counter display (0)", "0" in content1)
    else:
        red("  No HTML output found for Turn 1")
        check("Turn 1 produced output", False)

    print()
    time.sleep(3)

    # ─── Turn 2: Add dark mode ───
    bold("═══ TURN 2: Add dark mode toggle ═══")
    t2_id = submit_and_wait(
        "Now add a dark mode toggle button to the app. When clicked, it should switch between "
        "light and dark themes. Dark theme should have a dark background (#222) with light text (#eee)."
    )

    turn2_file, turn2_slug = find_latest_html(slug_hint=turn1_slug)
    if turn2_file:
        size2 = os.path.getsize(turn2_file)
        green(f"  Output: {turn2_file} ({size2} bytes)")
        content2 = read_file(turn2_file).lower()

        # Check iterative: same slug
        if turn1_slug:
            check("Same project slug (iterative refinement)", turn2_slug == turn1_slug)

        # Check dark mode was added
        check("Has dark mode / theme toggle", "dark" in content2 or "theme" in content2 or "toggle" in content2)

        # Check counter features survived
        check("Counter still present", "+" in content2 or "increment" in content2)
    else:
        red("  No HTML output found for Turn 2")
        check("Turn 2 produced output", False)

    print()
    time.sleep(3)

    # ─── Turn 3: Add reset button ───
    bold("═══ TURN 3: Add reset button ═══")
    t3_id = submit_and_wait(
        "Add a reset button that sets the counter back to 0. Style it in red so it stands out "
        "from the +/- buttons."
    )

    turn3_file, turn3_slug = find_latest_html(slug_hint=turn1_slug)
    if turn3_file:
        size3 = os.path.getsize(turn3_file)
        green(f"  Output: {turn3_file} ({size3} bytes)")
        content3 = read_file(turn3_file).lower()

        if turn1_slug:
            check("Same project slug (iterative refinement)", turn3_slug == turn1_slug)

        # Check all features present
        check("Has reset button", "reset" in content3 or "zero" in content3 or "clear" in content3)
        check("Dark mode still present", "dark" in content3 or "theme" in content3)
        check("Counter still present", "+" in content3 or "increment" in content3)
        check("Has red styling for reset", "red" in content3 or "#f" in content3 or "danger" in content3)
    else:
        red("  No HTML output found for Turn 3")
        check("Turn 3 produced output", False)

    # ─── Summary ───
    print()
    bold("═══ RESULTS ═══")
    print(f"  Session: {SESSION}")
    print(f"  Passed: {PASS_COUNT}")
    print(f"  Failed: {FAIL_COUNT}")

    if FAIL_COUNT == 0:
        green("  ALL TESTS PASSED — iterative development works!")
    else:
        red(f"  {FAIL_COUNT} test(s) failed")

    sys.exit(0 if FAIL_COUNT == 0 else 1)


if __name__ == "__main__":
    main()
