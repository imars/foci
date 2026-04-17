#!/usr/bin/env bash
# test-iterative.sh — Test iterative development: multi-turn refinement of a web app
#
# Simulates a user conversation where they:
#   1. Build a simple counter web app
#   2. Ask to add dark mode
#   3. Ask to add a reset button
#
# Verifies that each turn refines the SAME artifact (same slug/dir) and that
# features from prior turns survive into later versions.
set -euo pipefail

PORT="${LOKI_PORT:-7860}"
BASE="http://localhost:$PORT"
SESSION_ID="test-iterative-$(date +%s)"
PASS=0
FAIL=0

green() { printf "\033[32m%s\033[0m\n" "$1"; }
red()   { printf "\033[31m%s\033[0m\n" "$1"; }
bold()  { printf "\033[1m%s\033[0m\n" "$1"; }

check() {
    local desc="$1" ok="$2"
    if [ "$ok" = "true" ]; then
        green "  ✓ $desc"
        PASS=$((PASS + 1))
    else
        red "  ✗ $desc"
        FAIL=$((FAIL + 1))
    fi
}

# Check server is running
if ! curl -s "$BASE/" >/dev/null 2>&1; then
    red "Loki not running on port $PORT. Run ./scripts/start.sh first."
    exit 1
fi

submit_and_wait() {
    local prompt="$1"
    local timeout="${2:-300}"

    bold ">>> $prompt"
    local resp
    resp=$(curl -s -X POST "$BASE/api/tasks" \
        -H "Content-Type: application/json" \
        -d "{\"prompt\": $(python3 -c "import json; print(json.dumps('$prompt'))"), \"session_id\": \"$SESSION_ID\"}")

    local task_id
    task_id=$(echo "$resp" | python3 -c "import sys,json; print(json.load(sys.stdin)['task_id'])" 2>/dev/null)
    if [ -z "$task_id" ]; then
        red "Failed to submit: $resp"
        return 1
    fi
    echo "  task_id: $task_id"

    local elapsed=0
    while [ $elapsed -lt $timeout ]; do
        local status_resp
        status_resp=$(curl -s "$BASE/api/tasks/$task_id/status" 2>/dev/null || echo '{}')
        local active
        active=$(echo "$status_resp" | python3 -c "import sys,json; print(json.load(sys.stdin).get('active', True))" 2>/dev/null || echo "true")

        if [ "$active" = "False" ] || [ "$active" = "false" ]; then
            echo "  completed (${elapsed}s)"
            # Brief pause for filesystem sync
            sleep 2
            return 0
        fi
        sleep 5
        elapsed=$((elapsed + 5))
        printf "."
    done
    echo ""
    red "  timed out after ${timeout}s"
    return 1
}

# ─── Turn 1: Build the initial counter app ───
bold "═══ TURN 1: Build initial counter web app ═══"
submit_and_wait "Build a simple HTML counter web app. It should have a number display starting at 0, and + and - buttons to increment/decrement. Use inline CSS for styling with a light background."

# Find the output file
TURN1_FILE=$(find out/ -name "*.html" -newer /tmp/.itertest_start 2>/dev/null | head -1 || true)
if [ -z "$TURN1_FILE" ]; then
    # Mark start and try again with broader search
    touch /tmp/.itertest_start
    TURN1_FILE=$(find out/ -name "*.html" -mmin -5 2>/dev/null | sort -t/ -k3 -rn | head -1 || true)
fi

if [ -n "$TURN1_FILE" ]; then
    green "  Output: $TURN1_FILE ($(wc -c < "$TURN1_FILE" | tr -d ' ') bytes)"
    TURN1_SLUG=$(echo "$TURN1_FILE" | sed 's|out/||;s|/.*||')
    echo "  Slug: $TURN1_SLUG"

    # Check for counter features
    check "Has increment button" "$(grep -qi '+\|increment\|plus' "$TURN1_FILE" && echo true || echo false)"
    check "Has decrement button" "$(grep -qi '\-\|decrement\|minus' "$TURN1_FILE" && echo true || echo false)"
    check "Has counter display" "$(grep -qi '0\|counter\|count\|display' "$TURN1_FILE" && echo true || echo false)"
else
    red "  No HTML output found for Turn 1"
    TURN1_SLUG=""
fi

# Brief pause between turns
sleep 3

# ─── Turn 2: Add dark mode ───
bold "═══ TURN 2: Add dark mode toggle ═══"
submit_and_wait "Now add a dark mode toggle button to the counter app. When clicked, it should switch between light and dark themes. Dark theme should use a dark background with light text."

TURN2_FILE=$(find out/ -name "*.html" -mmin -5 2>/dev/null | sort -t/ -k3 -rn | head -1 || true)
if [ -n "$TURN2_FILE" ]; then
    green "  Output: $TURN2_FILE ($(wc -c < "$TURN2_FILE" | tr -d ' ') bytes)"
    TURN2_SLUG=$(echo "$TURN2_FILE" | sed 's|out/||;s|/.*||')

    # Check iterative refinement: same slug means same project
    if [ -n "$TURN1_SLUG" ]; then
        check "Same project slug (iterative)" "$([ "$TURN1_SLUG" = "$TURN2_SLUG" ] && echo true || echo false)"
    fi

    # Check that dark mode was added
    check "Has dark mode toggle" "$(grep -qi 'dark\|theme\|toggle' "$TURN2_FILE" && echo true || echo false)"

    # Check that counter features survived
    check "Counter still present" "$(grep -qi '+\|increment\|counter' "$TURN2_FILE" && echo true || echo false)"
    check "File is larger (features added)" "$([ -n "$TURN1_FILE" ] && [ "$(wc -c < "$TURN2_FILE")" -gt "$(wc -c < "$TURN1_FILE")" ] && echo true || echo false)"
else
    red "  No HTML output found for Turn 2"
    TURN2_SLUG=""
fi

sleep 3

# ─── Turn 3: Add reset button ───
bold "═══ TURN 3: Add reset button ═══"
submit_and_wait "Add a reset button that sets the counter back to 0. Style it differently from the +/- buttons so it stands out."

TURN3_FILE=$(find out/ -name "*.html" -mmin -5 2>/dev/null | sort -t/ -k3 -rn | head -1 || true)
if [ -n "$TURN3_FILE" ]; then
    green "  Output: $TURN3_FILE ($(wc -c < "$TURN3_FILE" | tr -d ' ') bytes)"
    TURN3_SLUG=$(echo "$TURN3_FILE" | sed 's|out/||;s|/.*||')

    if [ -n "$TURN1_SLUG" ]; then
        check "Same project slug (iterative)" "$([ "$TURN1_SLUG" = "$TURN3_SLUG" ] && echo true || echo false)"
    fi

    # Check all features present
    check "Has reset button" "$(grep -qi 'reset\|zero\|clear' "$TURN3_FILE" && echo true || echo false)"
    check "Dark mode still present" "$(grep -qi 'dark\|theme\|toggle' "$TURN3_FILE" && echo true || echo false)"
    check "Counter still present" "$(grep -qi '+\|increment\|counter' "$TURN3_FILE" && echo true || echo false)"
else
    red "  No HTML output found for Turn 3"
fi

# ─── Summary ───
echo ""
bold "═══ RESULTS ═══"
echo "  Session: $SESSION_ID"
echo "  Passed: $PASS"
echo "  Failed: $FAIL"

if [ $FAIL -eq 0 ]; then
    green "  ALL TESTS PASSED — iterative development works!"
    exit 0
else
    red "  $FAIL test(s) failed"
    exit 1
fi
