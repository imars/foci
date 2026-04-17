#!/usr/bin/env bash
# test-loki.sh — Submit a prompt to Loki API and stream results
# Usage: ./test-loki.sh ["your prompt here"]
#        ./test-loki.sh                          # runs default PDF test
set -e

PORT="${LOKI_PORT:-7860}"
BASE="http://localhost:$PORT"
PROMPT="${1:-Please produce an informative pdf, containing last weeks important AGI announcements and discoveries. Include images, links and journalistic copy.}"

# Check server is running
if ! curl -s "$BASE/" >/dev/null 2>&1; then
    echo "Loki not running on port $PORT. Run ./scripts/start.sh first."
    exit 1
fi

echo "Submitting: ${PROMPT:0:80}..."
RESPONSE=$(curl -s -X POST "$BASE/api/tasks" \
    -H "Content-Type: application/json" \
    -d "{\"prompt\": \"$PROMPT\", \"session_id\": \"cli-test-$(date +%s)\"}")

TASK_ID=$(echo "$RESPONSE" | python3 -c "import sys,json; print(json.load(sys.stdin)['task_id'])" 2>/dev/null)
if [ -z "$TASK_ID" ]; then
    echo "Failed to submit task: $RESPONSE"
    exit 1
fi
echo "Task: $TASK_ID"

# Poll for completion
echo "Waiting for pipeline..."
while true; do
    STATUS=$(curl -s "$BASE/api/tasks/$TASK_ID" 2>/dev/null || echo '{"status":"unknown"}')
    STATE=$(echo "$STATUS" | python3 -c "import sys,json; print(json.load(sys.stdin).get('status','unknown'))" 2>/dev/null)

    if [ "$STATE" = "complete" ] || [ "$STATE" = "completed" ]; then
        echo "Done!"
        break
    elif [ "$STATE" = "error" ] || [ "$STATE" = "failed" ]; then
        echo "Failed: $STATUS"
        exit 1
    elif [ "$STATE" = "unknown" ]; then
        # Task may have completed and been cleaned up — check output
        sleep 2
        break
    fi
    sleep 5
    echo -n "."
done

# Show results
echo ""
echo "=== Output ==="
find out/ -name "*.pdf" -newer /tmp/.loki_test_marker 2>/dev/null | while read f; do
    echo "PDF: $f ($(wc -c < "$f" | tr -d ' ') bytes)"
done
