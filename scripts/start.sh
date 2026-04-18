#!/usr/bin/env bash
# start.sh — One-line Loki startup with clean state
# Usage: ./scripts/start.sh [port]
#
# What it does:
#   1. Kills any existing server on the port
#   2. Clears Python bytecode cache (prevents stale .pyc issues)
#   3. Rebuilds Svelte UI (vite build)
#   4. Starts Loki with uvicorn --reload (auto-reloads on .py/.yaml changes)
#
# Note: Once running, Python code changes auto-reload via uvicorn.
#       Only restart if you change dependencies or hit cache issues.
set -e

PORT="${1:-7860}"
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

# Activate venv (try common locations)
for venv in "$PROJECT_DIR/../foci-venv" "$PROJECT_DIR/foci-venv" "$PROJECT_DIR/.venv"; do
    if [ -f "$venv/bin/activate" ]; then
        source "$venv/bin/activate"
        break
    fi
done

# Add TeX Live to PATH (basictex installs here)
if [ -d "/Library/TeX/texbin" ]; then
    export PATH="/Library/TeX/texbin:$PATH"
fi

echo "=== Loki Startup (port $PORT) ==="

# 1. Kill any existing server on the port
PIDS=$(lsof -ti:"$PORT" 2>/dev/null || true)
if [ -n "$PIDS" ]; then
    echo "Killing existing processes on port $PORT..."
    echo "$PIDS" | xargs kill 2>/dev/null || true
    sleep 1
fi

# 2. Clear Python bytecode cache
echo "Clearing Python cache..."
find src/ -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
find src/ -name "*.pyc" -delete 2>/dev/null || true

# 3. Rebuild Svelte UI
if [ -f "ui/package.json" ]; then
    echo "Rebuilding Svelte UI..."
    if (cd ui && npm run build 2>&1) | tail -1 | grep -q "built"; then
        echo "UI build complete"
    else
        echo "UI build done (check output above if issues)"
    fi
fi

# 4. Start Loki (--no-rebuild since we just built, --reload is in main.py)
echo "Starting Loki..."
echo "Auto-reload is ON — Python/YAML changes apply automatically."
echo "================================================"
python -m src.main --mode api --port "$PORT" --no-rebuild
