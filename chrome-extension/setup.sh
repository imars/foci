#!/usr/bin/env bash
#
# Foci Browser Eyes — one-command setup
#
# 1. Installs the native messaging host manifest
# 2. Launches Brave (or Chrome) with the extension auto-loaded
#
set -euo pipefail

EXT_DIR="$(cd "$(dirname "$0")" && pwd)"
NATIVE_DIR="$EXT_DIR/native-host"

echo ""
echo "╔══════════════════════════════════════════╗"
echo "║   Foci Browser Eyes — Automated Setup    ║"
echo "╚══════════════════════════════════════════╝"
echo ""

# Step 1: Install native messaging host
echo "▸ Installing native messaging host..."
bash "$NATIVE_DIR/install.sh"

# Step 2: Detect browser and launch with extension
echo ""
echo "▸ Launching browser with extension..."

if [[ "$(uname)" == "Darwin" ]]; then
    BRAVE_APP="/Applications/Brave Browser.app"
    CHROME_APP="/Applications/Google Chrome.app"

    if [[ -d "$BRAVE_APP" ]]; then
        echo "  Starting Brave with Foci Browser Eyes loaded..."
        open -a "Brave Browser" --args --load-extension="$EXT_DIR"
    elif [[ -d "$CHROME_APP" ]]; then
        echo "  Starting Chrome with Foci Browser Eyes loaded..."
        open -a "Google Chrome" --args --load-extension="$EXT_DIR"
    else
        echo "  ⚠️  No supported browser found. Load the extension manually:"
        echo "     brave://extensions → Load unpacked → $EXT_DIR"
    fi
elif [[ "$(uname)" == "Linux" ]]; then
    if command -v brave-browser &>/dev/null; then
        echo "  Starting Brave with Foci Browser Eyes loaded..."
        brave-browser --load-extension="$EXT_DIR" &
    elif command -v google-chrome &>/dev/null; then
        echo "  Starting Chrome with Foci Browser Eyes loaded..."
        google-chrome --load-extension="$EXT_DIR" &
    else
        echo "  ⚠️  No supported browser found. Load the extension manually:"
        echo "     brave://extensions → Load unpacked → $EXT_DIR"
    fi
fi

echo ""
echo "✅ Setup complete."
echo ""
echo "The extension connects to Foci automatically via native messaging."
echo "Test it:  curl -X POST http://localhost:8000/api/browser/status"
