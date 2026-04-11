#!/usr/bin/env bash
#
# Foci Browser Eyes — install native messaging host (non-interactive)
#
# The extension ID is deterministic (key embedded in manifest.json).
# Installs for both Brave and Chrome if their directories exist.
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
HOST_SCRIPT="$SCRIPT_DIR/foci_browser_host.py"
EXT_ID="kmandfemfklbdofeainndaajghjnaejl"

chmod +x "$HOST_SCRIPT"

write_manifest() {
    local nm_dir="$1"
    local browser="$2"
    mkdir -p "$nm_dir"
    cat > "$nm_dir/com.foci.browser.json" <<EOF
{
  "name": "com.foci.browser",
  "description": "Foci Browser Eyes — native messaging host for Loki browser automation",
  "path": "$HOST_SCRIPT",
  "type": "stdio",
  "allowed_origins": [
    "chrome-extension://$EXT_ID/"
  ]
}
EOF
    echo "  ✅ $browser: $nm_dir/com.foci.browser.json"
}

echo ""
echo "=== Foci Browser Eyes — Native Host Installer ==="
echo "Extension ID: $EXT_ID (deterministic)"
echo ""

INSTALLED=0

if [[ "$(uname)" == "Darwin" ]]; then
    BRAVE_DIR="$HOME/Library/Application Support/BraveSoftware/Brave-Browser"
    CHROME_DIR="$HOME/Library/Application Support/Google/Chrome"
elif [[ "$(uname)" == "Linux" ]]; then
    BRAVE_DIR="$HOME/.config/BraveSoftware/Brave-Browser"
    CHROME_DIR="$HOME/.config/google-chrome"
else
    echo "❌ Unsupported OS: $(uname)"
    exit 1
fi

if [[ -d "$BRAVE_DIR" ]]; then
    write_manifest "$BRAVE_DIR/NativeMessagingHosts" "Brave"
    INSTALLED=1
fi

if [[ -d "$CHROME_DIR" ]]; then
    write_manifest "$CHROME_DIR/NativeMessagingHosts" "Chrome"
    INSTALLED=1
fi

if [[ "$INSTALLED" -eq 0 ]]; then
    echo "❌ Neither Brave nor Chrome found. Install one first."
    exit 1
fi

echo ""
echo "Done. Restart your browser for changes to take effect."
