#!/usr/bin/env bash
# update-backdrop.sh — one-shot deploy for the Loki front-page backdrop video.
#
# Drops a new video file into the site, bumps the cache-bust query in
# index.html, commits both files to main, pushes, and probes the CDN edge
# to confirm the new bytes are live.
#
# Usage:
#   loki-site/scripts/update-backdrop.sh                   # uses media/loki_backdrop.mp4
#   loki-site/scripts/update-backdrop.sh path/to/new.mp4   # uses a custom path
#
# Run from anywhere inside the repo — the script resolves paths from the
# repo root. Cloudflare Pages auto-deploys from the main branch in ~60–90s.

set -euo pipefail

# ---------- helpers ----------
blue()   { printf "\033[34m%s\033[0m\n" "$*"; }
green()  { printf "\033[32m%s\033[0m\n" "$*"; }
yellow() { printf "\033[33m%s\033[0m\n" "$*"; }
red()    { printf "\033[31m%s\033[0m\n" "$*" >&2; }
die()    { red "error: $*"; exit 1; }

# ---------- locate repo root ----------
REPO_ROOT=$(git rev-parse --show-toplevel 2>/dev/null) \
    || die "not inside a git repository"
cd "$REPO_ROOT"

# ---------- paths ----------
SRC="${1:-media/loki_backdrop.mp4}"
DEST="loki-site/assets/video/loki_backdrop.mp4"
INDEX="loki-site/index.html"
SITE_URL="https://loki.foqi.org"

[ -f "$SRC" ]   || die "source video not found: $SRC"
[ -f "$INDEX" ] || die "index.html not found: $INDEX"

# ---------- short-circuit if nothing changed ----------
if [ -f "$DEST" ] && cmp -s "$SRC" "$DEST"; then
    yellow "source and dest are already identical — nothing to deploy."
    exit 0
fi

# ---------- warn if not on main ----------
BRANCH=$(git rev-parse --abbrev-ref HEAD)
if [ "$BRANCH" != "main" ]; then
    yellow "warning: not on main (currently on '$BRANCH')"
    yellow "the site auto-deploys from main — commits to other branches will not go live."
    printf "Continue anyway? [y/N] "
    read -r ans
    [[ "$ans" =~ ^[Yy]$ ]] || { red "aborted"; exit 1; }
fi

# ---------- stop if there are unrelated staged loki-site changes ----------
if ! git diff --cached --quiet -- loki-site/; then
    die "you have already-staged changes under loki-site/ — commit or reset them first"
fi

# ---------- copy the file ----------
SRC_SIZE=$(du -h "$SRC" | awk '{print $1}')
blue "→ copying $SRC → $DEST ($SRC_SIZE)"
cp "$SRC" "$DEST"

# ---------- bump cache-bust version ----------
CURRENT_V=$(grep -oE 'loki_backdrop\.mp4\?v=[0-9]+' "$INDEX" | head -1 | grep -oE '[0-9]+$') \
    || die "could not find loki_backdrop.mp4?v=N in $INDEX"
[ -n "$CURRENT_V" ] || die "cache-bust version empty in $INDEX"
NEW_V=$((CURRENT_V + 1))
blue "→ bumping cache-bust: ?v=$CURRENT_V → ?v=$NEW_V"

# Portable in-place sed (macOS uses BSD sed which needs an explicit backup ext)
sed -i.bak "s|loki_backdrop\.mp4?v=${CURRENT_V}|loki_backdrop.mp4?v=${NEW_V}|g" "$INDEX"
rm -f "$INDEX.bak"

# ---------- commit & push ----------
blue "→ committing"
git add "$DEST" "$INDEX"
git -c commit.gpgsign=false commit -m "chore(loki-site): update front-page backdrop video (v${NEW_V})

New revision from ${SRC} (${SRC_SIZE}). Bumps cache-bust to ?v=${NEW_V}."

blue "→ pushing to origin/$BRANCH"
git push origin "$BRANCH"
COMMIT_SHA=$(git rev-parse --short HEAD)
green "  pushed $COMMIT_SHA"

# ---------- wait for Cloudflare Pages to rebuild ----------
blue "→ waiting 45s for Cloudflare Pages to rebuild…"
for i in $(seq 1 9); do
    sleep 5
    printf "."
done
printf "\n"

# ---------- probe the edge ----------
blue "→ probing edge at $SITE_URL"
PROBE_URL="${SITE_URL}/assets/video/loki_backdrop.mp4?probe=$(date +%s)"
HEADERS=$(curl -sI --max-time 20 "$PROBE_URL" || true)

EDGE_LEN=$(printf "%s" "$HEADERS" | awk 'BEGIN{IGNORECASE=1}/^content-length:/ {print $2}' | tr -d '\r\n ')
LOCAL_LEN=$(wc -c <"$DEST" | tr -d ' ')
CF_CACHE=$(printf "%s" "$HEADERS" | awk 'BEGIN{IGNORECASE=1}/^cf-cache-status:/ {print $2}' | tr -d '\r\n ')

if [ -z "$EDGE_LEN" ]; then
    yellow "  edge did not return a content-length yet. The deploy may still be in flight."
    yellow "  rerun this probe later:"
    yellow "    curl -sI '$PROBE_URL'"
elif [ "$EDGE_LEN" = "$LOCAL_LEN" ]; then
    green "  ✓ new video live — $EDGE_LEN bytes served (cf-cache-status: ${CF_CACHE:-unknown})"
    green "  ✓ https://loki.foqi.org"
    green "  hard-refresh (⌘⇧R) your browser to pick up the new ?v=${NEW_V} URL."
else
    yellow "  edge is serving $EDGE_LEN bytes, but the local file is $LOCAL_LEN bytes."
    yellow "  cloudflare may not have finished deploying yet. Wait another minute and re-probe:"
    yellow "    curl -sI '$PROBE_URL'"
fi
