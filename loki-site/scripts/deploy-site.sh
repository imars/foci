#!/usr/bin/env bash
# deploy-site.sh — push loki-site changes to Cloudflare Pages.
#
# Commits any dirty loki-site/ files, pushes to origin/main, waits for
# the Cloudflare Pages rebuild, and probes the edge to confirm.
#
# If there are no uncommitted changes but main is ahead of origin, it
# pushes the existing commits.
#
# Usage:
#   loki-site/scripts/deploy-site.sh               # auto-commit + push
#   loki-site/scripts/deploy-site.sh --push-only    # skip commit, just push
#   loki-site/scripts/deploy-site.sh --dry-run      # show what would happen
#
# Run from anywhere inside the repo.

set -euo pipefail

# ---------- helpers ----------
blue()   { printf "\033[34m%s\033[0m\n" "$*"; }
green()  { printf "\033[32m%s\033[0m\n" "$*"; }
yellow() { printf "\033[33m%s\033[0m\n" "$*"; }
red()    { printf "\033[31m%s\033[0m\n" "$*" >&2; }
die()    { red "error: $*"; exit 1; }

# ---------- flags ----------
PUSH_ONLY=false
DRY_RUN=false
for arg in "$@"; do
    case "$arg" in
        --push-only) PUSH_ONLY=true ;;
        --dry-run)   DRY_RUN=true ;;
        --help|-h)   head -14 "$0" | tail -12; exit 0 ;;
        *)           die "unknown flag: $arg" ;;
    esac
done

# ---------- locate repo root ----------
REPO_ROOT=$(git rev-parse --show-toplevel 2>/dev/null) \
    || die "not inside a git repository"
cd "$REPO_ROOT"

SITE_URL="https://loki.foqi.org"
SITE_DIR="loki-site"

[ -d "$SITE_DIR" ] || die "loki-site/ not found at $REPO_ROOT/$SITE_DIR"

# ---------- warn if not on main ----------
BRANCH=$(git rev-parse --abbrev-ref HEAD)
if [ "$BRANCH" != "main" ]; then
    yellow "warning: not on main (currently on '$BRANCH')"
    yellow "Cloudflare Pages auto-deploys from main only."
    printf "Continue anyway? [y/N] "
    read -r ans
    [[ "$ans" =~ ^[Yy]$ ]] || { red "aborted"; exit 1; }
fi

# ---------- stage & commit dirty loki-site files ----------
DIRTY=$(git status --porcelain -- "$SITE_DIR/" | wc -l | tr -d ' ')

if [ "$PUSH_ONLY" = false ] && [ "$DIRTY" -gt 0 ]; then
    blue "→ $DIRTY dirty file(s) under $SITE_DIR/"
    git status --short -- "$SITE_DIR/"

    if [ "$DRY_RUN" = true ]; then
        yellow "[dry-run] would commit the above files"
    else
        git add "$SITE_DIR/"
        TIMESTAMP=$(date +%Y-%m-%d)
        SUMMARY=$(git diff --cached --stat -- "$SITE_DIR/" | tail -1)
        git commit -m "chore(loki-site): update site content ($TIMESTAMP)

$SUMMARY"
        green "  committed"
    fi
elif [ "$DIRTY" -eq 0 ]; then
    blue "→ no uncommitted changes under $SITE_DIR/"
fi

# ---------- check for unpushed commits ----------
AHEAD=$(git rev-list --count "origin/$BRANCH..HEAD" 2>/dev/null || echo 0)

if [ "$AHEAD" -eq 0 ]; then
    green "✓ origin/$BRANCH is up to date — nothing to push."
    exit 0
fi

blue "→ $AHEAD commit(s) ahead of origin/$BRANCH"

# Show which loki-site files differ from origin
CHANGED=$(git diff --name-only "origin/$BRANCH..HEAD" -- "$SITE_DIR/" 2>/dev/null || true)
if [ -n "$CHANGED" ]; then
    blue "  loki-site files in this push:"
    echo "$CHANGED" | sed 's/^/    /'
fi

if [ "$DRY_RUN" = true ]; then
    yellow "[dry-run] would push $AHEAD commit(s) to origin/$BRANCH"
    exit 0
fi

# ---------- push ----------
blue "→ pushing to origin/$BRANCH"
git push origin "$BRANCH"
COMMIT_SHA=$(git rev-parse --short HEAD)
green "  pushed $COMMIT_SHA ($AHEAD commits)"

# ---------- wait for Cloudflare Pages to rebuild ----------
blue "→ waiting ~60s for Cloudflare Pages rebuild…"
for i in $(seq 1 12); do
    sleep 5
    printf "."
done
printf "\n"

# ---------- probe the edge ----------
blue "→ probing edge at $SITE_URL"

# Probe the news page since that's what we update most often
PROBE_URL="${SITE_URL}/news.html?probe=$(date +%s)"
HTTP_CODE=$(curl -so /dev/null -w '%{http_code}' --max-time 20 "$PROBE_URL" || echo "000")

if [ "$HTTP_CODE" = "200" ]; then
    green "  ✓ news.html serving 200 OK"
else
    yellow "  news.html returned HTTP $HTTP_CODE — deploy may still be in flight"
fi

# Also probe the index page
INDEX_URL="${SITE_URL}/?probe=$(date +%s)"
HEADERS=$(curl -sI --max-time 20 "$INDEX_URL" || true)
CF_CACHE=$(printf "%s" "$HEADERS" | awk 'BEGIN{IGNORECASE=1}/^cf-cache-status:/ {print $2}' | tr -d '\r\n ')
CF_RAY=$(printf "%s" "$HEADERS" | awk 'BEGIN{IGNORECASE=1}/^cf-ray:/ {print $2}' | tr -d '\r\n ')

green "  ✓ deploy complete"
green "    cf-cache-status: ${CF_CACHE:-unknown}"
green "    cf-ray: ${CF_RAY:-unknown}"
green "    $SITE_URL"
green "  hard-refresh (⌘⇧R) your browser to pick up the new content."
