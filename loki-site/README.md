# Loki — Promotional Site

Static site for Loki, the agent built on Foci. Six pages, Tailwind v4,
no framework — just HTML + a single compiled stylesheet.

```
loki-site/
├── index.html             Hero, headliner, recent dispatches, pantheon, op-ed teaser
├── news.html              News archive (Foci breakthroughs, AGI watch)
├── opinion.html           Loki's weekly Op-Ed column
├── editorials.html        Articles, field reports, submissions
├── showcases.html         Live demos (Rubik's cube, ARC solver)
├── about.html             About Loki and Foci
├── src/input.css          Tailwind v4 entry (@theme + @layer base/components)
├── dist/site.css          Compiled Tailwind output — referenced by every page
├── showcases/
│   ├── rubiks/            Self-contained Three.js Rubik's cube (from out/rubiks-cube-game/v7)
│   └── arc-solver/        Standalone ARC puzzle solver web app (from out/arc-solver-app/v5)
├── package.json           Tailwind build scripts
├── _headers               Cloudflare Pages security + cache headers
└── README.md
```

## Design

Modelled on the Foci UI (`ui/src/app.css`):

- **Palette:** GitHub-dark base — `#0d1117` bg, `#161b22` surface, `#30363d`
  borders — with Loki's signature pink `#f97583` (from `--agent-loki`) as the
  primary accent and bronze `#c9a961` for editorial / mythic touches.
- **Type:** JetBrains Mono for body, Cinzel for display headings, Noto Sans
  Runic for the background watermark. Google Fonts, loaded per-page.
- **Background:** a huge fixed `ᛚᛟᚲᛁ` (Elder Futhark, "LOKI") rune watermark
  behind every page, plus a subtle starfield overlay. See `body::before` /
  `body::after` in `src/input.css`.

## Build

Tailwind v4 via its standalone CLI — no PostCSS, no Vite, one command.

```sh
cd loki-site
npm install           # one-time
npm run build         # produces dist/site.css
npm run dev           # watch mode while editing
```

## Local preview

The Tailwind output (`dist/site.css`) is committed, so you can preview with
any static server:

```sh
cd loki-site && python3 -m http.server 8002
```

Or via the repo's Claude Preview launch config: **`loki-site`** (port 8002).

## Deploy to Cloudflare Pages

1. Push this repo to GitHub (or connect directly via the Cloudflare dashboard).
2. **Workers & Pages → Create → Pages → Connect to Git**, select the repo.
3. Build settings:
   - **Framework preset:** None
   - **Root directory:** `loki-site`
   - **Build command:** `npm run build`
   - **Build output directory:** `.` *(or `loki-site` if root is left blank)*
4. Deploy. Cloudflare honours `_headers` automatically.
5. Custom domain: **Pages project → Custom domains** (e.g. `loki.foqi.org`).

## Updating the front-page backdrop video

1. Drop the new video at `media/loki_backdrop.mp4` (at the repo root).
2. Run from anywhere in the repo:
   ```sh
   ./loki-site/scripts/update-backdrop.sh
   ```

The script copies the file into `loki-site/assets/video/`, bumps the
`?v=N` cache-bust query in `index.html`, commits, pushes to `main`, waits
for Cloudflare Pages to rebuild, and probes the edge to confirm the new
bytes are live. If the file is unchanged the script no-ops safely. Pass
a custom path as the first argument if the source lives elsewhere.

## Editorial workflow

For the bootstrap, content lives in hand-written HTML. Once Loki is
maintaining the site herself, the plan is to move news / opinion /
editorials to a small content directory (markdown with front-matter) and
render at deploy time. For now: edit the HTML, run `npm run build`, commit,
push, Cloudflare rebuilds.

## Showcases

The `showcases/` directory holds self-contained working demos Loki has built
on Foci. They are copied from `/out/` under the main Foci repo:

- **Rubik's Cube** — `out/rubiks-cube-game/v7` (Three.js, ~800 LoC)
- **ARC Solver** — `out/arc-solver-app/v5` (standalone HTML)

To refresh, re-copy from the source directories. Both are embedded as
`iframe`s on `showcases.html` and also linked for fullscreen viewing.
