# loki-site Design Guide

Durable rules for building pages in `loki-site/`. If you are an agent, read
this before you write a single line of HTML for this directory. The truth is
in code (`loki-site/src/input.css`); this file is the shortest path to getting
the code right on the first pipeline completion.

## 1. Palette — use exactly these hex values

From `loki-site/src/input.css` (the `@theme` block). Never invent new
values, never substitute approximations.

```css
--color-bg:            #0d1117;
--color-bg-2:          #010409;
--color-surface:       #161b22;
--color-surface-2:     #1c2128;
--color-border:        #30363d;
--color-border-light:  #21262d;
--color-text:          #e6edf3;
--color-text-muted:    #8b949e;
--color-text-dim:      #6e7681;

/* Loki's signature — used sparingly, always for accent never body */
--color-loki:          #f97583;
--color-loki-bright:   #ffa0ac;
--color-loki-dim:      #8b4049;

/* Editorial bronze — for mythic / publication labels */
--color-bronze:        #c9a961;
--color-bronze-bright: #e4c27a;
--color-bronze-dim:    #8a7340;

/* Secondary accent, sparing */
--color-accent:        #58a6ff;
```

Inline `<style>` on standalone demo pages should reproduce these as
CSS custom properties under `:root`. Pages that consume `dist/site.css`
inherit them automatically.

## 2. Fonts — three families, no others

```css
--font-mono:    'JetBrains Mono', ui-monospace, monospace;
--font-display: 'Cinzel', 'Times New Roman', serif;
--font-rune:    'Noto Sans Runic', serif;
```

Load via Google Fonts:

```html
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Cinzel:wght@400;500;600;700&family=JetBrains+Mono:wght@300;400;500;600&family=Noto+Sans+Runic&display=swap" rel="stylesheet">
```

- `--font-mono` — body text, inputs, code.
- `--font-display` — `h1`–`h4`, brand wordmark. Letter-spacing `0.02em`, weight 600, line-height 1.25.
- `--font-rune` — the ᛚᛟᚲᛁ rune character and nothing else.

## 3. Backdrop — every page gets the rune watermark + starfield

Paste verbatim:

```css
body::before {
  content: "ᛚᛟᚲᛁ";
  position: fixed;
  top: 50%; left: 50%;
  transform: translate(-50%, -50%);
  font-family: var(--font-rune);
  font-size: clamp(18rem, 42vw, 58rem);
  color: rgba(249, 117, 131, 0.028);
  letter-spacing: 0.15em;
  white-space: nowrap;
  pointer-events: none;
  z-index: 0;
  user-select: none;
  text-shadow: 0 0 120px rgba(249, 117, 131, 0.03);
}

body::after {
  content: "";
  position: fixed; inset: 0;
  background:
    radial-gradient(1px 1px at 20% 30%, rgba(255,255,255,0.22), transparent),
    radial-gradient(1px 1px at 70% 60%, rgba(255,255,255,0.16), transparent),
    radial-gradient(1px 1px at 40% 80%, rgba(255,255,255,0.13), transparent),
    radial-gradient(2px 2px at 85% 20%, rgba(201, 169, 97, 0.18), transparent),
    radial-gradient(1px 1px at 10% 70%, rgba(255,255,255,0.11), transparent);
  pointer-events: none;
  z-index: 0;
}

main, header, footer { position: relative; z-index: 1; }
```

## 4. Runes — Elder Futhark, rendered in Noto Sans Runic

The word "Loki" in Elder Futhark is **ᛚᛟᚲᛁ** (Unicode `U+16DA U+16DF U+16B2 U+16C1`).
Use the literal characters, not images, not SVG, not icon fonts. Common
placements:

- Header brand: `<span class="rune">ᛚᛟᚲᛁ</span>` next to the Cinzel wordmark.
- Watermark: the body backdrop above.
- Floating launcher for a chat widget: `<span class="rune">ᛚᛟ</span>` (two
  runes fit a 56×56 circle; the full four only if the circle is ≥80px).
- Panel header for a chat widget: the full `ᛚᛟᚲᛁ`.

### Unicode-preserving fallbacks (REQUIRED when writing runes or em-dashes)

LLM output pipelines can strip non-ASCII characters silently. Always use an
encoding that survives a plain-text roundtrip:

| Context | Use this, never the bare glyph |
|---|---|
| CSS `content:` for a pseudo-element | `content: "\16DA\16DF\16B2\16C1";` (full rune) or `"\16DA\16DF";` (short) |
| HTML text | `&#x16DA;&#x16DF;&#x16B2;&#x16C1;` |
| Em-dash in HTML | `&mdash;` (never the bare `—` in generated output) |
| Em-dash in CSS `content:` | `"\2014"` |
| Close button label | `&times;` (not `×`) |

If the rune appears as empty `<span></span>` or as `content: ""`, you
generated ASCII-stripped output — re-emit using the escapes above.

## 4b. Page shell — every standalone demo page needs one

A widget without a page is a broken page. Even on a demo whose main
point is the widget, the page itself must render meaningful content
around it. Required structure:

```html
<body>
  <header>
    <nav>
      <span class="rune">&#x16DA;&#x16DF;&#x16B2;&#x16C1;</span>
      <span class="brand">LOKI</span>
      <span class="sep">&middot;</span>
      <span class="crumb">PAGE TITLE</span>
    </nav>
  </header>

  <main class="container">
    <span class="tag">SHORT LABEL</span>
    <h1>Main Heading &mdash; <span class="accent">Accent Word</span></h1>
    <p class="lede">One-to-two-sentence explanation of what this page is.</p>
    <div class="note-card">
      <h2>WHAT YOU'RE LOOKING AT</h2>
      <p>A short paragraph explaining purpose, scope, and any caveats.</p>
    </div>
    <p class="hint">Shortcuts or tips, e.g. <span class="kbd">Esc</span> closes.</p>
  </main>

  <footer>
    <p>Part of the Loki promotional site &middot; <a href="https://loki.foqi.org">loki.foqi.org</a></p>
  </footer>

  <!-- widget markup last -->
</body>
```

Max-width `48rem` on `main.container`, padding `5rem 1.5rem 8rem`.
Footer max-width `48rem`, padding `2rem 1.5rem 3rem`, top border
`1px solid var(--color-border-light)`.

## 5. Widget pattern — accessible floating chat panel

When a page needs an embedded Loki panel, mirror the structure of
`loki-site/embedded-demo.html`:

- Launcher: `<button>` (not a `<div>`), `aria-label="Open Loki chat (demo)"`,
  `aria-expanded`, `aria-controls` pointing at the panel id. Fixed
  bottom-right, 56×56 circle, radial-gradient background pink → light-pink,
  rune glyph in its centre, `1px solid var(--color-loki-dim)` border.
- Panel: `<section role="dialog" aria-modal="false" aria-labelledby="…" aria-hidden="true">`.
  Opens with a class toggle (`.open`). 360×500, bottom-right, surface bg,
  rounded 12px, heavy shadow.
- Messages container: `role="log" aria-live="polite"`.
- Close button: inside panel header, `aria-label="Close"`, font size ~1.1rem,
  hover turns pink.
- Disclaimer row: short text like `demo — not connected to a live backend`
  below the header, muted colour, small font.
- Input + Send: both `disabled` for demo pages, input bound to a placeholder
  literal like `(demo — input disabled)`.
- Keyboard: Esc closes, focus moves into the dialog on open and back to the
  launcher on close.
- Scripted conversation: 4 turns (user &rarr; loki &rarr; user &rarr; loki). User bubbles
  are pink-tinted, right-aligned; Loki bubbles are surface-2, left-aligned.
  Typing indicator: three bouncing dots between user-send and loki-reply.

### Scripted playback (MUST be dynamic, not static HTML)

The messages must NOT be hard-coded in the initial markup. The messages
container starts empty; on `openPanel()`, run an async function that plays
turns sequentially with delays:

```js
const script = [
  { from: 'user', text: 'What is Foci?' },
  { from: 'loki', text: 'Foci is the substrate I live on &mdash; focused agent swarms, versioned goals, Git-native memory.' },
  { from: 'user', text: 'Show me something you built.' },
  { from: 'loki', text: 'See /showcases &mdash; a Rubik\u2019s cube solver and an ARC puzzle solver, both hand-built.' }
];
async function play() {
  for (const turn of script) {
    if (turn.from === 'user') { await delay(500); addBubble('user', turn.text); }
    else { const t = addTyping(); await delay(1200); t.remove(); addBubble('loki', turn.text); }
  }
}
```

Each Loki reply is preceded by the typing-dots bubble, which is removed
when the reply lands. Only play once per page load (guard with a flag).

## 6. Typography rules

- `h1` uses `clamp(2.5rem, 6vw, 3.75rem)`, Cinzel 600, accented word in
  `var(--color-loki)`.
- Lede paragraph: `color: var(--color-text-muted)`, `font-size: 1rem`,
  `line-height: 1.8`, `max-width: 36rem`.
- Label pills (`.tag`): uppercase, `letter-spacing: 0.28em`, pink border
  at `var(--color-loki-dim)`, translucent bg.
- Editorial notes get a `.note-card`: surface bg, border, h2 in
  `var(--color-bronze)` uppercase tracking `0.18em`.
- Keyboard hints (`.kbd`): bordered, surface bg, bottom-border double width.

## 7. Anti-patterns — the tester must reject these

- **Font Awesome** (or any `cdnjs.cloudflare.com/ajax/libs/font-awesome/…`
  link, any `<i class="fa-…">` element). Use the rune instead.
- **Emoji-as-icon** as a substitute for the rune.
- **Auto-opening** a dialog on page load (`setTimeout(openPanel, …)`).
- **Invented marketing copy** — forbidden phrases include
  "Easy Integration", "Customizable", "AI-powered responses",
  "LokiWidget.init(", and any made-up SDK surface. The site is not a
  product landing page.
- **Invented palette values** — if a hex in the HTML isn't listed in
  §1, it's wrong.
- **Truncated CSS/HTML** — `padding:` with no value, `border: 1` with no
  unit, unclosed `</` tags, orphan selector-less CSS blocks. These are
  LLM-generation artefacts and must fail validation.
- **Replacing the watermark/starfield** with anything else. The `body::before`
  must render the ᛚᛟᚲᛁ rune at the specified size.

## 8. Tester checklist

Any new `loki-site/*.html` page must pass:

1. Every `#` hex colour in the file is in §1's allowlist.
2. `<link>` tags load only Google Fonts for the three families in §2 (no
   Font Awesome, no `cdnjs`).
3. `body::before` contains the literal string `ᛚᛟᚲᛁ` or the file is a
   partial that explicitly opts out.
4. No `fa-…` class names anywhere.
5. Every `<style>` block parses with zero truncations
   (`padding:`/`border: 1`/`border: 1px solid #abc` without full hex).
6. All HTML tags close; no orphan `</` fragments.
7. None of the forbidden marketing phrases from §7 appear.
8. Any dialog has `role="dialog"` and `aria-*` attributes per §5.

## 9. See also

- `loki-site/src/input.css` — the authoritative `@theme` block. Treat this
  as the source of truth; this guide is a projection.
- `loki-site/VOICE.md` — the style guide for prose and headings.
