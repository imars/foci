#!/usr/bin/env node
// assemble.mjs — splice per-article markdown files into the site templates.
//
// Loki only needs to write new files into loki-site/articles/<section>/.
// This script finds them, sorts newest-first by date, renders the markdown,
// wraps each in the right <article>/<li> block, and injects the results
// between the MARKER comments in the matching .html template.
//
// Frontmatter fields (all but `body` come from the `---` block):
//   slug:        required. Used as the element id and for stable sort.
//   kind:        "headliner" (default) or "listing".
//   category:    required. Small uppercase tag (e.g. "Foci Core · Safety").
//   title:       required.
//   date:        required. ISO yyyy-mm-dd.
//   attribution: headliner only. The text after " · " on the date line.
//
// Markdown subset supported: paragraphs (blank-line split), *em*, **strong**,
// `code`, [text](url). That is intentionally all Loki needs — keeps the
// renderer small enough to read in one sitting and removes the class of
// failures we saw when the LLM was asked to hand-write HTML.
import { readFile, writeFile, readdir } from "node:fs/promises";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const SITE_ROOT = dirname(dirname(fileURLToPath(import.meta.url)));

const SECTIONS = [
  { name: "news", template: "news.html" },
];

// ─── markdown ────────────────────────────────────────────────────────────────

function escapeHtml(s) {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// Render inline markdown. Order matters: code first (so its contents are
// not further processed), then links, then strong, then em.
function renderInline(text) {
  const placeholders = [];
  const stash = (html) => {
    placeholders.push(html);
    return `\u0000${placeholders.length - 1}\u0000`;
  };

  // `code` — stash first so * inside backticks is not italic
  text = text.replace(/`([^`]+)`/g, (_, code) => stash(`<code>${escapeHtml(code)}</code>`));

  // [text](url)
  text = text.replace(
    /\[([^\]]+)\]\(([^)]+)\)/g,
    (_, label, href) => stash(`<a href="${escapeHtml(href)}">${escapeHtml(label)}</a>`),
  );

  // Escape anything left before reintroducing HTML
  text = escapeHtml(text);

  // **strong**
  text = text.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");

  // *em* — italics carry the site's text-text class so the headliner styling
  // matches what was hand-authored before.
  text = text.replace(/\*([^*]+)\*/g, '<em class="text-text">$1</em>');

  // Restore stashed HTML
  text = text.replace(/\u0000(\d+)\u0000/g, (_, i) => placeholders[Number(i)]);
  return text;
}

function renderParagraphs(body) {
  const paragraphs = body
    .split(/\n\s*\n/)
    .map((p) => p.trim())
    .filter(Boolean);
  return paragraphs.map((p) => `<p>${renderInline(p)}</p>`).join("\n            ");
}

function renderPlainText(body) {
  // For listings: collapse to a single paragraph of plain text, no markup.
  return renderInline(body.replace(/\s+/g, " ").trim());
}

// ─── frontmatter ─────────────────────────────────────────────────────────────

function parseFrontmatter(raw) {
  const m = raw.match(/^---\n([\s\S]*?)\n---\n?([\s\S]*)$/);
  if (!m) throw new Error("article missing --- frontmatter block");
  const meta = {};
  for (const line of m[1].split("\n")) {
    const kv = line.match(/^([a-z_]+):\s*(.*)$/);
    if (!kv) continue;
    let value = kv[2].trim();
    // Strip matching surrounding quotes (needed when a title starts with !,
    // contains a colon, etc.).
    if (
      (value.startsWith('"') && value.endsWith('"')) ||
      (value.startsWith("'") && value.endsWith("'"))
    ) {
      value = value.slice(1, -1);
    }
    meta[kv[1]] = value;
  }
  return { meta, body: m[2] };
}

// ─── article block builders ──────────────────────────────────────────────────

function buildHeadliner({ meta, body }) {
  const required = ["slug", "category", "title", "date", "attribution"];
  for (const f of required) {
    if (!meta[f]) throw new Error(`headliner ${meta.slug || "?"}: missing '${f}'`);
  }
  return `        <article class="headliner mb-10" id="${escapeHtml(meta.slug)}">
          <span class="block text-loki text-[0.72rem] font-semibold uppercase tracking-[0.25em] mb-3">${escapeHtml(meta.category)}</span>
          <h2 class="font-display text-2xl md:text-3xl mb-2 text-text">${escapeHtml(meta.title)}</h2>
          <p class="text-text-dim text-xs italic mb-5">${escapeHtml(meta.date)} · ${escapeHtml(meta.attribution)}</p>
          <div class="space-y-4 text-text-muted max-w-[70ch] leading-[1.85]">
            ${renderParagraphs(body)}
          </div>
        </article>`;
}

function buildListing({ meta, body }) {
  const required = ["slug", "category", "title", "date"];
  for (const f of required) {
    if (!meta[f]) throw new Error(`listing ${meta.slug || "?"}: missing '${f}'`);
  }
  return `          <li id="${escapeHtml(meta.slug)}" class="border-b border-border py-6 grid grid-cols-[110px_1fr] gap-6 items-baseline">
            <span class="text-text-dim text-[0.78rem] tabular-nums">${escapeHtml(meta.date)}</span>
            <div>
              <span class="text-loki text-[0.68rem] uppercase tracking-[0.22em]">${escapeHtml(meta.category)}</span>
              <h3 class="font-display text-lg mt-1"><a href="#${escapeHtml(meta.slug)}" class="text-text hover:text-loki-bright">${escapeHtml(meta.title)}</a></h3>
              <p class="text-text-muted text-[0.85rem] mt-2 leading-relaxed">${renderPlainText(body)}</p>
            </div>
          </li>`;
}

// ─── splice ──────────────────────────────────────────────────────────────────

function splice(template, marker, block) {
  const re = new RegExp(
    `(<!-- ${marker}-START -->)[\\s\\S]*?(<!-- ${marker}-END -->)`,
  );
  if (!re.test(template)) {
    throw new Error(`template missing '${marker}' markers`);
  }
  return template.replace(re, `$1\n${block}\n        $2`);
}

// ─── main ────────────────────────────────────────────────────────────────────

async function assembleSection({ name, template }) {
  const articlesDir = join(SITE_ROOT, "articles", name);
  const entries = await readdir(articlesDir);
  const articles = [];
  for (const filename of entries) {
    if (!filename.endsWith(".md")) continue;
    const raw = await readFile(join(articlesDir, filename), "utf8");
    articles.push(parseFrontmatter(raw));
  }
  // Newest first by date, with slug as a stable tiebreaker.
  articles.sort((a, b) => {
    if (a.meta.date !== b.meta.date) return a.meta.date < b.meta.date ? 1 : -1;
    return a.meta.slug < b.meta.slug ? -1 : 1;
  });

  const headliners = articles
    .filter((a) => (a.meta.kind || "headliner") === "headliner")
    .map(buildHeadliner)
    .join("\n\n");
  const listings = articles
    .filter((a) => a.meta.kind === "listing")
    .map(buildListing)
    .join("\n\n");

  const templatePath = join(SITE_ROOT, template);
  let html = await readFile(templatePath, "utf8");
  html = splice(html, "HEADLINERS", headliners);
  html = splice(html, "LISTINGS", listings);
  await writeFile(templatePath, html);
  console.log(
    `assembled ${name}: ${articles.length} article(s) ` +
      `(${articles.filter((a) => a.meta.kind === "listing").length} listing) ` +
      `→ ${template}`,
  );
}

async function main() {
  for (const section of SECTIONS) {
    await assembleSection(section);
  }
}

main().catch((err) => {
  console.error(`assemble: ${err.message}`);
  process.exit(1);
});
