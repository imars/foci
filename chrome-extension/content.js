/**
 * Foci Browser Eyes — Content Script
 *
 * Injected into every page.  Handles DOM-level commands dispatched
 * from the background service worker.
 */

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  handleMessage(msg).then(sendResponse).catch((err) => {
    sendResponse({ ok: false, error: String(err) });
  });
  return true; // keep channel open for async response
});

async function handleMessage(msg) {
  const { action } = msg;

  switch (action) {
    case "ping":
      return { ok: true };

    case "extract_text":
      return extractText(msg.selector);

    case "extract_html":
      return extractHtml(msg.selector);

    case "click":
      return clickElement(msg.selector);

    case "type":
      return typeText(msg.selector, msg.text);

    case "scroll":
      return scrollPage(msg.direction, msg.amount);

    case "find_elements":
      return findElements(msg.query);

    case "get_meta":
      return getMeta();

    default:
      return { ok: false, error: `Unknown content action: ${action}` };
  }
}

// ── DOM actions ─────────────────────────────────────────────────────

function extractText(selector) {
  const el = selector ? document.querySelector(selector) : document.body;
  if (!el) return { ok: false, error: `Element not found: ${selector}` };
  return { ok: true, text: el.innerText };
}

function extractHtml(selector) {
  const el = selector ? document.querySelector(selector) : document.documentElement;
  if (!el) return { ok: false, error: `Element not found: ${selector}` };
  return { ok: true, html: el.outerHTML };
}

function clickElement(selector) {
  const el = document.querySelector(selector);
  if (!el) return { ok: false, error: `Element not found: ${selector}` };

  // Scroll into view then click
  el.scrollIntoView({ behavior: "instant", block: "center" });
  el.click();
  return { ok: true };
}

function typeText(selector, text) {
  const el = document.querySelector(selector);
  if (!el) return { ok: false, error: `Element not found: ${selector}` };

  el.scrollIntoView({ behavior: "instant", block: "center" });
  el.focus();

  // Clear existing value
  if ("value" in el) {
    el.value = "";
  }

  // Dispatch realistic input events
  for (const char of text) {
    el.dispatchEvent(new KeyboardEvent("keydown", { key: char, bubbles: true }));
    el.dispatchEvent(new KeyboardEvent("keypress", { key: char, bubbles: true }));
    if ("value" in el) {
      el.value += char;
    }
    el.dispatchEvent(new InputEvent("input", { data: char, inputType: "insertText", bubbles: true }));
    el.dispatchEvent(new KeyboardEvent("keyup", { key: char, bubbles: true }));
  }

  el.dispatchEvent(new Event("change", { bubbles: true }));
  return { ok: true };
}

function scrollPage(direction = "down", amount = 500) {
  const dir = {
    up: [0, -amount],
    down: [0, amount],
    left: [-amount, 0],
    right: [amount, 0],
  }[direction] || [0, amount];

  window.scrollBy({ left: dir[0], top: dir[1], behavior: "smooth" });
  return { ok: true, scrollX: window.scrollX, scrollY: window.scrollY };
}

function findElements(query) {
  // Try CSS selector first, then fall back to text search
  let elements = [];
  try {
    const nodes = document.querySelectorAll(query);
    elements = Array.from(nodes).slice(0, 50).map(summarizeElement);
  } catch {
    // Not a valid CSS selector — search by visible text
    const walker = document.createTreeWalker(
      document.body,
      NodeFilter.SHOW_ELEMENT,
      {
        acceptNode(node) {
          const text = node.innerText || node.textContent || "";
          if (text.toLowerCase().includes(query.toLowerCase())) {
            return NodeFilter.FILTER_ACCEPT;
          }
          return NodeFilter.FILTER_SKIP;
        },
      }
    );

    let node;
    while ((node = walker.nextNode()) && elements.length < 50) {
      elements.push(summarizeElement(node));
    }
  }

  return { ok: true, count: elements.length, elements };
}

function summarizeElement(el) {
  const rect = el.getBoundingClientRect();
  return {
    tag: el.tagName.toLowerCase(),
    id: el.id || undefined,
    className: el.className || undefined,
    text: (el.innerText || "").slice(0, 200),
    href: el.href || undefined,
    src: el.src || undefined,
    rect: {
      x: Math.round(rect.x),
      y: Math.round(rect.y),
      width: Math.round(rect.width),
      height: Math.round(rect.height),
    },
    selector: buildSelector(el),
  };
}

function buildSelector(el) {
  if (el.id) return `#${CSS.escape(el.id)}`;

  const parts = [];
  let current = el;
  while (current && current !== document.body) {
    let part = current.tagName.toLowerCase();
    if (current.id) {
      parts.unshift(`#${CSS.escape(current.id)}`);
      break;
    }
    const parent = current.parentElement;
    if (parent) {
      const siblings = Array.from(parent.children).filter(
        (s) => s.tagName === current.tagName
      );
      if (siblings.length > 1) {
        const idx = siblings.indexOf(current) + 1;
        part += `:nth-of-type(${idx})`;
      }
    }
    parts.unshift(part);
    current = current.parentElement;
  }
  return parts.join(" > ");
}

function getMeta() {
  const metas = {};
  document.querySelectorAll("meta").forEach((m) => {
    const key = m.getAttribute("name") || m.getAttribute("property");
    if (key) metas[key] = m.getAttribute("content");
  });
  return {
    title: document.title,
    url: location.href,
    metas,
  };
}
