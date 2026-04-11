/**
 * Foci Browser Eyes — Background Service Worker
 *
 * Connects to the native messaging host (foci_browser_host) and dispatches
 * browser commands received from Loki's BrowserSkill.  Commands that need
 * DOM access are forwarded to the content script; tab-level operations
 * (navigate, screenshot) are handled directly here.
 */

const NATIVE_HOST = "com.foci.browser";
let port = null;

function ensurePort() {
  if (port) return port;
  console.log("[Foci] Connecting to native host:", NATIVE_HOST);
  port = chrome.runtime.connectNative(NATIVE_HOST);

  port.onMessage.addListener((msg) => {
    console.log("[Foci] Received from host:", JSON.stringify(msg).slice(0, 200));
    handleCommand(msg).then((result) => {
      port.postMessage(result);
    }).catch((err) => {
      port.postMessage({ ok: false, error: String(err) });
    });
  });

  port.onDisconnect.addListener(() => {
    const err = chrome.runtime.lastError?.message || "unknown reason";
    console.error("[Foci] Native host disconnected:", err);
    port = null;
  });

  return port;
}

// Auto-connect on startup
ensurePort();

async function getActiveTab() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  return tab;
}

async function ensureContentScript(tabId) {
  try {
    await chrome.tabs.sendMessage(tabId, { action: "ping" });
  } catch {
    await chrome.scripting.executeScript({
      target: { tabId },
      files: ["content.js"],
    });
  }
}

async function sendToContent(tabId, message) {
  await ensureContentScript(tabId);
  return chrome.tabs.sendMessage(tabId, message);
}

async function handleCommand(msg) {
  const { id, action, params = {} } = msg;
  try {
    const result = await dispatch(action, params);
    return { id, ...result };
  } catch (err) {
    return { id, ok: false, error: String(err) };
  }
}

async function dispatch(action, params) {
  switch (action) {
    case "navigate":
      return doNavigate(params);
    case "screenshot":
      return doScreenshot(params);
    case "extract_text":
      return doContentAction("extract_text", params);
    case "extract_html":
      return doContentAction("extract_html", params);
    case "click":
      return doContentAction("click", params);
    case "type":
      return doContentAction("type", params);
    case "scroll":
      return doContentAction("scroll", params);
    case "get_page_info":
      return doGetPageInfo(params);
    case "find_elements":
      return doContentAction("find_elements", params);
    case "eval_js":
      return doEvalJs(params);
    case "fetch_url":
      return doFetchUrl(params);
    case "list_tabs":
      return doListTabs();
    case "ping":
      return { ok: true };
    default:
      return { ok: false, error: `Unknown action: ${action}` };
  }
}

// ── Tab-level commands ──────────────────────────────────────────────

async function doNavigate({ url, tabId }) {
  const tab = tabId
    ? await chrome.tabs.get(tabId)
    : await getActiveTab();
  if (!tab) return { ok: false, error: "No active tab" };

  await chrome.tabs.update(tab.id, { url });

  // Wait for the page to finish loading
  return new Promise((resolve) => {
    const listener = (updatedTabId, changeInfo) => {
      if (updatedTabId === tab.id && changeInfo.status === "complete") {
        chrome.tabs.onUpdated.removeListener(listener);
        chrome.tabs.get(tab.id).then((t) => {
          resolve({ ok: true, url: t.url, title: t.title });
        });
      }
    };
    chrome.tabs.onUpdated.addListener(listener);
    // Timeout after 30s
    setTimeout(() => {
      chrome.tabs.onUpdated.removeListener(listener);
      resolve({ ok: true, url, title: "(timeout waiting for load)" });
    }, 30000);
  });
}

async function doScreenshot({ tabId }) {
  const tab = tabId
    ? await chrome.tabs.get(tabId)
    : await getActiveTab();
  if (!tab) return { ok: false, error: "No active tab" };

  const dataUrl = await chrome.tabs.captureVisibleTab(tab.windowId, {
    format: "png",
  });
  // Strip "data:image/png;base64," prefix
  const base64 = dataUrl.replace(/^data:image\/\w+;base64,/, "");
  return { ok: true, image_base64: base64 };
}

async function doGetPageInfo({ tabId }) {
  const tab = tabId
    ? await chrome.tabs.get(tabId)
    : await getActiveTab();
  if (!tab) return { ok: false, error: "No active tab" };

  let meta = {};
  try {
    meta = await sendToContent(tab.id, { action: "get_meta" });
  } catch { /* content script may not be available */ }

  return {
    ok: true,
    url: tab.url,
    title: tab.title,
    meta,
  };
}

async function doListTabs() {
  const tabs = await chrome.tabs.query({});
  return {
    ok: true,
    tabs: tabs.map((t) => ({
      id: t.id,
      url: t.url,
      title: t.title,
      active: t.active,
    })),
  };
}

async function doEvalJs({ code, tabId }) {
  const tab = tabId
    ? await chrome.tabs.get(tabId)
    : await getActiveTab();
  if (!tab) return { ok: false, error: "No active tab" };

  const [result] = await chrome.scripting.executeScript({
    target: { tabId: tab.id },
    func: async (c) => {
      try {
        let val = eval(c);
        // Await promises so async IIFEs resolve properly
        if (val && typeof val === "object" && typeof val.then === "function") {
          val = await val;
        }
        return { ok: true, result: typeof val === "string" ? val : JSON.stringify(val) };
      } catch (e) {
        return { ok: false, error: String(e) };
      }
    },
    args: [code],
    world: "MAIN",
  });
  return result.result;
}

async function doFetchUrl({ url }) {
  try {
    const resp = await fetch(url, { credentials: "omit" });
    const html = await resp.text();
    return { ok: true, status: resp.status, html };
  } catch (e) {
    return { ok: false, error: String(e) };
  }
}

// ── Content-script-delegated commands ───────────────────────────────

async function doContentAction(action, params) {
  const tabId = params.tabId;
  const tab = tabId
    ? await chrome.tabs.get(tabId)
    : await getActiveTab();
  if (!tab) return { ok: false, error: "No active tab" };

  return sendToContent(tab.id, { action, ...params });
}
