(function () {
  const vscode = acquireVsCodeApi();
  const statusEl = document.getElementById("status");
  const sessionEl = document.getElementById("session");
  const logEl = document.getElementById("log");
  const form = document.getElementById("form");
  const input = document.getElementById("input");
  const cancelBtn = document.getElementById("cancel");
  const newSessionBtn = document.getElementById("newSession");

  function appendBlock(cls, label, text) {
    const wrap = document.createElement("div");
    wrap.className = "msg " + cls;
    if (label) {
      const head = document.createElement("div");
      head.className = "msg-head";
      head.textContent = label;
      wrap.appendChild(head);
    }
    const body = document.createElement("div");
    body.className = "msg-body";
    body.textContent = text;
    wrap.appendChild(body);
    logEl.appendChild(wrap);
    logEl.scrollTop = logEl.scrollHeight;
  }

  function appendFile(ev) {
    // Events without task_slug/version render as non-clickable info
    // rows (researcher/architect emit transient YAML artifacts that
    // live only in metadata.artifact_content; coder/tester writes
    // include both fields and are reachable via /api/output/<path>).
    const meta = ev.metadata || {};
    const filename = (meta.filename || ev.content || "").trim();
    const taskSlug = (meta.task_slug || "").trim();
    const version = meta.version;
    const hasVersion = version != null && version !== "";
    const onDisk = Boolean(taskSlug && hasVersion);

    const rawEntries = Array.isArray(meta.artifacts) && meta.artifacts.length
      ? meta.artifacts
      : [filename];
    const entries = rawEntries
      .map((e) => (typeof e === "string" ? e.trim() : ""))
      .filter(Boolean);
    if (entries.length === 0) return; // malformed; skip silently

    const wrap = document.createElement("div");
    wrap.className = "file-block";
    const head = document.createElement("div");
    head.className = "file-head";
    head.textContent = `📄 ${ev.agent || "agent"} wrote`;
    wrap.appendChild(head);

    for (const f of entries) {
      const row = document.createElement("div");
      row.className = "file-row" + (onDisk ? " clickable" : "");
      row.textContent = onDisk
        ? `${taskSlug}/v${version}/${f}`
        : `${f} (in-memory artifact)`;
      if (onDisk) {
        const path = `${taskSlug}/v${version}/${f}`;
        row.title = `Open /api/output/${path}`;
        row.addEventListener("click", () => {
          vscode.postMessage({ type: "openOutput", path });
        });
      }
      wrap.appendChild(row);
    }

    logEl.appendChild(wrap);
    logEl.scrollTop = logEl.scrollHeight;
  }

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    const value = input.value.trim();
    if (!value) return;
    input.value = "";
    vscode.postMessage({ type: "submit", prompt: value });
  });

  cancelBtn.addEventListener("click", () => {
    vscode.postMessage({ type: "cancel" });
    statusEl.textContent = "Cancelled.";
  });

  newSessionBtn.addEventListener("click", () => {
    vscode.postMessage({ type: "newSession" });
  });

  // Submit on Cmd/Ctrl+Enter, newline on Enter.
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
      e.preventDefault();
      form.requestSubmit();
    }
  });

  window.addEventListener("message", (e) => {
    const msg = e.data;
    if (!msg) return;
    if (msg.type === "status") {
      statusEl.textContent = msg.text;
    } else if (msg.type === "session") {
      sessionEl.textContent = msg.sessionId
        ? "Session " + String(msg.sessionId).slice(0, 8)
        : "No session";
      sessionEl.title = msg.sessionId || "No session yet";
    } else if (msg.type === "reset") {
      logEl.textContent = "";
      statusEl.textContent = "New session.";
    } else if (msg.type === "banner") {
      const wrap = document.createElement("div");
      wrap.className = "banner";
      wrap.textContent = msg.text;
      logEl.appendChild(wrap);
      logEl.scrollTop = logEl.scrollHeight;
    } else if (msg.type === "userPrompt") {
      appendBlock("user", "You", msg.text);
    } else if (msg.type === "event") {
      const ev = msg.event || {};
      if (ev.event_type === "output_written") {
        appendFile(ev);
        return;
      }
      const label = ev.agent ? `${ev.agent} · ${ev.event_type}` : ev.event_type;
      const text = ev.content || "";
      const meta = ev.metadata && Object.keys(ev.metadata).length
        ? JSON.stringify(ev.metadata)
        : "";
      if (text || (meta && ev.event_type !== "agent_start")) {
        appendBlock("agent", label, text || meta);
      }
    }
  });
})();
