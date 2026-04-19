<!--
  TodoPanel — per-session intra-work todo list.

  Two write paths coexist:
    * User edits (this form) — CRUD via /api/sessions/{id}/todos.
    * Agent writes (L1 planner seed + L2 pa_runtime phase transitions)
      — atomic replace via PUT /api/sessions/{id}/todos. Agents stream
      todo_state_change SSE events carrying the full `after` list, so
      the panel reflects pipeline progress live.

  Shape supports both: `content` (imperative, from the writer API) and
  `text` (legacy, from the CRUD API) mirror each other. `active_form`
  is the present-continuous label shown while a todo is in_progress.
  `owner` is the layer/agent that wrote the todo (planner, pa_runtime,
  or empty for user-typed).
-->
<script>
  import { activeSessionId, events } from '../lib/stores.js';
  import {
    fetchSessionTodos,
    createSessionTodo,
    updateSessionTodo,
    deleteSessionTodo,
  } from '../lib/api.js';

  let todos = $state([]);
  let draft = $state('');
  let loading = $state(false);
  let error = $state(null);
  // Cursor into the events store: only newer todo_state_change events
  // drive updates, so initial mount doesn't replay the whole history.
  let eventsCursor = 0;

  async function refresh(sessionId) {
    if (!sessionId) {
      todos = [];
      return;
    }
    loading = true;
    error = null;
    try {
      todos = await fetchSessionTodos(sessionId);
    } catch (e) {
      error = e.message;
      todos = [];
    } finally {
      loading = false;
    }
  }

  $effect(() => {
    // Reset the cursor to end-of-stream on session switch — we just
    // refetched the authoritative list via refresh(), so older
    // todo_state_change events would only replay stale state.
    eventsCursor = $events.length;
    refresh($activeSessionId);
  });

  // Agent-driven live updates: whenever new events land, scan for the
  // latest todo_state_change that matches this session and apply its
  // `after` list. Cheap — only the delta since eventsCursor is walked.
  $effect(() => {
    const sid = $activeSessionId;
    if (!sid) return;
    const list = $events;
    if (list.length <= eventsCursor) return;
    let latest = null;
    for (let i = eventsCursor; i < list.length; i++) {
      const e = list[i];
      if (
        e.event_type === 'todo_state_change'
        && e.metadata
        && e.metadata.session_id === sid
      ) {
        latest = e;
      }
    }
    eventsCursor = list.length;
    if (latest && Array.isArray(latest.metadata.after)) {
      todos = latest.metadata.after;
    }
  });

  async function addTodo() {
    const text = draft.trim();
    if (!text || !$activeSessionId) return;
    try {
      const created = await createSessionTodo($activeSessionId, text);
      todos = [...todos, created];
      draft = '';
    } catch (e) {
      error = e.message;
    }
  }

  const STATUS_CYCLE = { pending: 'in_progress', in_progress: 'done', done: 'pending' };

  async function cycleStatus(todo) {
    const next = STATUS_CYCLE[todo.status] || 'pending';
    try {
      const updated = await updateSessionTodo($activeSessionId, todo.id, { status: next });
      todos = todos.map(t => t.id === todo.id ? updated : t);
    } catch (e) {
      error = e.message;
    }
  }

  async function removeTodo(todo) {
    try {
      await deleteSessionTodo($activeSessionId, todo.id);
      todos = todos.filter(t => t.id !== todo.id);
    } catch (e) {
      error = e.message;
    }
  }

  function onKey(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      addTodo();
    }
  }

  const STATUS_GLYPH = {
    pending: '○',
    in_progress: '◐',
    done: '●',
    completed: '●',
  };
  const STATUS_COLOR = {
    pending: 'var(--text-muted, #8b949e)',
    in_progress: 'var(--warning, #d29922)',
    done: 'var(--success, #3fb950)',
    completed: 'var(--success, #3fb950)',
  };

  // Label rule — Claude-Code-style: imperative when idle, present-
  // continuous while actively running. Falls back to `text` for
  // legacy user-typed todos that don't carry `content`/`active_form`.
  function todoLabel(todo) {
    if (todo.status === 'in_progress' && todo.active_form) {
      return todo.active_form;
    }
    return todo.content || todo.text || '';
  }

  // "done" and "completed" both represent a closed todo.
  function isDone(status) {
    return status === 'done' || status === 'completed';
  }
</script>

<section class="todo-panel">
  <header class="flex items-center justify-between mb-2">
    <h3 class="text-[11px] font-semibold uppercase tracking-wide text-[var(--text-secondary)]">
      Todos
    </h3>
    <span class="text-[10px] text-[var(--text-muted)]">
      {todos.filter(t => isDone(t.status)).length}/{todos.length}
    </span>
  </header>

  {#if error}
    <div class="text-[10px] text-[var(--error,#f85149)] mb-2" role="alert">{error}</div>
  {/if}

  {#if !$activeSessionId}
    <div class="text-[11px] text-[var(--text-muted)] italic">No active session.</div>
  {:else}
    <form
      class="flex items-center gap-2 mb-2"
      onsubmit={(e) => { e.preventDefault(); addTodo(); }}
    >
      <input
        type="text"
        bind:value={draft}
        onkeydown={onKey}
        placeholder="Add a todo…"
        class="flex-1 px-2 py-1 text-[11px] bg-[var(--bg-primary,#0d1117)]
               border border-[var(--border,#30363d)] rounded
               text-[var(--text-primary,#c9d1d9)]
               focus:outline-none focus:border-[var(--accent,#58a6ff)]"
      />
      <button
        type="submit"
        disabled={!draft.trim() || loading}
        class="px-2 py-1 text-[11px] rounded
               bg-[var(--accent,#58a6ff)] text-white
               disabled:opacity-40 disabled:cursor-not-allowed"
      >Add</button>
    </form>

    {#if loading && todos.length === 0}
      <div class="text-[11px] text-[var(--text-muted)]">Loading…</div>
    {:else if todos.length === 0}
      <div class="text-[11px] text-[var(--text-muted)] italic">No todos yet.</div>
    {:else}
      <ul class="flex flex-col gap-1">
        {#each todos as todo (todo.id)}
          <li
            class="flex items-center gap-2 text-[11px] group"
            class:done-row={isDone(todo.status)}
          >
            <button
              onclick={() => cycleStatus(todo)}
              class="shrink-0 w-4 text-center font-mono"
              style="color: {STATUS_COLOR[todo.status] || STATUS_COLOR.pending}"
              title={todo.status}
              aria-label="cycle status from {todo.status}"
            >{STATUS_GLYPH[todo.status] || STATUS_GLYPH.pending}</button>

            <span
              class="flex-1 truncate"
              class:line-through={isDone(todo.status)}
              style:opacity={isDone(todo.status) ? '0.55' : '1'}
            >{todoLabel(todo)}</span>

            {#if todo.owner}
              <span
                class="shrink-0 text-[9px] uppercase tracking-wide px-1 rounded
                       bg-[var(--bg-primary,#0d1117)] text-[var(--text-muted)]
                       border border-[var(--border,#30363d)]"
                title="Written by {todo.owner}"
              >{todo.owner}</span>
            {/if}

            <button
              onclick={() => removeTodo(todo)}
              class="shrink-0 opacity-0 group-hover:opacity-60 hover:!opacity-100
                     transition-opacity text-[var(--text-muted)]"
              title="Delete"
              aria-label="Delete todo"
            >×</button>
          </li>
        {/each}
      </ul>
    {/if}
  {/if}
</section>

<style>
  .todo-panel {
    padding: 10px 12px;
    border: 1px solid var(--border, #30363d);
    border-radius: 6px;
    background: var(--bg-secondary, #161b22);
  }
</style>
