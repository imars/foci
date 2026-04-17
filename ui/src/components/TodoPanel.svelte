<!--
  TodoPanel — per-session intra-work todo list.

  Separate from Focus (contract) and reflection journal (post-hoc). User
  writes only in this increment; agents never mutate. Readable by the
  Analyst through GET /api/sessions/{id}/todos (same read-only surface).
-->
<script>
  import { activeSessionId } from '../lib/stores.js';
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
    refresh($activeSessionId);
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
  };
  const STATUS_COLOR = {
    pending: 'var(--text-muted, #8b949e)',
    in_progress: 'var(--warning, #d29922)',
    done: 'var(--success, #3fb950)',
  };
</script>

<section class="todo-panel">
  <header class="flex items-center justify-between mb-2">
    <h3 class="text-[11px] font-semibold uppercase tracking-wide text-[var(--text-secondary)]">
      Todos
    </h3>
    <span class="text-[10px] text-[var(--text-muted)]">
      {todos.filter(t => t.status === 'done').length}/{todos.length}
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
            class:done-row={todo.status === 'done'}
          >
            <button
              onclick={() => cycleStatus(todo)}
              class="shrink-0 w-4 text-center font-mono"
              style="color: {STATUS_COLOR[todo.status]}"
              title={todo.status}
              aria-label="cycle status from {todo.status}"
            >{STATUS_GLYPH[todo.status]}</button>

            <span
              class="flex-1 truncate"
              class:line-through={todo.status === 'done'}
              style:opacity={todo.status === 'done' ? '0.55' : '1'}
            >{todo.text}</span>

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
