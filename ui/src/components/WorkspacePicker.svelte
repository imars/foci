<script>
  import { onMount } from 'svelte';
  import {
    workspaces,
    workspacePickerOpen,
    activeSessionId,
    sessions,
    activeWorkspace,
  } from '../lib/stores.js';
  import {
    fetchWorkspaces,
    createWorkspace,
    deleteWorkspace,
    updateSessionApi,
  } from '../lib/api.js';

  let tab = $state('pick');              // 'pick' | 'local' | 'clone'
  let localPath = $state('');
  let cloneUrl = $state('');
  let cloneName = $state('');
  let busy = $state(false);
  let error = $state('');

  async function refresh() {
    try {
      const list = await fetchWorkspaces();
      workspaces.set(list);
    } catch (e) {
      error = `Could not load workspaces: ${e.message}`;
    }
  }

  $effect(() => {
    if ($workspacePickerOpen) {
      error = '';
      tab = 'pick';
      refresh();
    }
  });

  async function bindWorkspace(wsId) {
    if (!$activeSessionId) {
      error = 'No active session to bind — create one first.';
      return;
    }
    busy = true;
    try {
      await updateSessionApi($activeSessionId, { workspace_id: wsId });
      // Reflect binding locally so activeWorkspace derives correctly
      sessions.update(list =>
        list.map(s =>
          s.id === $activeSessionId ? { ...s, workspace_id: wsId } : s
        )
      );
      workspacePickerOpen.set(false);
    } catch (e) {
      error = e.message;
    } finally {
      busy = false;
    }
  }

  async function unbindWorkspace() {
    if (!$activeSessionId) return;
    busy = true;
    try {
      await updateSessionApi($activeSessionId, { unset_workspace: true });
      sessions.update(list =>
        list.map(s =>
          s.id === $activeSessionId ? { ...s, workspace_id: null } : s
        )
      );
      workspacePickerOpen.set(false);
    } catch (e) {
      error = e.message;
    } finally {
      busy = false;
    }
  }

  async function addLocal() {
    if (!localPath.trim()) return;
    busy = true;
    error = '';
    try {
      const ws = await createWorkspace({
        kind: 'local',
        path: localPath.trim(),
      });
      await refresh();
      await bindWorkspace(ws.id);
      localPath = '';
    } catch (e) {
      error = e.message;
    } finally {
      busy = false;
    }
  }

  async function addClone() {
    if (!cloneUrl.trim()) return;
    busy = true;
    error = '';
    try {
      const ws = await createWorkspace({
        kind: 'git',
        url: cloneUrl.trim(),
        name: cloneName.trim() || undefined,
      });
      await refresh();
      await bindWorkspace(ws.id);
      cloneUrl = '';
      cloneName = '';
    } catch (e) {
      error = e.message;
    } finally {
      busy = false;
    }
  }

  async function removeWorkspace(wsId, ev) {
    ev.stopPropagation();
    if (!confirm('Deregister this workspace? Files on disk are NOT removed.'))
      return;
    try {
      await deleteWorkspace(wsId);
      await refresh();
    } catch (e) {
      error = e.message;
    }
  }

  function close() {
    workspacePickerOpen.set(false);
  }
</script>

{#if $workspacePickerOpen}
  <div
    class="fixed inset-0 z-50 bg-black/60 flex items-center justify-center"
    onclick={close}
    role="presentation"
  >
    <div
      class="bg-[var(--bg-secondary)] border border-[var(--border)] rounded-md w-[520px] max-h-[80vh] flex flex-col shadow-2xl"
      onclick={(e) => e.stopPropagation()}
      onkeydown={(e) => { if (e.key === 'Escape') close(); }}
      role="dialog"
      tabindex="-1"
      aria-label="Workspace picker"
    >
      <!-- Header -->
      <div class="px-4 py-3 border-b border-[var(--border)] flex items-center justify-between">
        <div class="text-sm font-semibold text-[var(--text-primary)]">Workspace</div>
        <button
          class="text-[var(--text-muted)] hover:text-[var(--text-primary)] text-lg leading-none"
          onclick={close}
          aria-label="Close"
        >×</button>
      </div>

      <!-- Tabs -->
      <div class="flex text-xs border-b border-[var(--border)]">
        {#each ['pick', 'local', 'clone'] as t}
          <button
            class="px-3 py-2 {tab === t
              ? 'text-[var(--accent)] border-b-2 border-[var(--accent)]'
              : 'text-[var(--text-muted)] hover:text-[var(--text-secondary)]'}"
            onclick={() => (tab = t)}
          >
            {t === 'pick' ? 'Pick' : t === 'local' ? 'Local path' : 'Clone URL'}
          </button>
        {/each}
      </div>

      <!-- Body -->
      <div class="flex-1 overflow-y-auto p-4">
        {#if tab === 'pick'}
          {#if $activeWorkspace}
            <div class="mb-3 p-2 border border-[var(--accent)] rounded text-xs">
              <div class="text-[var(--text-muted)]">Current session is bound to</div>
              <div class="text-[var(--text-primary)] font-semibold">{$activeWorkspace.name}</div>
              <div class="text-[var(--text-muted)] truncate">{$activeWorkspace.root}</div>
              <button
                class="mt-1 text-[var(--warning)] hover:underline"
                onclick={unbindWorkspace}
                disabled={busy}
              >Unbind (use Loki's own repo)</button>
            </div>
          {/if}
          {#if $workspaces.length === 0}
            <div class="text-xs text-[var(--text-muted)] text-center py-6">
              No workspaces registered yet. Use "Local path" or "Clone URL" above.
            </div>
          {:else}
            <div class="flex flex-col gap-1">
              {#each $workspaces as ws}
                <button
                  class="flex items-start justify-between p-2 text-left border border-[var(--border)] rounded hover:bg-[var(--bg-primary)] cursor-pointer"
                  onclick={() => bindWorkspace(ws.id)}
                  disabled={busy}
                >
                  <div class="flex-1 min-w-0">
                    <div class="text-xs text-[var(--text-primary)] font-semibold truncate">
                      {ws.name}
                      <span class="text-[var(--text-muted)] font-normal">({ws.kind})</span>
                    </div>
                    <div class="text-[10px] text-[var(--text-muted)] truncate">{ws.root}</div>
                    <div class="text-[10px] text-[var(--text-muted)]">branch: {ws.default_branch}</div>
                  </div>
                  <span
                    class="ml-2 text-[var(--text-muted)] hover:text-[var(--warning)] text-xs"
                    onclick={(e) => removeWorkspace(ws.id, e)}
                    role="button"
                    tabindex="0"
                    onkeydown={(e) => { if (e.key === 'Enter') removeWorkspace(ws.id, e); }}
                  >×</span>
                </button>
              {/each}
            </div>
          {/if}
        {:else if tab === 'local'}
          <div class="flex flex-col gap-2">
            <div class="text-[11px] text-[var(--text-muted)]">
              Absolute path to an existing git repo on this machine.
            </div>
            <input
              type="text"
              class="bg-[var(--bg-primary)] border border-[var(--border)] rounded px-2 py-1 text-xs text-[var(--text-primary)] outline-none"
              placeholder="/Users/you/dev/some-repo"
              bind:value={localPath}
              disabled={busy}
            />
            <button
              class="self-end px-3 py-1 text-xs bg-[var(--accent)] text-[var(--bg-primary)] rounded hover:opacity-90 disabled:opacity-50"
              disabled={busy || !localPath.trim()}
              onclick={addLocal}
            >{busy ? 'Adding…' : 'Register & bind'}</button>
          </div>
        {:else if tab === 'clone'}
          <div class="flex flex-col gap-2">
            <div class="text-[11px] text-[var(--text-muted)]">
              Git URL to clone. Auth uses your existing gh / SSH setup.
            </div>
            <input
              type="text"
              class="bg-[var(--bg-primary)] border border-[var(--border)] rounded px-2 py-1 text-xs text-[var(--text-primary)] outline-none"
              placeholder="git@github.com:owner/repo.git"
              bind:value={cloneUrl}
              disabled={busy}
            />
            <input
              type="text"
              class="bg-[var(--bg-primary)] border border-[var(--border)] rounded px-2 py-1 text-xs text-[var(--text-primary)] outline-none"
              placeholder="display name (optional)"
              bind:value={cloneName}
              disabled={busy}
            />
            <button
              class="self-end px-3 py-1 text-xs bg-[var(--accent)] text-[var(--bg-primary)] rounded hover:opacity-90 disabled:opacity-50"
              disabled={busy || !cloneUrl.trim()}
              onclick={addClone}
            >{busy ? 'Cloning…' : 'Clone & bind'}</button>
          </div>
        {/if}

        {#if error}
          <div class="mt-3 text-xs text-red-400 whitespace-pre-wrap">{error}</div>
        {/if}
      </div>
    </div>
  </div>
{/if}
