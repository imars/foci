<script>
  import { onMount } from 'svelte';
  import { activeWorkspace } from '../lib/stores.js';
  import {
    fetchWorkspaceUpstream,
    fetchWorkspaceIssues,
    fetchWorkspacePRs,
    fetchWorkspaceCI,
    pushWorkspaceBranch,
    createWorkspacePR,
  } from '../lib/api.js';

  /** @type {{branch?: string}} */
  let { branch = '' } = $props();

  let upstream = $state(null);
  let issues = $state(null);
  let prs = $state(null);
  let ciRuns = $state(null);
  let loading = $state({ up: false, iss: false, pr: false, ci: false });
  let error = $state('');

  // Expanded sections
  let openUp = $state(true);
  let openIss = $state(false);
  let openPr = $state(false);
  let openBranch = $state(true);

  // Push/PR dialog state
  let pushConfirm = $state(false);
  let prDialog = $state(false);
  let prTitle = $state('');
  let prBody = $state('');
  let busy = $state(false);
  let status = $state('');

  async function refreshUpstream() {
    if (!$activeWorkspace) return;
    loading.up = true;
    try { upstream = await fetchWorkspaceUpstream($activeWorkspace.id); }
    catch (e) { error = e.message; }
    finally { loading.up = false; }
  }

  async function refreshIssues() {
    if (!$activeWorkspace) return;
    loading.iss = true;
    try { issues = (await fetchWorkspaceIssues($activeWorkspace.id)).issues; }
    catch (e) { error = e.message; }
    finally { loading.iss = false; }
  }

  async function refreshPRs() {
    if (!$activeWorkspace) return;
    loading.pr = true;
    try { prs = (await fetchWorkspacePRs($activeWorkspace.id)).prs; }
    catch (e) { error = e.message; }
    finally { loading.pr = false; }
  }

  async function refreshCI() {
    if (!$activeWorkspace || !branch) return;
    loading.ci = true;
    try { ciRuns = (await fetchWorkspaceCI($activeWorkspace.id, branch)).runs; }
    catch (e) { error = e.message; }
    finally { loading.ci = false; }
  }

  async function doPush() {
    if (!$activeWorkspace || !branch) return;
    busy = true;
    status = '';
    try {
      await pushWorkspaceBranch($activeWorkspace.id, branch);
      status = `✅ Pushed ${branch}`;
      pushConfirm = false;
      refreshCI();
    } catch (e) {
      status = `❌ ${e.message}`;
    } finally {
      busy = false;
    }
  }

  async function doPR() {
    if (!$activeWorkspace || !branch || !prTitle.trim()) return;
    busy = true;
    status = '';
    try {
      const res = await createWorkspacePR($activeWorkspace.id, {
        branch, title: prTitle.trim(), body: prBody,
      });
      status = `✅ Opened ${res.url}`;
      prDialog = false;
      prTitle = '';
      prBody = '';
      refreshPRs();
    } catch (e) {
      status = `❌ ${e.message}`;
    } finally {
      busy = false;
    }
  }

  function ciDot(run) {
    if (!run) return '○';
    if (run.status !== 'completed') return '◌';
    return run.conclusion === 'success' ? '●' : '✕';
  }

  function ciColor(run) {
    if (!run) return 'var(--text-muted)';
    if (run.status !== 'completed') return 'var(--warning)';
    return run.conclusion === 'success' ? '#10b981' : '#ef4444';
  }
</script>

{#if $activeWorkspace}
  <div class="p-3 text-xs text-[var(--text-secondary)] overflow-y-auto">
    <div class="mb-2 pb-2 border-b border-[var(--border)]">
      <div class="font-semibold text-[var(--text-primary)]">{$activeWorkspace.name}</div>
      <div class="text-[10px] text-[var(--text-muted)] truncate">{$activeWorkspace.root}</div>
      {#if $activeWorkspace.origin}
        <div class="text-[10px] text-[var(--text-muted)] truncate">{$activeWorkspace.origin}</div>
      {/if}
    </div>

    <!-- Branch section -->
    <div class="mb-2">
      <button
        class="w-full text-left flex items-center justify-between py-1 hover:text-[var(--text-primary)]"
        onclick={() => (openBranch = !openBranch)}
      >
        <span class="font-semibold">Session branch</span>
        <span>{openBranch ? '−' : '+'}</span>
      </button>
      {#if openBranch}
        <div class="pl-2">
          {#if branch}
            <div class="text-[10px] text-[var(--text-muted)]">{branch}</div>
            <div class="flex gap-2 mt-1">
              <button
                class="px-2 py-1 border border-[var(--border)] rounded hover:bg-[var(--bg-primary)] text-[10px]"
                onclick={() => (pushConfirm = true)}
                disabled={busy}
              >Push branch</button>
              <button
                class="px-2 py-1 border border-[var(--border)] rounded hover:bg-[var(--bg-primary)] text-[10px]"
                onclick={() => { prDialog = true; prTitle = ''; prBody = ''; }}
                disabled={busy}
              >Open PR</button>
              <button
                class="px-2 py-1 border border-[var(--border)] rounded hover:bg-[var(--bg-primary)] text-[10px]"
                onclick={refreshCI}
                disabled={loading.ci}
              >CI</button>
            </div>
            {#if ciRuns}
              <div class="mt-2 flex flex-col gap-1">
                {#each ciRuns as r}
                  <div class="flex items-center gap-2 text-[10px]">
                    <span style="color: {ciColor(r)}">{ciDot(r)}</span>
                    <span class="truncate">{r.workflowName}</span>
                    <span class="text-[var(--text-muted)]">{r.status}/{r.conclusion ?? '—'}</span>
                  </div>
                {/each}
              </div>
            {/if}
          {:else}
            <div class="text-[10px] text-[var(--text-muted)]">
              No active task branch. Run a task to create one.
            </div>
          {/if}
        </div>
      {/if}
    </div>

    <!-- Upstream section -->
    <div class="mb-2">
      <button
        class="w-full text-left flex items-center justify-between py-1 hover:text-[var(--text-primary)]"
        onclick={() => { openUp = !openUp; if (openUp && !upstream) refreshUpstream(); }}
      >
        <span class="font-semibold">Upstream ({$activeWorkspace.default_branch})</span>
        <span>{openUp ? '−' : '+'}</span>
      </button>
      {#if openUp}
        <div class="pl-2">
          <button
            class="text-[10px] text-[var(--text-muted)] hover:text-[var(--text-primary)]"
            onclick={refreshUpstream}
            disabled={loading.up}
          >{loading.up ? 'Fetching…' : '↻ Refresh'}</button>
          {#if upstream && upstream.commits}
            <div class="flex flex-col gap-1 mt-1">
              {#each upstream.commits as c}
                <div class="text-[10px] truncate">
                  <span class="text-[var(--text-muted)]">{c.short_sha}</span>
                  {' '}{c.subject}
                </div>
              {/each}
            </div>
          {/if}
        </div>
      {/if}
    </div>

    <!-- Issues section -->
    <div class="mb-2">
      <button
        class="w-full text-left flex items-center justify-between py-1 hover:text-[var(--text-primary)]"
        onclick={() => { openIss = !openIss; if (openIss && !issues) refreshIssues(); }}
      >
        <span class="font-semibold">Issues</span>
        <span>{openIss ? '−' : '+'}</span>
      </button>
      {#if openIss}
        <div class="pl-2">
          {#if loading.iss}
            <div class="text-[10px] text-[var(--text-muted)]">Loading…</div>
          {:else if issues && issues.length}
            <div class="flex flex-col gap-1 mt-1">
              {#each issues as i}
                <a
                  href={i.url}
                  target="_blank"
                  rel="noreferrer"
                  class="text-[10px] truncate text-[var(--text-secondary)] hover:text-[var(--accent)]"
                >#{i.number} {i.title}</a>
              {/each}
            </div>
          {:else if issues}
            <div class="text-[10px] text-[var(--text-muted)]">No open issues.</div>
          {/if}
        </div>
      {/if}
    </div>

    <!-- PRs section -->
    <div class="mb-2">
      <button
        class="w-full text-left flex items-center justify-between py-1 hover:text-[var(--text-primary)]"
        onclick={() => { openPr = !openPr; if (openPr && !prs) refreshPRs(); }}
      >
        <span class="font-semibold">Pull requests</span>
        <span>{openPr ? '−' : '+'}</span>
      </button>
      {#if openPr}
        <div class="pl-2">
          {#if loading.pr}
            <div class="text-[10px] text-[var(--text-muted)]">Loading…</div>
          {:else if prs && prs.length}
            <div class="flex flex-col gap-1 mt-1">
              {#each prs as p}
                <a
                  href={p.url}
                  target="_blank"
                  rel="noreferrer"
                  class="text-[10px] truncate text-[var(--text-secondary)] hover:text-[var(--accent)] flex items-center gap-1"
                >
                  <span style="color: {ciColor(p.latest_run)}">{ciDot(p.latest_run)}</span>
                  #{p.number} {p.title}
                </a>
              {/each}
            </div>
          {:else if prs}
            <div class="text-[10px] text-[var(--text-muted)]">No open PRs.</div>
          {/if}
        </div>
      {/if}
    </div>

    {#if status}
      <div class="mt-2 text-[10px] whitespace-pre-wrap">{status}</div>
    {/if}
    {#if error}
      <div class="mt-2 text-[10px] text-red-400 whitespace-pre-wrap">{error}</div>
    {/if}

    <!-- Push confirm dialog -->
    {#if pushConfirm}
      <div
        class="fixed inset-0 z-50 bg-black/60 flex items-center justify-center"
        role="presentation"
        onclick={() => (pushConfirm = false)}
      >
        <div
          class="bg-[var(--bg-secondary)] border border-[var(--border)] rounded p-4 w-[400px]"
          onclick={(e) => e.stopPropagation()}
          role="dialog"
        >
          <div class="text-sm font-semibold mb-2">Push branch?</div>
          <div class="text-xs text-[var(--text-muted)] mb-3">
            Will run:
            <pre class="text-[10px] bg-[var(--bg-primary)] p-1 rounded mt-1">git push -u origin {branch}</pre>
            in <span class="text-[var(--text-secondary)]">{$activeWorkspace.root}</span>
          </div>
          <div class="flex justify-end gap-2">
            <button
              class="px-3 py-1 text-xs border border-[var(--border)] rounded"
              onclick={() => (pushConfirm = false)}
              disabled={busy}
            >Cancel</button>
            <button
              class="px-3 py-1 text-xs bg-[var(--accent)] text-[var(--bg-primary)] rounded"
              onclick={doPush}
              disabled={busy}
            >{busy ? 'Pushing…' : 'Push'}</button>
          </div>
        </div>
      </div>
    {/if}

    <!-- PR dialog -->
    {#if prDialog}
      <div
        class="fixed inset-0 z-50 bg-black/60 flex items-center justify-center"
        role="presentation"
        onclick={() => (prDialog = false)}
      >
        <div
          class="bg-[var(--bg-secondary)] border border-[var(--border)] rounded p-4 w-[500px]"
          onclick={(e) => e.stopPropagation()}
          role="dialog"
        >
          <div class="text-sm font-semibold mb-2">Open pull request</div>
          <div class="text-[10px] text-[var(--text-muted)] mb-2">
            gh pr create --head {branch} (in {$activeWorkspace.name})
          </div>
          <input
            type="text"
            class="w-full bg-[var(--bg-primary)] border border-[var(--border)] rounded px-2 py-1 text-xs mb-2"
            placeholder="PR title"
            bind:value={prTitle}
            disabled={busy}
          />
          <textarea
            class="w-full bg-[var(--bg-primary)] border border-[var(--border)] rounded px-2 py-1 text-xs h-24 mb-2"
            placeholder="PR body (optional)"
            bind:value={prBody}
            disabled={busy}
          ></textarea>
          <div class="flex justify-end gap-2">
            <button
              class="px-3 py-1 text-xs border border-[var(--border)] rounded"
              onclick={() => (prDialog = false)}
              disabled={busy}
            >Cancel</button>
            <button
              class="px-3 py-1 text-xs bg-[var(--accent)] text-[var(--bg-primary)] rounded"
              onclick={doPR}
              disabled={busy || !prTitle.trim()}
            >{busy ? 'Opening…' : 'Create PR'}</button>
          </div>
        </div>
      </div>
    {/if}
  </div>
{:else}
  <div class="p-3 text-xs text-[var(--text-muted)]">
    No workspace bound. Click the workspace chip in the sidebar to bind one.
  </div>
{/if}
