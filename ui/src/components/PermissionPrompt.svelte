<!--
  PermissionPrompt — interactive ASK round-trip banner (focus_017 inc.3).

  Mirrors PlanApprovalBanner: listens for permission_pending events in
  the SSE stream and renders a compact Allow / Deny / Always-allow
  triplet. Submitting hits the decide endpoint; the banner auto-hides
  on permission_resolved / task_complete / error.
-->
<script>
  import { events, currentTaskId } from '../lib/stores.js';

  let pending = $state(null);  // {id, skill, action, content}
  let submitting = $state(false);
  let error = $state(null);

  $effect(() => {
    const evs = $events;
    // Walk events forward tracking the most recent pending that hasn't
    // been resolved by a later permission_resolved / task_complete.
    let current = null;
    for (const e of evs) {
      if (e.event_type === 'permission_pending') {
        current = e;
      } else if (current && (
        e.event_type === 'permission_resolved' ||
        e.event_type === 'task_complete' ||
        e.event_type === 'error'
      )) {
        current = null;
      }
    }
    if (current) {
      pending = {
        id: current.metadata?.request_id,
        skill: current.metadata?.skill || '',
        action: current.metadata?.action || '',
        proactivity: current.metadata?.proactivity,
      };
    } else {
      pending = null;
      error = null;
    }
  });

  async function decide(decision, remember) {
    const tid = $currentTaskId;
    if (!tid || !pending?.id) return;
    submitting = true;
    error = null;
    try {
      const r = await fetch(
        `/api/tasks/${tid}/permissions/${pending.id}/decide`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ decision, remember }),
        }
      );
      if (!r.ok) {
        const text = await r.text();
        throw new Error(`HTTP ${r.status}: ${text}`);
      }
    } catch (e) {
      error = e.message;
    } finally {
      submitting = false;
    }
  }
</script>

{#if pending}
  <div
    class="permission-banner flex items-center justify-between gap-3 px-4 py-2
           border-b border-[var(--warning,#d29922)]
           bg-[color-mix(in_srgb,var(--warning,#d29922)_12%,transparent)]"
    role="status"
    aria-live="polite"
  >
    <div class="flex-1 min-w-0">
      <div class="text-[11px] font-semibold uppercase tracking-wider
                  text-[var(--warning,#d29922)]">
        Permission required
      </div>
      <div class="text-[11px] text-[var(--text-secondary,#8b949e)] truncate">
        <code class="font-mono">{pending.skill}.{pending.action}</code>
        <span class="opacity-60">
          · proactivity {pending.proactivity}
        </span>
      </div>
      {#if error}
        <div class="text-[10px] text-[var(--error,#f85149)]" role="alert">
          {error}
        </div>
      {/if}
    </div>
    <div class="flex items-center gap-1 shrink-0">
      <button
        type="button"
        onclick={() => decide('deny', false)}
        disabled={submitting}
        class="px-3 py-1 text-[11px] rounded
               border border-[var(--border,#30363d)]
               text-[var(--text-secondary,#8b949e)]
               hover:border-[var(--error,#f85149)]
               disabled:opacity-50 disabled:cursor-not-allowed"
      >Deny</button>
      <button
        type="button"
        onclick={() => decide('allow', false)}
        disabled={submitting}
        class="px-3 py-1 text-[11px] font-semibold rounded
               bg-[var(--accent,#58a6ff)] text-white
               disabled:opacity-50 disabled:cursor-not-allowed"
      >Allow once</button>
      <button
        type="button"
        onclick={() => decide('allow', true)}
        disabled={submitting}
        class="px-3 py-1 text-[11px] font-semibold rounded
               bg-[var(--success,#3fb950)] text-white
               disabled:opacity-50 disabled:cursor-not-allowed"
        title="Allow now and remember this decision for the session"
      >Always allow</button>
    </div>
  </div>
{/if}
