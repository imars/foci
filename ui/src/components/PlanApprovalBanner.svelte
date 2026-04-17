<!--
  PlanApprovalBanner — surfaces the plan-approval gate (focus_013 inc.3).

  Listens to the `events` store for a `plan_pending` event, renders an
  "Approve plan" banner, and POSTs /api/tasks/{id}/plan/approve on click.
  Auto-hides when a `plan_approved`, `plan_timeout`, or `task_complete`
  event follows. Renders nothing when the gate is off (no event emitted).
-->
<script>
  import { events, currentTaskId } from '../lib/stores.js';

  let pending = $state(null);  // {content, timestamp, timeout_s}
  let approving = $state(false);
  let error = $state(null);

  $effect(() => {
    const evs = $events;
    // Walk the events forward, tracking the most recent plan_pending
    // that hasn't been resolved by a subsequent plan_approved / timeout
    // / task_complete.
    let current = null;
    for (const e of evs) {
      if (e.event_type === 'plan_pending') {
        current = e;
      } else if (
        current && (
          e.event_type === 'plan_approved' ||
          e.event_type === 'plan_timeout' ||
          e.event_type === 'task_complete' ||
          e.event_type === 'error'
        )
      ) {
        current = null;
      }
    }
    if (current) {
      pending = {
        content: current.content || 'Plan ready for approval.',
        timestamp: current.timestamp,
        timeout_s: current.metadata?.timeout_s,
      };
    } else {
      pending = null;
      error = null;
    }
  });

  async function approve() {
    const tid = $currentTaskId;
    if (!tid) return;
    approving = true;
    error = null;
    try {
      const r = await fetch(`/api/tasks/${tid}/plan/approve`, { method: 'POST' });
      if (!r.ok) {
        const detail = await r.text();
        throw new Error(`HTTP ${r.status}: ${detail}`);
      }
    } catch (e) {
      error = e.message;
    } finally {
      approving = false;
    }
  }
</script>

{#if pending}
  <div
    class="plan-banner flex items-center justify-between gap-3 px-4 py-2
           border-b border-[var(--warning,#d29922)]
           bg-[color-mix(in_srgb,var(--warning,#d29922)_15%,transparent)]"
    role="status"
    aria-live="polite"
  >
    <div class="flex-1 min-w-0">
      <div class="text-[11px] font-semibold uppercase tracking-wider
                  text-[var(--warning,#d29922)]">
        Plan approval required
      </div>
      <div class="text-[11px] text-[var(--text-secondary,#8b949e)] truncate">
        {pending.content}
      </div>
      {#if error}
        <div class="text-[10px] text-[var(--error,#f85149)]" role="alert">
          {error}
        </div>
      {/if}
    </div>
    <button
      type="button"
      onclick={approve}
      disabled={approving}
      class="px-3 py-1 text-[11px] font-semibold rounded
             bg-[var(--success,#3fb950)] text-white
             disabled:opacity-50 disabled:cursor-not-allowed"
      aria-label="Approve proposed plan"
    >{approving ? 'Approving…' : 'Approve plan'}</button>
  </div>
{/if}
