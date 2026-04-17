<!--
  ProactivityMigrationBanner — one-shot notice after focus_018 relabel.

  Appears only when:
    - the user's persisted proactivity is 1 (formerly 'Suggestive')
    - the dismissal flag is absent in localStorage

  Clicking Dismiss writes a flag so the banner never returns for this
  browser profile. Details link surfaces docs/PROACTIVITY_MIGRATION.md.
-->
<script>
  import { proactivityLevel } from '../lib/stores.js';

  const DISMISS_KEY = 'foci.proactivity-018-banner-dismissed';
  let shown = $state(false);

  $effect(() => {
    try {
      const dismissed = typeof localStorage !== 'undefined'
        && localStorage.getItem(DISMISS_KEY) === '1';
      shown = !dismissed && $proactivityLevel === 1;
    } catch {
      shown = false;
    }
  });

  function dismiss() {
    try {
      localStorage.setItem(DISMISS_KEY, '1');
    } catch {}
    shown = false;
  }
</script>

{#if shown}
  <div
    class="proactivity-migration flex items-center gap-3 px-4 py-2
           border-b border-[var(--accent,#58a6ff)]
           bg-[color-mix(in_srgb,var(--accent,#58a6ff)_12%,transparent)]"
    role="status"
    aria-live="polite"
  >
    <div class="flex-1 min-w-0">
      <div class="text-[11px] font-semibold uppercase tracking-wider
                  text-[var(--accent,#58a6ff)]">
        Proactivity labels changed
      </div>
      <div class="text-[11px] text-[var(--text-secondary,#8b949e)]">
        Level 1 is now <b>Chat</b> — Loki decides per-turn whether to
        spawn agents. If you want the old "auto-run pipeline on build
        prompts" behaviour, cycle to level 2 (<b>Active</b>).
        &nbsp;·&nbsp;
        <a href="https://github.com/imars/foci/blob/main/docs/PROACTIVITY_MIGRATION.md"
           target="_blank" rel="noreferrer"
           class="underline hover:text-[var(--accent,#58a6ff)]">
          details
        </a>
      </div>
    </div>
    <button
      type="button"
      onclick={dismiss}
      class="px-2 py-1 text-[11px] rounded
             border border-[var(--border,#30363d)]
             text-[var(--text-secondary,#8b949e)]
             hover:border-[var(--accent,#58a6ff)]"
    >Got it</button>
  </div>
{/if}
