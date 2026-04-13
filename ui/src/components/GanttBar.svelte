<script>
  /** @type {{ agent: string, startOffset: number, width: number, status: string, label: string, isActive: boolean, color: string, onclick: (() => void)|undefined }} */
  let { agent, startOffset, width, status, label = '', isActive = false, color = 'var(--accent)', onclick } = $props();
</script>

<!-- svelte-ignore a11y_click_events_have_key_events -->
<!-- svelte-ignore a11y_no_static_element_interactions -->
<div
  class="absolute top-0 h-full rounded-sm flex items-center overflow-hidden cursor-pointer select-none
    {isActive ? 'gantt-active' : ''}"
  style="
    left: {startOffset}px;
    width: {Math.max(width, 3)}px;
    background: {color};
    opacity: {isActive ? 1 : status === 'error' ? 0.9 : 0.6};
    {status === 'error' ? `background: var(--error);` : ''}
  "
  title="{agent}{label ? ` — ${label}` : ''}"
  onclick={onclick}
>
  {#if width > 40 && label}
    <span class="text-[7px] font-bold text-white truncate px-1 drop-shadow-sm"
      style="text-shadow: 0 0 3px rgba(0,0,0,0.6)"
    >{label}</span>
  {/if}
</div>
