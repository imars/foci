<script>
  /** @type {string} */
  let { agent = 'system', small = false } = $props();

  const colors = {
    planner: 'var(--agent-planner)',
    researcher: 'var(--agent-researcher)',
    architect: 'var(--agent-architect)',
    coder: 'var(--agent-coder)',
    tester: 'var(--agent-tester)',
    executor: 'var(--agent-executor)',
    loki: 'var(--agent-loki)',
    system: 'var(--agent-system)',
  };

  const color = $derived(colors[agent] || colors.system);
</script>

<span
  class="inline-flex items-center rounded font-bold uppercase tracking-wider shrink-0 {small ? 'px-1.5 py-0 text-[9px]' : 'px-2 py-0.5 text-xs'}"
  style="color: {color}; background: color-mix(in srgb, {color} 15%, transparent); border: 1px solid color-mix(in srgb, {color} 30%, transparent);"
>
  {agent}
</span>
