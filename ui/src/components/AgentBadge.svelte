<script>
  /** @type {string} */
  let { agent = 'system' } = $props();

  const colors = {
    planner: 'var(--agent-planner)',
    researcher: 'var(--agent-researcher)',
    architect: 'var(--agent-architect)',
    coder: 'var(--agent-coder)',
    tester: 'var(--agent-tester)',
    executor: 'var(--agent-executor)',
    system: 'var(--agent-system)',
  };

  const color = $derived(colors[agent] || colors.system);
</script>

<span
  class="inline-flex items-center px-2 py-0.5 rounded text-xs font-bold uppercase tracking-wider shrink-0"
  style="color: {color}; background: color-mix(in srgb, {color} 15%, transparent); border: 1px solid color-mix(in srgb, {color} 30%, transparent);"
>
  {agent}
</span>
