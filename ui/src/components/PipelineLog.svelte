<script>
  import { events } from '../lib/stores.js';
  import { detailLevel } from '../lib/stores.js';
  import { getOutputUrl } from '../lib/api.js';
  import AgentBadge from './AgentBadge.svelte';
  import { tick, untrack } from 'svelte';
  import { slide } from 'svelte/transition';

  let scrollContainer = $state(null);
  let expanded = $state(new Set());
  let outputViewVersion = $state({});

  function toggle(key) {
    if (expanded.has(key)) {
      expanded.delete(key);
    } else {
      expanded.add(key);
    }
    expanded = new Set(expanded);
  }

  function isExpanded(key) {
    return expanded.has(key);
  }

  function truncate(text, max = 80) {
    if (!text) return '';
    let first = text.split('\n')[0];
    // Strip markdown code fence markers (e.g. "```python", "```latex") from display
    first = first.replace(/^```\w*\s*$/, '').trim();
    if (!first) {
      // First line was just a fence — grab the next non-empty line
      const lines = text.split('\n');
      for (let i = 1; i < lines.length; i++) {
        const l = lines[i].trim();
        if (l && l !== '```') { first = l; break; }
      }
    }
    return first.length > max ? first.slice(0, max) + '…' : first;
  }

  /**
   * Detail level thresholds:
   * 1 = Critical: error, task_complete
   * 2 = Summary:  + agent_start
   * 3 = Normal:   + output_group
   * 4 = Verbose:  + tester messages
   */
  const LEVEL1_AGENTS = new Set(['loki', 'user']);
  const LEVEL2_AGENTS = new Set(['coder']);
  const LEVEL3_AGENTS = new Set(['planner', 'researcher', 'architect', 'tester']);
  const GROUPABLE_AGENTS = new Set(['planner', 'researcher', 'architect', 'coder', 'tester']);

  function getItemLevel(item) {
    if (item.type === 'user_turn') return 1;
    if (item.type === 'loki_turn') return 1;
    if (item.type === 'output_group') return 2;
    if (item.type === 'agent_group' && item.output) return 2; // coder with output = prominent
    if (item.type === 'agent_group' && item.agent === 'planner') return 4; // planner only at verbose
    if (item.type === 'agent_group') return 3;
    if (item.type === 'file_edit') return 2; // surgical edits — prominent alongside outputs
    if (item.type === 'agent_error') return 1; // always-prominent failure signal
    if (item.type === 'streaming_message') return 2; // streamed agent messages — prominent
    const t = item.event?.event_type;
    const agent = item.event?.agent || '';
    if (t === 'error' || t === 'task_complete') return 1;
    if (LEVEL1_AGENTS.has(agent)) return 1;
    if (LEVEL2_AGENTS.has(agent)) return 2;
    if (LEVEL3_AGENTS.has(agent)) return 3;
    if (agent === 'system') return 4; // system messages verbose-only (task_complete already level 1)
    return 4;
  }

  function buildDisplayItems(eventList) {
    const items = [];
    const outputGroups = {};
    let currentLokiTurn = null;
    let currentAgentGroup = null;

    for (let i = 0; i < eventList.length; i++) {
      const event = eventList[i];

      // User messages
      if (event.agent === 'user') {
        currentAgentGroup = null;
        items.push({
          type: 'user_turn',
          message: event.content,
          timestamp: event.timestamp,
          key: `user-${i}`,
        });
        continue;
      }

      // focus_020 inc.3 — structured errors are always-prominent and
      // render with their own row. Keep this branch ABOVE the Loki-turn
      // grouping below so a loki-origin agent_error (e.g. planner LLM
      // timeout) isn't silently absorbed into the turn summary.
      if (event.event_type === 'agent_error') {
        const kind = event.metadata?.kind || 'unknown';
        items.push({
          type: 'agent_error',
          key: `agent_error-${event.timestamp}-${kind}-${i}`,
          event,
          kind,
          retriable: !!event.metadata?.retriable,
        });
        continue;
      }

      // focus_023 inc.2 — streamed token chunks. Coalesce partial_message
      // deltas into a single 'streaming_message' item keyed by stream_id
      // so a series of partial_message events renders as ONE growing
      // bubble. done=true settles the bubble. A subsequent atomic
      // agent_message with metadata.streamed=true is suppressed (the
      // streamed bubble IS the message).
      if (event.event_type === 'partial_message') {
        const sid = event.metadata?.stream_id || 'unknown';
        let existing = null;
        for (let j = items.length - 1; j >= 0; j--) {
          if (items[j].type === 'streaming_message' && items[j].streamId === sid) {
            existing = items[j];
            break;
          }
        }
        if (!existing) {
          existing = {
            type: 'streaming_message',
            streamId: sid,
            agent: event.agent || 'system',
            key: `stream-${sid}`,
            buffer: '',
            done: false,
            error: '',
            timestamp: event.timestamp,
          };
          items.push(existing);
        }
        if (event.metadata?.done) {
          existing.done = true;
          if (event.metadata?.error) existing.error = event.metadata.error;
        } else if (event.content) {
          existing.buffer += event.content;
        }
        continue;
      }
      if (event.event_type === 'agent_message' && event.metadata?.streamed) {
        // Atomic final landed alongside the streamed bubble — already
        // shown. Skip so we don't double-render.
        continue;
      }

      // Group Loki events into turns
      if (event.agent === 'loki') {
        currentAgentGroup = null;
        if (event.event_type === 'agent_start') {
          currentLokiTurn = {
            type: 'loki_turn',
            status: event.content || 'Loki is thinking...',
            message: null,
            timestamp: event.timestamp,
            key: `loki-${i}`,
          };
          items.push(currentLokiTurn);
        } else if (event.event_type === 'agent_message' && currentLokiTurn) {
          currentLokiTurn.message = event.content;
          currentLokiTurn.status = null; // Clear thinking status
        } else if (event.event_type === 'agent_message') {
          // Loki message without a preceding start — show standalone
          items.push({
            type: 'loki_turn',
            status: null,
            message: event.content,
            timestamp: event.timestamp,
            key: `loki-${i}`,
          });
        }
        continue;
      }

      // Once a coder output group exists, absorb coder/tester events into iteration logs
      {
        const isIterationAgent = event.agent === 'coder' || event.agent === 'tester';
        const isIterationEvent = event.event_type === 'agent_start' || event.event_type === 'agent_message';
        const coderKeys = Object.keys(outputGroups).filter(k => k.endsWith(':coder'));

        if (isIterationAgent && isIterationEvent && coderKeys.length > 0) {
          currentAgentGroup = null;
          const latestKey = coderKeys[coderKeys.length - 1];
          outputGroups[latestKey].iterationEvents.push(event);
          continue;
        }
      }

      // Group planner/researcher/architect/coder/tester start/message events into foldable blocks
      // (output_written events must fall through to the output_group handler below)
      // Coder + tester iterations merge into a single fold-up to avoid clutter
      if (GROUPABLE_AGENTS.has(event.agent) &&
          (event.event_type === 'agent_start' || event.event_type === 'agent_message')) {

        // Merge coder/tester iterations into existing coder group
        const isBuildIteration = (event.agent === 'coder' || event.agent === 'tester');
        if (isBuildIteration && currentAgentGroup &&
            (currentAgentGroup.agent === 'coder' || currentAgentGroup.agent === 'tester')) {
          // Keep absorbing into the coder/tester group
          if (event.event_type === 'agent_start') {
            currentAgentGroup.status = event.content;
          } else {
            currentAgentGroup.messages.push(event);
          }
          // Ensure group is labeled as coder (not tester)
          if (event.agent === 'coder') currentAgentGroup.agent = 'coder';
          continue;
        }

        if (event.event_type === 'agent_start') {
          currentAgentGroup = {
            type: 'agent_group',
            agent: event.agent,
            status: event.content,
            messages: [],
            timestamp: event.timestamp,
            key: `agentgroup-${i}`,
          };
          items.push(currentAgentGroup);
        } else {
          if (currentAgentGroup && currentAgentGroup.agent === event.agent) {
            currentAgentGroup.messages.push(event);
          } else {
            // Message without matching start — create a group for it
            currentAgentGroup = {
              type: 'agent_group',
              agent: event.agent,
              status: null,
              messages: [event],
              timestamp: event.timestamp,
              key: `agentgroup-${i}`,
            };
            items.push(currentAgentGroup);
          }
        }
        continue;
      }

      // Non-groupable agent — reset group tracking
      if (!GROUPABLE_AGENTS.has(event.agent)) {
        currentAgentGroup = null;
      }

      if (event.event_type === 'file_edit') {
        // focus_016 inc.5: surgical-edit events from CoderAgent.run_tool_mode.
        // Render as a compact strip; click routes to OutputPreview when the
        // path resolves under out/.
        const path = event.metadata?.path || event.content || '';
        items.push({
          type: 'file_edit',
          key: `file_edit-${event.timestamp}-${path}`,
          event,
          path,
          bytesChanged: event.metadata?.bytes_changed ?? 0,
          occurrencesReplaced: event.metadata?.occurrences_replaced ?? 0,
          idempotent: !!event.metadata?.idempotent,
        });
        continue;
      }

      if (event.event_type === 'output_written') {
        const slug = event.metadata?.task_slug || 'unknown';
        const agent = event.agent || 'coder';
        // Nest tester validation inside the coder's output group
        const isValidation = event.metadata?.artifact_type === 'validation';
        const coderKey = `${slug}:coder`;
        if (isValidation && outputGroups[coderKey]) {
          outputGroups[coderKey].validation = {
            success: event.metadata?.success,
            content: event.metadata?.artifact_content || null,
          };
          continue;
        }
        const outputKey = `${slug}:${agent}`;
        if (!outputGroups[outputKey]) {
          const groupKey = `output-${slug}-${agent}`;
          const group = {
            slug,
            agent,
            filename: event.metadata?.filename || event.content,
            artifactType: event.metadata?.artifact_type || 'file',
            artifactContent: event.metadata?.artifact_content || null,
            sourceFilename: event.metadata?.source_filename || null,
            sourceCode: event.metadata?.source_code || null,
            artifacts: event.metadata?.artifacts || [],
            success: event.metadata?.success,
            versions: [event],
            iterationEvents: [],
            key: groupKey,
          };
          outputGroups[outputKey] = group;
          // Nest inside the matching agent_group if one is active
          if (currentAgentGroup && currentAgentGroup.agent === agent) {
            group.type = 'embedded_output';
            currentAgentGroup.output = group;
          } else {
            group.type = 'output_group';
            items.push(group);
          }
        } else {
          outputGroups[outputKey].versions.push(event);
        }
      } else {
        items.push({ type: 'event', event, key: `event-${i}` });
      }
    }
    return items;
  }

  const displayItems = $derived(buildDisplayItems($events));

  function getViewVersion(slug, versions) {
    if (slug in outputViewVersion) {
      return Math.min(outputViewVersion[slug], versions.length - 1);
    }
    return versions.length - 1;
  }

  function stepVersion(slug, versions, delta) {
    const current = getViewVersion(slug, versions);
    const next = Math.max(0, Math.min(versions.length - 1, current + delta));
    outputViewVersion = { ...outputViewVersion, [slug]: next };
  }

  $effect(() => {
    const len = $events.length;
    if (len > 0 && scrollContainer) {
      tick().then(() => {
        scrollContainer.scrollTop = scrollContainer.scrollHeight;
      });
    }
  });

  // Sync fold state with detail slider
  // Ascending: auto-expand newly visible items
  // Descending: collapse all expanded items
  let prevDetailLevel = $state($detailLevel);
  $effect(() => {
    const level = $detailLevel;
    const prev = untrack(() => prevDetailLevel);
    const items = untrack(() => displayItems);
    const currentExpanded = untrack(() => expanded);

    let newExpanded;
    if (level < prev) {
      // Descending — fold everything
      newExpanded = new Set();
    } else {
      // Ascending or initial — expand newly visible items, keep existing
      newExpanded = new Set(currentExpanded);
      for (const item of items) {
        if (getItemLevel(item) <= level) {
          newExpanded.add(item.key);
        }
      }
    }
    untrack(() => {
      expanded = newExpanded;
      prevDetailLevel = level;
    });
  });

  function formatTime(ts) {
    return new Date(ts * 1000).toLocaleTimeString('en-US', {
      hour12: false,
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    });
  }
</script>

<div
  bind:this={scrollContainer}
  class="flex-1 overflow-y-auto px-4 pt-3 pb-24 space-y-1"
>
  {#if $events.length === 0}
    <div class="flex items-center justify-center h-full text-[var(--text-muted)]">
      <div class="text-center space-y-2 opacity-75">
        <div class="text-2xl">ᛚᛟᚲᛁ</div>
        <p class="text-xs">Ask Loki anything</p>
      </div>
    </div>
  {:else}
    {#each displayItems as item (item.key)}
      {@const visible = getItemLevel(item) <= $detailLevel}
      <div class="detail-item" class:detail-hidden={!visible}>
      {#if item.type === 'user_turn'}
        <!-- User message -->
        <div class="pt-2 pb-1">
          <div class="flex items-center gap-2 pb-1">
            <span class="text-[10px] font-bold text-[var(--text-muted)] uppercase tracking-wider">You</span>
            <span class="text-[9px] text-[var(--text-muted)] tabular-nums">
              {formatTime(item.timestamp)}
            </span>
          </div>
          <div class="pl-1 text-sm text-[var(--text-secondary)] whitespace-pre-wrap break-words font-[var(--font-sans)] leading-relaxed">
            {item.message}
          </div>
        </div>

      {:else if item.type === 'loki_turn'}
        <!-- Loki chat turn — inline header + plain text message -->
        <div class="pt-2 pb-1">
          <div class="flex items-center gap-2 pb-1">
            <AgentBadge agent="loki" small={true} />
            <span class="text-[9px] text-[var(--text-muted)] tabular-nums">
              {formatTime(item.timestamp)}
            </span>
            {#if item.status}
              <span class="text-xs text-[var(--text-muted)] italic loki-thinking">{item.status}</span>
            {/if}
          </div>
          {#if item.message}
            <div class="pl-1 text-sm text-[var(--text-primary)] whitespace-pre-wrap break-words font-[var(--font-sans)] leading-relaxed">
              {item.message}
            </div>
          {/if}
        </div>

      {:else if item.type === 'output_group'}
        <!-- Grouped output card -->
        {@const versions = item.versions}
        {@const viewIdx = getViewVersion(item.slug, versions)}
        {@const viewEvent = versions[viewIdx]}
        {@const isHtml = (item.filename || '').endsWith('.html')}
        {@const iterEvents = item.iterationEvents || []}
        {@const iterLogKey = `${item.key}-iter`}
        <div class="my-2 rounded-lg border border-[var(--border)] bg-[var(--bg-secondary)] overflow-hidden">
          <button
            class="w-full flex items-center justify-between px-3 py-2 cursor-pointer hover:bg-[var(--bg-tertiary)] transition-colors"
            class:border-b={isExpanded(item.key)}
            class:border-[var(--border-light)]={isExpanded(item.key)}
            onclick={() => toggle(item.key)}
          >
            <div class="flex items-center gap-2">
              <span class="text-xs text-[var(--text-muted)] shrink-0 w-3 chevron" class:rotate-90={isExpanded(item.key)}>&#9654;</span>
              <AgentBadge agent="coder" />
              <span class="text-sm text-[var(--text-secondary)]">
                {item.filename}
              </span>
            </div>
            <div class="flex items-center gap-1">
              {#if versions.length > 1}
                <span class="text-[10px] text-[var(--text-muted)]">{versions.length} versions</span>
              {/if}
              <span class="inline-flex items-center px-2 py-0.5 rounded text-xs font-bold bg-[var(--accent-dim)] text-[var(--accent)]">
                v{viewEvent.metadata?.version || '?'}
              </span>
            </div>
          </button>
          {#if isExpanded(item.key)}
            <div transition:slide={{ duration: 200 }}>
              {#if versions.length > 1}
                <div class="flex items-center justify-center gap-3 px-3 py-1.5 border-b border-[var(--border-light)] bg-[var(--bg-primary)]">
                  <button
                    class="px-1.5 py-0.5 text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)] disabled:opacity-20 transition-colors"
                    disabled={viewIdx === 0}
                    onclick={(e) => { e.stopPropagation(); stepVersion(item.slug, versions, -1); }}
                    title="Previous version"
                  >&#9650;</button>
                  <span class="text-xs text-[var(--text-secondary)] tabular-nums">
                    v{viewEvent.metadata?.version} of {versions.length}
                  </span>
                  <button
                    class="px-1.5 py-0.5 text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)] disabled:opacity-20 transition-colors"
                    disabled={viewIdx === versions.length - 1}
                    onclick={(e) => { e.stopPropagation(); stepVersion(item.slug, versions, 1); }}
                    title="Next version"
                  >&#9660;</button>
                </div>
              {/if}
              {#if isHtml}
                {#key viewIdx}
                  <iframe
                    src={getOutputUrl(`${viewEvent.metadata?.task_slug}/v${viewEvent.metadata?.version}/${item.filename}`)}
                    class="w-full h-64 border-0 bg-white"
                    sandbox="allow-scripts"
                    title="Output v{viewEvent.metadata?.version}"
                  ></iframe>
                {/key}
              {:else}
                <div class="px-3 py-2 text-sm text-[var(--text-secondary)]">
                  Output written: {item.filename} ({viewEvent.metadata?.version || '?'})
                </div>
              {/if}
              {#if iterEvents.length > 0}
                <div class="border-t border-[var(--border-light)]">
                  <button
                    class="w-full flex items-center gap-2 px-3 py-1.5 text-[10px] text-[var(--text-muted)] hover:bg-[var(--bg-tertiary)] transition-colors"
                    onclick={(e) => { e.stopPropagation(); toggle(iterLogKey); }}
                  >
                    <span class="shrink-0 w-2 chevron" class:rotate-90={isExpanded(iterLogKey)}>&#9654;</span>
                    <span>{iterEvents.filter(e => e.event_type === 'agent_message').length} iteration logs</span>
                  </button>
                  {#if isExpanded(iterLogKey)}
                    <div class="px-3 pb-2 space-y-0.5" transition:slide={{ duration: 150 }}>
                      {#each iterEvents as ie}
                        {#if ie.event_type === 'agent_message' && ie.content}
                          <div class="flex items-start gap-2 text-[11px]">
                            <AgentBadge agent={ie.agent} small={true} />
                            <span class="text-[var(--text-muted)] font-[var(--font-mono)] break-words">{truncate(ie.content, 120)}</span>
                          </div>
                        {/if}
                      {/each}
                    </div>
                  {/if}
                </div>
              {/if}
            </div>
          {/if}
        </div>

      {:else if item.type === 'agent_group'}
        <!-- Grouped agent block -->
        <button
          class="w-full text-left flex items-center gap-2 pt-2 pb-0.5 cursor-pointer hover:bg-[var(--bg-tertiary)] rounded transition-colors"
          onclick={() => toggle(item.key)}
        >
          <span class="text-[9px] text-[var(--text-muted)] shrink-0 w-2.5 chevron" class:rotate-90={isExpanded(item.key)}>&#9654;</span>
          <AgentBadge agent={item.agent} small={true} />
          {#if item.output}
            <span class="text-xs text-[var(--text-muted)] truncate flex-1">{item.output.filename}</span>
            <div class="flex items-center gap-1">
              {#if item.output.versions.length > 1}
                <span class="text-[10px] text-[var(--text-muted)]">{item.output.versions.length} versions</span>
              {/if}
              <span class="inline-flex items-center px-2 py-0.5 rounded text-xs font-bold bg-[var(--accent-dim)] text-[var(--accent)]">
                v{item.output.versions[item.output.versions.length - 1].metadata?.version || '?'}
              </span>
            </div>
          {:else if item.status}
            <span class="text-xs text-[var(--text-muted)] truncate flex-1">{truncate(item.status)}</span>
            <div class="flex-1 h-px bg-[var(--border-light)]"></div>
          {:else if item.messages.length > 0}
            <span class="text-xs text-[var(--text-muted)] truncate flex-1">{truncate(item.messages[0].content)}</span>
            <div class="flex-1 h-px bg-[var(--border-light)]"></div>
          {/if}
          <span class="text-[9px] text-[var(--text-muted)] tabular-nums">
            {formatTime(item.timestamp)}
          </span>
        </button>
        {#if isExpanded(item.key)}
          <div transition:slide={{ duration: 150 }}>
            {#if item.messages.length > 0 || item.status}
              <div class="pl-5 space-y-1 py-1">
                {#if item.status}
                  <div class="text-xs text-[var(--text-secondary)]">{item.status}</div>
                {/if}
                {#each item.messages as msg}
                  {#if msg.content}
                    <pre class="text-xs text-[var(--text-primary)] whitespace-pre-wrap break-words m-0 font-[var(--font-mono)]">{msg.content}</pre>
                  {/if}
                {/each}
              </div>
            {/if}
            {#if item.output}
              {@const out = item.output}
              {@const versions = out.versions}
              {@const viewIdx = getViewVersion(out.slug, versions)}
              {@const viewEvent = versions[viewIdx]}
              {@const isHtml = (out.filename || '').endsWith('.html')}
              {@const isPdf = (out.filename || '').endsWith('.pdf')}
              {@const isYaml = out.artifactType === 'yaml'}
              {@const isValidation = out.artifactType === 'validation'}
              {@const iterEvents = out.iterationEvents || []}
              {@const iterLogKey = `${out.key}-iter`}
              {@const sourceKey = `${out.key}-source`}
              {@const contentKey = `${out.key}-content`}
              {@const validationKey = `${out.key}-validation`}
              <div class="rounded-lg border border-[var(--border)] bg-[var(--bg-secondary)] overflow-hidden mx-2 mb-2">
                {#if !isValidation}
                  {@const hasVersion = viewEvent.metadata?.version != null}
                  <div class="flex items-center justify-center gap-3 px-3 py-1.5 border-b border-[var(--border-light)] bg-[var(--bg-primary)]">
                    {#if versions.length > 1}
                      <button
                        class="px-1.5 py-0.5 text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)] disabled:opacity-20 transition-colors"
                        disabled={viewIdx === 0}
                        onclick={(e) => { e.stopPropagation(); stepVersion(out.slug, versions, -1); }}
                        title="Previous version"
                      >&#9650;</button>
                    {/if}
                    {#if hasVersion}
                      <a
                        href={getOutputUrl(`${viewEvent.metadata?.task_slug}/v${viewEvent.metadata?.version}/${out.filename}`)}
                        target="_blank"
                        class="text-xs text-[var(--accent)] tabular-nums hover:underline"
                        title="Open in new tab"
                        onclick={(e) => e.stopPropagation()}
                      >
                        {#if versions.length > 1}v{viewEvent.metadata?.version} of {versions.length}{:else}{out.filename}{/if} &#8599;
                      </a>
                    {:else}
                      <span class="text-xs text-[var(--text-muted)] tabular-nums">{out.filename}</span>
                    {/if}
                    {#if versions.length > 1}
                      <button
                        class="px-1.5 py-0.5 text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)] disabled:opacity-20 transition-colors"
                        disabled={viewIdx === versions.length - 1}
                        onclick={(e) => { e.stopPropagation(); stepVersion(out.slug, versions, 1); }}
                        title="Next version"
                      >&#9660;</button>
                    {/if}
                  </div>
                {/if}
                {#if isHtml}
                  {#key viewIdx}
                    <iframe
                      src={getOutputUrl(`${viewEvent.metadata?.task_slug}/v${viewEvent.metadata?.version}/${out.filename}`)}
                      class="w-full h-64 border-0 bg-white"
                      sandbox="allow-scripts"
                      title="Output v{viewEvent.metadata?.version}"
                    ></iframe>
                  {/key}
                {:else if isPdf}
                  <div class="flex items-center gap-3 px-3 py-2">
                    <span class="text-2xl">📄</span>
                    <div class="flex-1">
                      <div class="text-sm text-[var(--text-primary)] font-medium">{out.filename}</div>
                      <div class="text-[10px] text-[var(--text-muted)]">PDF produced from {out.sourceFilename || 'script'}</div>
                    </div>
                  </div>
                {:else if isValidation}
                  <div class="flex items-center gap-2 px-3 py-2">
                    <span class="text-lg">{out.success ? '✅' : '⚠️'}</span>
                    <span class="text-xs font-bold" style="color: {out.success ? 'var(--success, #3fb950)' : 'var(--warning, #d29922)'}">
                      {out.success ? 'Passed' : 'Issues found'}
                    </span>
                  </div>
                  {#if out.artifactContent}
                    <div class="border-t border-[var(--border-light)]">
                      <button
                        class="w-full flex items-center gap-2 px-3 py-1.5 text-[10px] text-[var(--text-muted)] hover:bg-[var(--bg-tertiary)] transition-colors"
                        onclick={(e) => { e.stopPropagation(); toggle(contentKey); }}
                      >
                        <span class="shrink-0 w-2 chevron" class:rotate-90={isExpanded(contentKey)}>&#9654;</span>
                        <span>Validation details</span>
                      </button>
                      {#if isExpanded(contentKey)}
                        <div class="px-3 pb-2" transition:slide={{ duration: 150 }}>
                          <pre class="text-[11px] text-[var(--text-secondary)] whitespace-pre-wrap break-words m-0 font-[var(--font-mono)] max-h-36 overflow-y-auto bg-[var(--bg-primary)] rounded p-2">{out.artifactContent}</pre>
                        </div>
                      {/if}
                    </div>
                  {/if}
                {:else if isYaml}
                  <div class="flex items-center gap-2 px-3 py-2">
                    <span class="text-lg">📋</span>
                    <span class="text-xs text-[var(--text-primary)] font-medium">{out.filename}</span>
                  </div>
                  {#if out.artifactContent}
                    <div class="border-t border-[var(--border-light)]">
                      <button
                        class="w-full flex items-center gap-2 px-3 py-1.5 text-[10px] text-[var(--text-muted)] hover:bg-[var(--bg-tertiary)] transition-colors"
                        onclick={(e) => { e.stopPropagation(); toggle(contentKey); }}
                      >
                        <span class="shrink-0 w-2 chevron" class:rotate-90={isExpanded(contentKey)}>&#9654;</span>
                        <span>View content</span>
                      </button>
                      {#if isExpanded(contentKey)}
                        <div class="px-3 pb-2" transition:slide={{ duration: 150 }}>
                          <pre class="text-[11px] text-[var(--text-secondary)] whitespace-pre-wrap break-words m-0 font-[var(--font-mono)] max-h-48 overflow-y-auto bg-[var(--bg-primary)] rounded p-2">{out.artifactContent}</pre>
                        </div>
                      {/if}
                    </div>
                  {/if}
                {:else}
                  <div class="px-3 py-2 text-sm text-[var(--text-secondary)]">
                    Output written: {out.filename} ({viewEvent.metadata?.version || '?'})
                  </div>
                {/if}
                {#if out.sourceCode}
                  <div class="border-t border-[var(--border-light)]">
                    <button
                      class="w-full flex items-center gap-2 px-3 py-1.5 text-[10px] text-[var(--text-muted)] hover:bg-[var(--bg-tertiary)] transition-colors"
                      onclick={(e) => { e.stopPropagation(); toggle(sourceKey); }}
                    >
                      <span class="shrink-0 w-2 chevron" class:rotate-90={isExpanded(sourceKey)}>&#9654;</span>
                      <span>📝 {out.sourceFilename || 'source'}</span>
                    </button>
                    {#if isExpanded(sourceKey)}
                      <div class="px-3 pb-2" transition:slide={{ duration: 150 }}>
                        <pre class="text-[11px] text-[var(--text-secondary)] whitespace-pre-wrap break-words m-0 font-[var(--font-mono)] max-h-48 overflow-y-auto bg-[var(--bg-primary)] rounded p-2">{out.sourceCode}</pre>
                      </div>
                    {/if}
                  </div>
                {/if}
                {#if out.validation}
                  <div class="border-t border-[var(--border-light)]">
                    <button
                      class="w-full flex items-center gap-2 px-3 py-1.5 text-[10px] text-[var(--text-muted)] hover:bg-[var(--bg-tertiary)] transition-colors"
                      onclick={(e) => { e.stopPropagation(); toggle(validationKey); }}
                    >
                      <span class="shrink-0 w-2 chevron" class:rotate-90={isExpanded(validationKey)}>&#9654;</span>
                      <span>{out.validation.success ? '✅' : '⚠️'} Validation {out.validation.success ? 'passed' : 'issues'}</span>
                    </button>
                    {#if isExpanded(validationKey)}
                      <div class="px-3 pb-2" transition:slide={{ duration: 150 }}>
                        <pre class="text-[11px] text-[var(--text-secondary)] whitespace-pre-wrap break-words m-0 font-[var(--font-mono)] max-h-36 overflow-y-auto bg-[var(--bg-primary)] rounded p-2">{out.validation.content}</pre>
                      </div>
                    {/if}
                  </div>
                {/if}
                {#if iterEvents.length > 0}
                  <div class="border-t border-[var(--border-light)]">
                    <button
                      class="w-full flex items-center gap-2 px-3 py-1.5 text-[10px] text-[var(--text-muted)] hover:bg-[var(--bg-tertiary)] transition-colors"
                      onclick={(e) => { e.stopPropagation(); toggle(iterLogKey); }}
                    >
                      <span class="shrink-0 w-2 chevron" class:rotate-90={isExpanded(iterLogKey)}>&#9654;</span>
                      <span>{iterEvents.filter(e => e.event_type === 'agent_message').length} iteration logs</span>
                    </button>
                    {#if isExpanded(iterLogKey)}
                      <div class="px-3 pb-2 space-y-0.5" transition:slide={{ duration: 150 }}>
                        {#each iterEvents as ie}
                          {#if ie.event_type === 'agent_message' && ie.content}
                            <div class="flex items-start gap-2 text-[11px]">
                              <AgentBadge agent={ie.agent} small={true} />
                              <span class="text-[var(--text-muted)] font-[var(--font-mono)] break-words">{truncate(ie.content, 120)}</span>
                            </div>
                          {/if}
                        {/each}
                      </div>
                    {/if}
                  </div>
                {/if}
              </div>
            {/if}
          </div>
        {/if}

      {:else if item.type === 'agent_error'}
        <!-- focus_020 inc.3: structured error row with kind chip -->
        {@const kindColor = {
          validation: 'var(--warning, #d29922)',
          llm_timeout: 'var(--warning, #d29922)',
          tool_error: 'var(--accent, #f0883e)',
          permission_denied: 'var(--error, #f85149)',
          resource_exhausted: 'var(--error, #f85149)',
          internal: 'var(--error, #f85149)',
          unknown: 'var(--text-muted, #8b949e)',
        }[item.kind] || 'var(--text-muted, #8b949e)'}
        <div class="agent-error-row flex items-center gap-2 px-2 py-0.5 text-[10px]"
             title={item.event.content || ''}>
          <span class="text-[var(--text-muted)] uppercase tracking-wider">
            agent_err
          </span>
          <span
            class="kind-chip px-1.5 py-[1px] rounded-full border font-mono text-[9px] uppercase tracking-wider"
            style="color: {kindColor}; border-color: {kindColor}80"
          >{item.kind}</span>
          {#if !item.retriable}
            <span class="text-[9px] text-[var(--text-muted)]">· terminal</span>
          {/if}
          <span class="flex-1 truncate text-[var(--text-secondary)]">
            {item.event.content}
          </span>
          <span class="text-[var(--text-muted)] tabular-nums">
            {formatTime(item.event.timestamp)}
          </span>
        </div>

      {:else if item.type === 'streaming_message'}
        <!-- focus_023 inc.2: streamed message bubble, appended live -->
        <div class="streaming-bubble flex items-start gap-2 py-1">
          <AgentBadge agent={item.agent} small={true} />
          <div class="flex-1 text-xs text-[var(--text-primary)] whitespace-pre-wrap break-words">
            {item.buffer}{#if !item.done}<span class="stream-caret">▍</span>{/if}
            {#if item.done && item.error}
              <div class="text-[10px] text-[var(--error,#f85149)] mt-1">
                stream error: {item.error}
              </div>
            {/if}
          </div>
          <span class="text-[9px] text-[var(--text-muted)] tabular-nums shrink-0">
            {formatTime(item.timestamp)}
          </span>
        </div>

      {:else if item.type === 'file_edit'}
        <!-- focus_016 inc.5: surgical file-edit strip -->
        <div class="file-edit-row flex items-center gap-2 px-2 py-0.5 text-[10px]">
          <span class="text-[var(--text-muted)] uppercase tracking-wider">
            edit
          </span>
          <code class="flex-1 truncate font-mono text-[var(--text-secondary)]"
                title={item.path}>{item.path}</code>
          {#if item.idempotent}
            <span class="text-[var(--text-muted)] italic">no-op</span>
          {:else}
            <span class="text-[var(--success, #3fb950)]">
              {item.bytesChanged > 0 ? '+' : ''}{item.bytesChanged} B
            </span>
            {#if item.occurrencesReplaced > 1}
              <span class="text-[var(--text-muted)]">
                ×{item.occurrencesReplaced}
              </span>
            {/if}
          {/if}
          <span class="text-[var(--text-muted)] tabular-nums">
            {formatTime(item.event.timestamp)}
          </span>
        </div>

      {:else if item.event.event_type === 'agent_start'}
        <!-- Agent separator — compact heading -->
        {#if item.event.content}
          <button
            class="w-full text-left flex items-center gap-2 pt-2 pb-0.5 cursor-pointer hover:bg-[var(--bg-tertiary)] rounded transition-colors"
            onclick={() => toggle(item.key)}
          >
            <span class="text-[9px] text-[var(--text-muted)] shrink-0 w-2.5 chevron" class:rotate-90={isExpanded(item.key)}>&#9654;</span>
            <AgentBadge agent={item.event.agent} small={true} />
            <div class="flex-1 h-px bg-[var(--border-light)]"></div>
            <span class="text-[9px] text-[var(--text-muted)] tabular-nums">
              {formatTime(item.event.timestamp)}
            </span>
          </button>
          {#if isExpanded(item.key)}
            <div class="pl-5 text-xs text-[var(--text-secondary)]" transition:slide={{ duration: 150 }}>
              {item.event.content}
            </div>
          {/if}
        {:else}
          <div class="flex items-center gap-2 pt-2 pb-0.5">
            <AgentBadge agent={item.event.agent} small={true} />
            <div class="flex-1 h-px bg-[var(--border-light)]"></div>
            <span class="text-[9px] text-[var(--text-muted)] tabular-nums">
              {formatTime(item.event.timestamp)}
            </span>
          </div>
        {/if}

      {:else if item.event.event_type === 'agent_message'}
        <!-- Agent output — heading toggles, content expands below -->
        <button
          class="w-full text-left pl-1 py-1 flex items-center gap-2 cursor-pointer hover:bg-[var(--bg-tertiary)] rounded transition-colors"
          onclick={() => toggle(item.key)}
        >
          <span class="text-xs text-[var(--text-muted)] shrink-0 w-3 chevron" class:rotate-90={isExpanded(item.key)}>&#9654;</span>
          <span class="text-sm text-[var(--text-secondary)] font-[var(--font-mono)] truncate flex-1">
            {truncate(item.event.content)}
          </span>
        </button>
        {#if isExpanded(item.key)}
          <div class="pl-6 py-1" transition:slide={{ duration: 150 }}>
            <pre class="text-sm text-[var(--text-primary)] whitespace-pre-wrap break-words m-0 font-[var(--font-mono)]">{item.event.content}</pre>
          </div>
        {/if}

      {:else if item.event.event_type === 'task_complete'}
        <!-- Task completion — chevron only if has detail content -->
        {#if item.event.content}
          <button
            class="w-full text-left cursor-pointer hover:bg-[var(--bg-tertiary)] rounded transition-colors"
            onclick={() => toggle(item.key)}
          >
            <div class="flex items-center gap-3 pt-4 pb-2">
              <div class="flex-1 h-px bg-[var(--border)]"></div>
              {#if item.event.metadata?.success}
                <span class="text-xs font-bold text-[var(--success)] uppercase tracking-wider">&#10003; Task Complete</span>
              {:else}
                <span class="text-xs font-bold text-[var(--error)] uppercase tracking-wider">&#10007; Task Failed</span>
              {/if}
              <span class="text-xs text-[var(--text-muted)] chevron" class:rotate-90={isExpanded(item.key)}>&#9654;</span>
              <div class="flex-1 h-px bg-[var(--border)]"></div>
            </div>
          </button>
          {#if isExpanded(item.key)}
            <div class="text-sm text-[var(--text-secondary)] text-center pb-2" transition:slide={{ duration: 150 }}>
              {item.event.content}
            </div>
          {/if}
        {:else}
          <div class="flex items-center gap-3 pt-4 pb-2">
            <div class="flex-1 h-px bg-[var(--border)]"></div>
            {#if item.event.metadata?.success}
              <span class="text-xs font-bold text-[var(--success)] uppercase tracking-wider">&#10003; Task Complete</span>
            {:else}
              <span class="text-xs font-bold text-[var(--error)] uppercase tracking-wider">&#10007; Task Failed</span>
            {/if}
            <div class="flex-1 h-px bg-[var(--border)]"></div>
          </div>
        {/if}

      {:else if item.event.event_type === 'error'}
        <!-- Error — heading toggles, content expands below -->
        <button
          class="w-full text-left pl-1 py-1 flex items-center gap-2 cursor-pointer hover:bg-[var(--bg-tertiary)] rounded transition-colors"
          onclick={() => toggle(item.key)}
        >
          <span class="text-xs text-[var(--text-muted)] shrink-0 w-3 chevron" class:rotate-90={isExpanded(item.key)}>&#9654;</span>
          <span class="text-sm text-[var(--error)] font-[var(--font-mono)] truncate flex-1">
            {truncate(item.event.content)}
          </span>
        </button>
        {#if isExpanded(item.key)}
          <div class="pl-6 py-1" transition:slide={{ duration: 150 }}>
            <pre class="text-sm text-[var(--error)] whitespace-pre-wrap break-words m-0 font-[var(--font-mono)]">{item.event.content}</pre>
          </div>
        {/if}
      {/if}
      </div>
    {/each}
  {/if}
</div>

<style>
  .chevron {
    transition: transform 0.15s ease;
  }
  .rotate-90 {
    transform: rotate(90deg);
  }
  .detail-item {
    transition: opacity 0.15s ease, max-height 0.3s ease 0.15s, margin 0.3s ease 0.15s, padding 0.3s ease 0.15s;
    max-height: 2000px;
    overflow: hidden;
  }
  .loki-thinking {
    animation: loki-fade 3s ease-in-out infinite;
  }
  @keyframes loki-fade {
    0%, 100% { opacity: 0.4; }
    50% { opacity: 1; }
  }
  .detail-hidden {
    opacity: 0;
    max-height: 0;
    margin: 0;
    padding: 0;
    transition: opacity 0.15s ease, max-height 0.3s ease 0.15s, margin 0.3s ease 0.15s, padding 0.3s ease 0.15s;
    pointer-events: none;
  }
  /* focus_023 inc.2 — streamed-message caret */
  .stream-caret {
    display: inline-block;
    margin-left: 1px;
    color: var(--agent-loki, #d29922);
    animation: caret-blink 0.8s steps(2) infinite;
  }
  @keyframes caret-blink {
    0% { opacity: 1; }
    50% { opacity: 0.25; }
    100% { opacity: 1; }
  }
</style>
