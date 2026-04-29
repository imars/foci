<script>
  import { events } from '../lib/stores.js';
  import { detailLevel } from '../lib/stores.js';
  import { getOutputUrl } from '../lib/api.js';
  import AgentBadge from './AgentBadge.svelte';
  import { tick, untrack } from 'svelte';
  import { slide } from 'svelte/transition';
  import {
    reactionsCache,
    fetchReactions,
    pinLike,
    pinDislike,
    clearReaction,
    activeSweeps,
    runSweep,
    promoteSweepVariant,
    dismissSweep,
  } from '../lib/likes.js';

  // Long-press memo state. Keyed by `slug::sub::version::kind` so
  // each button has its own open/close flag. Opening the memo also
  // sets the reaction if it's currently Neutral (§2.0 zero-friction:
  // the long-press is itself the commit gesture).
  let memoOpen = $state({});
  let memoDraft = $state({});

  const LONG_PRESS_MS = 500;

  function _memoKey(slug, sub, version, kind) {
    return `${slug}::${sub || ''}::${version}::${kind}`;
  }

  function currentMemo(meta, kind) {
    if (!meta?.task_slug || !meta?.output_version) return '';
    const payload = $reactionsCache[_rxKey(meta.task_slug, meta.sub_project)];
    const r = payload?.reactions?.[`v${meta.output_version}`];
    if (!r || r.kind !== kind) return '';
    return r.reason || '';
  }

  async function openMemo(meta, kind) {
    if (!meta?.task_slug || !meta?.output_version) return;
    // Ensure the reaction is set to ``kind`` before the memo shows —
    // long-press is both "set this reaction" AND "attach a memo".
    const currentKind = reactionKindFor(meta);
    if (currentKind !== kind) {
      try {
        if (kind === 'like') {
          await pinLike(meta.task_slug, meta.output_version,
                        meta.sub_project);
        } else {
          await pinDislike(meta.task_slug, meta.output_version,
                           meta.sub_project);
        }
      } catch (err) {
        console.warn('[likes] long-press set failed:', err);
        return;
      }
    }
    const key = _memoKey(meta.task_slug, meta.sub_project,
                         meta.output_version, kind);
    memoDraft = { ...memoDraft, [key]: currentMemo(meta, kind) };
    memoOpen = { ...memoOpen, [key]: true };
  }

  function closeMemo(meta, kind) {
    const key = _memoKey(meta.task_slug, meta.sub_project,
                         meta.output_version, kind);
    memoOpen = { ...memoOpen, [key]: false };
  }

  async function saveMemo(meta, kind) {
    const key = _memoKey(meta.task_slug, meta.sub_project,
                         meta.output_version, kind);
    const text = (memoDraft[key] || '').trim();
    try {
      if (kind === 'like') {
        await pinLike(meta.task_slug, meta.output_version,
                      meta.sub_project, text || null);
      } else {
        await pinDislike(meta.task_slug, meta.output_version,
                         meta.sub_project, text || null);
      }
    } catch (err) {
      console.warn('[likes] memo save failed:', err);
    }
    closeMemo(meta, kind);
  }

  // Long-press detection: pointerdown starts a timer; any early
  // pointerup/leave/cancel cancels it. When the timer fires, we open
  // the memo AND flag a short-click suppression so the pointerup
  // that follows doesn't also trigger setReaction() a second time.
  let pressTimer = null;
  let pressSuppressClick = $state({});

  function onPressStart(meta, kind) {
    if (pressTimer) clearTimeout(pressTimer);
    const key = _memoKey(meta.task_slug, meta.sub_project,
                         meta.output_version, kind);
    pressSuppressClick = { ...pressSuppressClick, [key]: false };
    pressTimer = setTimeout(() => {
      pressSuppressClick = { ...pressSuppressClick, [key]: true };
      pressTimer = null;
      openMemo(meta, kind);
    }, LONG_PRESS_MS);
  }

  function onPressEnd() {
    if (pressTimer) {
      clearTimeout(pressTimer);
      pressTimer = null;
    }
  }

  function onClickWithSuppression(meta, kind) {
    const key = _memoKey(meta.task_slug, meta.sub_project,
                         meta.output_version, kind);
    if (pressSuppressClick[key]) {
      pressSuppressClick = { ...pressSuppressClick, [key]: false };
      return;
    }
    setReaction(meta, kind);
  }

  let sweepError = $state({});
  let sweepRunning = $state({});

  function _sweepKey(slug, sub) { return `${slug}::${sub || ''}`; }

  async function triggerSweep(meta) {
    if (!meta?.task_slug) return;
    const k = _sweepKey(meta.task_slug, meta.sub_project);
    sweepRunning = { ...sweepRunning, [k]: true };
    sweepError = { ...sweepError, [k]: null };
    try {
      await runSweep(meta.task_slug, {
        baseVersion: meta.output_version,
        subProject: meta.sub_project,
        count: 12,
      });
    } catch (err) {
      sweepError = { ...sweepError, [k]: String(err.message || err) };
    } finally {
      sweepRunning = { ...sweepRunning, [k]: false };
    }
  }

  async function promote(slug, sub, batchId, variantVersion) {
    try {
      await promoteSweepVariant(slug, batchId, variantVersion, sub);
    } catch (err) {
      console.warn('[sweep] promote failed:', err);
    }
  }

  function sweepForMeta(meta) {
    if (!meta?.task_slug) return null;
    return $activeSweeps[_sweepKey(meta.task_slug, meta.sub_project)] || null;
  }

  // Three-way reaction toggle per design §2.5: Neutral / Like / Dislike.
  // Zero-friction (§2.0): click a kind to set, click the active kind to
  // clear back to Neutral. No dialogs, no confirms.
  function _rxKey(slug, sub) { return `${slug}::${sub || ''}`; }

  function reactionKindFor(meta) {
    if (!meta?.task_slug || !meta?.output_version) return null;
    const payload = $reactionsCache[_rxKey(meta.task_slug, meta.sub_project)];
    return payload?.reactions?.[`v${meta.output_version}`]?.kind || null;
  }

  function projectHasAnyReaction(meta) {
    if (!meta?.task_slug) return false;
    const payload = $reactionsCache[_rxKey(meta.task_slug, meta.sub_project)];
    return payload?.reactions && Object.keys(payload.reactions).length > 0;
  }

  async function setReaction(meta, kind) {
    if (!meta?.task_slug || !meta?.output_version) return;
    const current = reactionKindFor(meta);
    try {
      if (current === kind) {
        await clearReaction(meta.task_slug, meta.output_version, meta.sub_project);
      } else if (kind === 'like') {
        await pinLike(meta.task_slug, meta.output_version, meta.sub_project);
      } else if (kind === 'dislike') {
        await pinDislike(meta.task_slug, meta.output_version, meta.sub_project);
      }
    } catch (err) {
      console.warn('[likes] set reaction failed:', err);
    }
  }

  // On first sighting of a (slug, sub), fetch reactions so the buttons
  // render with the right state. Cached for the rest of the session.
  const _seenProjects = new Set();
  $effect(() => {
    for (const evt of $events) {
      if (evt.event_type !== 'task_complete') continue;
      const m = evt.metadata;
      if (!m?.task_slug) continue;
      const k = _rxKey(m.task_slug, m.sub_project);
      if (_seenProjects.has(k)) continue;
      _seenProjects.add(k);
      fetchReactions(m.task_slug, m.sub_project).catch(() => {});
    }
  });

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
    // Track whether any non-chat agent activity has occurred since the
    // last user message. Used to suppress trailing chat-only
    // task_complete events (defensive — the runtime stopped emitting
    // these as of 2026-04-28, but legacy sessions and any future
    // emit paths fall through this filter).
    let turnHadAgentActivity = false;
    const NONCHAT_AGENTS = new Set(['planner', 'researcher', 'architect',
      'coder', 'tester', 'executor', 'analyst', 'triage', 'writer',
      'emailer', 'learner']);

    for (let i = 0; i < eventList.length; i++) {
      const event = eventList[i];

      // User messages
      if (event.agent === 'user') {
        currentAgentGroup = null;
        turnHadAgentActivity = false;
        items.push({
          type: 'user_turn',
          message: event.content,
          timestamp: event.timestamp,
          key: `user-${i}`,
        });
        continue;
      }
      if (NONCHAT_AGENTS.has(event.agent)) {
        turnHadAgentActivity = true;
      } else if (event.event_type === 'output_written'
                 || event.event_type === 'file_edit') {
        turnHadAgentActivity = true;
      }
      // Suppress task_complete from chat-only turns (no task was
      // attempted — Loki's reply is the whole turn). Pipeline-emitted
      // task_complete carries metadata.task_slug; chat-emitted ones
      // don't, so that's the additional safeguard.
      if (event.event_type === 'task_complete'
          && !turnHadAgentActivity
          && !event.metadata?.task_slug) {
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
        <!-- Task completion — chevron only if has detail content.
             Heart indicator renders only when metadata carries both
             task_slug and output_version (pipeline-emitted builds). -->
        {@const _m = item.event.metadata}
        {@const _canRx = !!(_m?.task_slug && _m?.output_version)}
        {@const _rx = _canRx ? reactionKindFor(_m) : null}
        {@const _anyRx = _canRx && projectHasAnyReaction(_m)}
        {#if item.event.content}
          <div class="flex items-center gap-3 pt-4 pb-2">
            <div class="flex-1 h-px bg-[var(--border)]"></div>
            <button
              class="text-left cursor-pointer hover:bg-[var(--bg-tertiary)] rounded px-2 py-0.5 transition-colors flex items-center gap-2"
              onclick={() => toggle(item.key)}
            >
              {#if _m?.success}
                <span class="text-xs font-bold text-[var(--success)] uppercase tracking-wider">&#10003; Task Complete</span>
              {:else}
                <span class="text-xs font-bold text-[var(--error)] uppercase tracking-wider">&#10007; Task Failed</span>
              {/if}
              {#if _canRx}
                <span class="text-xs text-[var(--text-muted)]">v{_m.output_version}</span>
              {/if}
              <span class="text-xs text-[var(--text-muted)] chevron" class:rotate-90={isExpanded(item.key)}>&#9654;</span>
            </button>
            {#if _canRx}
              <div class="rx-toggle flex items-center gap-0.5" class:dim={!_anyRx}>
                <button
                  class="rx-btn like"
                  class:active={_rx === 'like'}
                  title={(_rx === 'like' ? 'Click to clear like · ' : 'Click to pin as base · ') + 'Long-press for memo'}
                  onpointerdown={() => onPressStart(_m, 'like')}
                  onpointerup={onPressEnd}
                  onpointerleave={onPressEnd}
                  onpointercancel={onPressEnd}
                  oncontextmenu={(e) => { e.preventDefault(); openMemo(_m, 'like'); }}
                  onclick={() => onClickWithSuppression(_m, 'like')}
                >{_rx === 'like' ? '♥' : '♡'}</button>
                <button
                  class="rx-btn dislike"
                  class:active={_rx === 'dislike'}
                  title={(_rx === 'dislike' ? 'Click to clear dislike · ' : 'Click to exclude · ') + 'Long-press for memo'}
                  onpointerdown={() => onPressStart(_m, 'dislike')}
                  onpointerup={onPressEnd}
                  onpointerleave={onPressEnd}
                  onpointercancel={onPressEnd}
                  oncontextmenu={(e) => { e.preventDefault(); openMemo(_m, 'dislike'); }}
                  onclick={() => onClickWithSuppression(_m, 'dislike')}
                >{_rx === 'dislike' ? '⛔' : '⊘'}</button>
                <button
                  class="rx-btn sweep"
                  title="Sweep colour palettes — coder-free"
                  disabled={sweepRunning[_sweepKey(_m.task_slug, _m.sub_project)]}
                  onclick={() => triggerSweep(_m)}
                >✨</button>
              </div>
            {/if}
            <div class="flex-1 h-px bg-[var(--border)]"></div>
          </div>
          {#if isExpanded(item.key)}
            <div class="text-sm text-[var(--text-secondary)] text-center pb-2" transition:slide={{ duration: 150 }}>
              {item.event.content}
            </div>
          {/if}
          {#if _canRx && memoOpen[_memoKey(_m.task_slug, _m.sub_project, _m.output_version, 'like')]}
            <div class="memo-box" transition:slide={{ duration: 150 }}>
              <span class="memo-label">♥ memo for v{_m.output_version}</span>
              <textarea
                class="memo-input"
                placeholder="Why do you like this version? (optional — saves on blur or Enter)"
                bind:value={memoDraft[_memoKey(_m.task_slug, _m.sub_project, _m.output_version, 'like')]}
                onblur={() => saveMemo(_m, 'like')}
                onkeydown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); saveMemo(_m, 'like'); }
                  else if (e.key === 'Escape') { closeMemo(_m, 'like'); }
                }}
                autofocus
                rows="2"
              ></textarea>
            </div>
          {/if}
          {#if _canRx && memoOpen[_memoKey(_m.task_slug, _m.sub_project, _m.output_version, 'dislike')]}
            <div class="memo-box" transition:slide={{ duration: 150 }}>
              <span class="memo-label">⛔ memo for v{_m.output_version}</span>
              <textarea
                class="memo-input"
                placeholder="Why don't you want this version? (optional — saves on blur or Enter)"
                bind:value={memoDraft[_memoKey(_m.task_slug, _m.sub_project, _m.output_version, 'dislike')]}
                onblur={() => saveMemo(_m, 'dislike')}
                onkeydown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); saveMemo(_m, 'dislike'); }
                  else if (e.key === 'Escape') { closeMemo(_m, 'dislike'); }
                }}
                autofocus
                rows="2"
              ></textarea>
            </div>
          {/if}
          {@const _sweep = sweepForMeta(_m)}
          {@const _err = sweepError[_sweepKey(_m.task_slug, _m.sub_project)]}
          {#if _err}
            <div class="sweep-error text-xs text-[var(--error)] px-3 py-1">
              Sweep failed: {_err}
            </div>
          {/if}
          {#if _sweep}
            <div class="sweep-grid px-3 pb-3">
              <div class="sweep-header flex items-center justify-between pb-1">
                <span class="text-xs text-[var(--text-muted)]">
                  sweep: {_sweep.axis} · {_sweep.variants.length} variants
                </span>
                <button
                  class="text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                  onclick={() => dismissSweep(_m.task_slug, _m.sub_project)}
                >× dismiss</button>
              </div>
              <div class="sweep-thumbs">
                {#each _sweep.variants as variant (variant.version)}
                  <button
                    class="sweep-thumb"
                    title="Promote {variant.palette_name} — pin as base"
                    onclick={() => promote(_m.task_slug, _m.sub_project, _sweep.batch_id, variant.version)}
                  >
                    <iframe
                      src={variant.preview_url}
                      title={variant.palette_name}
                      loading="lazy"
                      sandbox=""
                    ></iframe>
                    <span class="thumb-label">{variant.palette_name}</span>
                  </button>
                {/each}
              </div>
            </div>
          {/if}
        {:else}
          <div class="flex items-center gap-3 pt-4 pb-2">
            <div class="flex-1 h-px bg-[var(--border)]"></div>
            {#if _m?.success}
              <span class="text-xs font-bold text-[var(--success)] uppercase tracking-wider">&#10003; Task Complete</span>
            {:else}
              <span class="text-xs font-bold text-[var(--error)] uppercase tracking-wider">&#10007; Task Failed</span>
            {/if}
            {#if _canRx}
              <span class="text-xs text-[var(--text-muted)]">v{_m.output_version}</span>
              <div class="rx-toggle flex items-center gap-0.5" class:dim={!_anyRx}>
                <button
                  class="rx-btn like"
                  class:active={_rx === 'like'}
                  title={_rx === 'like' ? 'Clear like (back to Neutral)' : 'Pin as base for next fix turn'}
                  onclick={() => setReaction(_m, 'like')}
                >{_rx === 'like' ? '♥' : '♡'}</button>
                <button
                  class="rx-btn dislike"
                  class:active={_rx === 'dislike'}
                  title={_rx === 'dislike' ? 'Clear dislike (back to Neutral)' : 'Exclude from next fix turn; add to must-avoid'}
                  onclick={() => setReaction(_m, 'dislike')}
                >{_rx === 'dislike' ? '⛔' : '⊘'}</button>
              </div>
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
  /* Three-way reaction toggle per design §2.5.
     Neutral (hollow icons) in low-contrast when no reaction exists on
     the project; normal muted color once any version has a reaction;
     filled + coloured when THIS version holds the reaction. */
  .rx-toggle { opacity: 0.6; transition: opacity 0.15s ease; }
  .rx-toggle:hover { opacity: 1; }
  .rx-toggle.dim { opacity: 0.35; }
  .rx-toggle.dim:hover { opacity: 0.8; }
  .rx-btn {
    background: transparent;
    border: none;
    cursor: pointer;
    padding: 2px 4px;
    border-radius: 3px;
    font-size: 14px;
    line-height: 1;
    color: var(--text-muted, #8b949e);
    transition: background-color 0.1s ease, color 0.1s ease;
  }
  .rx-btn:hover { background: var(--bg-tertiary); }
  .rx-btn.like.active { color: #e06c75; }
  .rx-btn.dislike.active { color: #e5534b; }
  .rx-btn.sweep { color: var(--text-muted, #8b949e); }
  .rx-btn.sweep:hover { color: #d29922; }
  .rx-btn.sweep:disabled { opacity: 0.4; cursor: wait; }
  .rx-btn { user-select: none; touch-action: manipulation; }

  .memo-box {
    display: flex;
    flex-direction: column;
    gap: 4px;
    margin: 4px 32px 8px 32px;
    padding: 6px 8px;
    background: var(--bg-tertiary, #161b22);
    border: 1px solid var(--border, #30363d);
    border-radius: 4px;
  }
  .memo-label {
    font-size: 10px;
    font-family: var(--font-mono, monospace);
    color: var(--text-muted, #8b949e);
  }
  .memo-input {
    width: 100%;
    background: var(--bg, #0d1117);
    color: var(--text-primary, #c9d1d9);
    border: 1px solid var(--border, #30363d);
    border-radius: 3px;
    padding: 4px 6px;
    font: inherit;
    font-size: 12px;
    resize: vertical;
  }
  .memo-input:focus {
    outline: none;
    border-color: var(--accent, #58a6ff);
  }

  .sweep-grid {
    background: var(--bg-tertiary, #161b22);
    border: 1px solid var(--border, #30363d);
    border-radius: 4px;
    margin: 4px 12px 12px 12px;
  }
  .sweep-thumbs {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
    gap: 8px;
    padding: 8px;
  }
  .sweep-thumb {
    background: transparent;
    border: 1px solid var(--border, #30363d);
    border-radius: 3px;
    cursor: pointer;
    padding: 0;
    display: flex;
    flex-direction: column;
    transition: border-color 0.15s ease, transform 0.15s ease;
  }
  .sweep-thumb:hover {
    border-color: var(--accent, #58a6ff);
    transform: scale(1.02);
  }
  .sweep-thumb iframe {
    width: 100%;
    height: 120px;
    border: 0;
    pointer-events: none;        /* clicks fall through to the button */
    background: #000;
  }
  .thumb-label {
    font-size: 10px;
    text-align: center;
    padding: 4px 0;
    color: var(--text-secondary, #c9d1d9);
    font-family: var(--font-mono, monospace);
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
