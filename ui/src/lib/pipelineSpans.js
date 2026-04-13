/**
 * Pipeline span builder — transforms raw SSE events into agent execution spans.
 * Pure functions, no stores. Consumed by DashPanel via $derived.
 */

/** Pipeline agent order for Gantt layout */
export const PIPELINE_AGENTS = ['planner', 'researcher', 'architect', 'coder', 'tester', 'executor', 'learner'];

/** Agents to exclude from span building (not pipeline agents) */
const EXCLUDED_AGENTS = new Set(['user', 'system']);

/**
 * Build execution spans from a flat array of SSE events.
 *
 * @param {Array<{event_type: string, agent: string, content: string, timestamp: number, metadata: object}>} events
 * @returns {Array<{agent: string, startTime: number, endTime: number|null, status: string, content: string, metadata: object, stepIndex: number|null, stepTotal: number|null}>}
 */
export function buildSpans(events) {
  if (!events || events.length === 0) return [];

  const spans = [];
  let openSpan = null;

  for (const evt of events) {
    if (EXCLUDED_AGENTS.has(evt.agent)) continue;

    switch (evt.event_type) {
      case 'agent_start': {
        // Close any previous open span
        if (openSpan) {
          openSpan.endTime = evt.timestamp;
          if (openSpan.status === 'running') openSpan.status = 'complete';
          spans.push(openSpan);
        }
        // Open new span
        openSpan = {
          agent: evt.agent,
          startTime: evt.timestamp,
          endTime: null,
          status: 'running',
          content: evt.content || '',
          metadata: { ...(evt.metadata || {}) },
          stepIndex: evt.metadata?.step_index ?? null,
          stepTotal: evt.metadata?.step_total ?? null,
        };
        break;
      }

      case 'agent_message': {
        if (openSpan && openSpan.agent === evt.agent) {
          openSpan.content = evt.content || openSpan.content;
          openSpan.metadata = { ...openSpan.metadata, ...(evt.metadata || {}) };
          // Check for explicit failure
          if (evt.metadata?.success === false) {
            openSpan.status = 'error';
          }
        }
        break;
      }

      case 'output_written': {
        // Attach output metadata to current span if same agent
        if (openSpan && openSpan.agent === evt.agent) {
          openSpan.metadata = { ...openSpan.metadata, ...(evt.metadata || {}) };
        }
        break;
      }

      case 'error': {
        if (openSpan) {
          openSpan.endTime = evt.timestamp;
          openSpan.status = 'error';
          openSpan.content = evt.content || openSpan.content;
          spans.push(openSpan);
          openSpan = null;
        }
        break;
      }

      case 'task_complete': {
        if (openSpan) {
          openSpan.endTime = evt.timestamp;
          if (openSpan.status === 'running') openSpan.status = 'complete';
          spans.push(openSpan);
          openSpan = null;
        }
        break;
      }
    }
  }

  // If there's still an open span, include it (still running)
  if (openSpan) {
    spans.push(openSpan);
  }

  return spans;
}

/**
 * Compute estimated time remaining for the pipeline.
 *
 * @param {Array} spans - from buildSpans()
 * @param {Object} agentDetailMap - { [agentKey]: { avg_duration_s } }
 * @returns {{ etaSeconds: number, confidence: 'high'|'low' }|null}
 */
export function computeEta(spans, agentDetailMap) {
  if (!spans || spans.length === 0 || !agentDetailMap) return null;

  const activeSpan = spans.find(s => s.endTime === null);
  if (!activeSpan) return null;

  const now = Date.now() / 1000;
  const elapsed = now - activeSpan.startTime;
  let hasData = false;
  let remaining = 0;

  // Estimate remaining time for the active agent
  const activeDetail = agentDetailMap[activeSpan.agent];
  if (activeDetail?.avg_duration_s > 0) {
    hasData = true;
    const agentRemaining = Math.max(0, activeDetail.avg_duration_s - elapsed);

    // For coder with step info, scale by remaining steps
    if (activeSpan.agent === 'coder' && activeSpan.stepIndex !== null && activeSpan.stepTotal !== null) {
      const stepsRemaining = Math.max(0, activeSpan.stepTotal - activeSpan.stepIndex - 1);
      remaining += agentRemaining + (stepsRemaining * activeDetail.avg_duration_s);
    } else {
      remaining += agentRemaining;
    }
  }

  // Add time for subsequent agents in pipeline order
  const activeIdx = PIPELINE_AGENTS.indexOf(activeSpan.agent);
  if (activeIdx >= 0) {
    for (let i = activeIdx + 1; i < PIPELINE_AGENTS.length; i++) {
      const agentKey = PIPELINE_AGENTS[i];
      const detail = agentDetailMap[agentKey];
      if (detail?.avg_duration_s > 0) {
        hasData = true;
        remaining += detail.avg_duration_s;
      }
    }
  }

  if (!hasData) return { etaSeconds: 0, confidence: 'low' };

  return {
    etaSeconds: Math.round(remaining),
    confidence: hasData ? 'high' : 'low',
  };
}

/**
 * Get the currently active agent's state.
 *
 * @param {Array} spans
 * @returns {{ agent: string, status: string, content: string, elapsed: number }|null}
 */
export function currentAgentState(spans) {
  if (!spans || spans.length === 0) return null;

  const activeSpan = spans.find(s => s.endTime === null);
  if (!activeSpan) return null;

  return {
    agent: activeSpan.agent,
    status: activeSpan.status,
    content: activeSpan.content,
    elapsed: (Date.now() / 1000) - activeSpan.startTime,
  };
}

/**
 * Format seconds into a human-readable duration string.
 * @param {number} seconds
 * @returns {string}
 */
export function formatDuration(seconds) {
  if (seconds < 0) return '0s';
  if (seconds < 60) return `${Math.round(seconds)}s`;
  const m = Math.floor(seconds / 60);
  const s = Math.round(seconds % 60);
  return s > 0 ? `${m}m ${s}s` : `${m}m`;
}
