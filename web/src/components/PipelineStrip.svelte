<script lang="ts">
  import type { JobSummary, PipelineStageKey } from '../lib/types';
  import { formatDuration, PIPELINE_ORDER, STAGE_LABELS, stageStatusLabel } from '../lib/format';
  import Icon from './Icon.svelte';

  let {
    job,
    logs,
    onClearLogs,
  }: {
    job: JobSummary | null;
    logs: string[];
    onClearLogs: () => void;
  } = $props();

  let drawerOpen = $state(false);
  let autoScroll = $state(true);
  let logEl: HTMLDivElement | undefined = $state();
  let copied = $state(false);

  $effect(() => {
    // Track log length so new SSE lines scroll when autoScroll is enabled.
    const _len = logs.length;
    if (drawerOpen && autoScroll && logEl) {
      queueMicrotask(() => {
        if (logEl) logEl.scrollTop = logEl.scrollHeight;
      });
    }
  });

  function stageInfo(stage: PipelineStageKey) {
    return job?.stages?.[stage] ?? { status: 'pending' as const };
  }

  function computeBadge(stage: PipelineStageKey): string {
    const entry = stageInfo(stage);
    const val = entry.compute || job?.compute?.[stage];
    if (!val) {
      if (stage === 'prep' || stage === 'retopo' || stage === 'pack') return 'mac';
      return job?.params?.compute || 'mac';
    }
    return String(val);
  }

  function computeBadgeLabel(val: string): string {
    if (val === 'colab-drive') return 'drive';
    return val;
  }

  function isCloudCompute(val: string): boolean {
    return val === 'modal' || val === 'runpod' || val === 'colab' || val === 'colab-drive';
  }

  async function copyLogs() {
    try {
      await navigator.clipboard.writeText(logs.join('\n'));
      copied = true;
      window.setTimeout(() => {
        copied = false;
      }, 1400);
    } catch {
      // Ignore clipboard failures on non-secure LAN origins.
    }
  }
</script>

<section class="pipeline-bar" aria-label="Pipeline stages">
  <div class="stages-row">
    <div class="stages-track">
      {#each PIPELINE_ORDER as stage, idx}
        {@const entry = stageInfo(stage)}
        {@const isActive = entry.status === 'running'}
        {@const isFailed = entry.status === 'failed'}
        {@const isDone = entry.status === 'completed'}
        {@const isSkipped = entry.status === 'skipped'}
        {@const computeTarget = computeBadge(stage)}
        <div
          class="stage-card"
          class:is-running={isActive}
          class:is-failed={isFailed}
          class:is-done={isDone}
          class:is-skipped={isSkipped}
          title={entry.error || `${STAGE_LABELS[stage]} — ${stageStatusLabel(entry.status)}`}
        >
          <div class="stage-head">
            <span
              class="status-dot"
              class:running={isActive}
              class:completed={isDone}
              class:failed={isFailed}
            ></span>
            <span class="stage-name">{STAGE_LABELS[stage]}</span>
            <span
              class="mono stage-compute"
              class:is-cloud={isCloudCompute(computeTarget)}
              title={`Compute: ${computeTarget}`}
            >
              {computeBadgeLabel(computeTarget)}
            </span>
          </div>
          <div class="stage-foot">
            <span class="stage-state">{stageStatusLabel(entry.status)}</span>
            <span class="mono stage-dur">
              {entry.duration_s !== null && entry.duration_s !== undefined
                ? formatDuration(entry.duration_s)
                : '—'}
            </span>
          </div>
        </div>
        {#if idx < PIPELINE_ORDER.length - 1}
          <span class="stage-arrow" aria-hidden="true">
            <Icon name="chevron-right" size={12} />
          </span>
        {/if}
      {/each}
    </div>

    <button
      type="button"
      class="btn-secondary log-toggle"
      class:is-active={drawerOpen}
      onclick={() => (drawerOpen = !drawerOpen)}
      aria-expanded={drawerOpen}
    >
      <Icon name="terminal" size={14} />
      <span>Logs</span>
      <span class="mono log-count">{logs.length}</span>
      <Icon name={drawerOpen ? 'chevron-down' : 'chevron-up'} size={13} />
    </button>
  </div>

  {#if drawerOpen}
    <div class="log-drawer">
      <div class="log-toolbar">
        <span class="log-title">
          {job ? `Live output — ${job.asset_name || job.run_id}` : 'No run selected'}
        </span>
        <div class="log-actions">
          <label class="autoscroll-check">
            <input type="checkbox" bind:checked={autoScroll} />
            <span>Auto-scroll</span>
          </label>
          <button type="button" class="btn-ghost" disabled={logs.length === 0} onclick={copyLogs}>
            <Icon name={copied ? 'check' : 'copy'} size={13} />
            <span>{copied ? 'Copied' : 'Copy'}</span>
          </button>
          <button type="button" class="btn-ghost" disabled={logs.length === 0} onclick={onClearLogs}>
            <span>Clear</span>
          </button>
        </div>
      </div>

      <div class="log-body mono" bind:this={logEl} role="log" aria-live="polite">
        {#if logs.length === 0}
          <div class="log-empty">No log lines recorded yet for this run.</div>
        {:else}
          {#each logs as line, i (i)}
            <div class="log-line" class:is-err={line.toLowerCase().includes('error:') || line.toLowerCase().includes('traceback')}>
              {line}
            </div>
          {/each}
        {/if}
      </div>
    </div>
  {/if}
</section>

<style>
  .pipeline-bar {
    display: flex;
    flex-direction: column;
    background-color: var(--bg-surface);
    border-top: 1px solid var(--border);
    flex-shrink: 0;
  }

  .stages-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 8px 12px;
    min-height: 60px;
  }

  .stages-track {
    display: flex;
    align-items: center;
    gap: 4px;
    min-width: 0;
    flex: 1;
    overflow-x: auto;
  }

  .stage-card {
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: 3px;
    min-width: 104px;
    flex: 1;
    padding: 6px 10px;
    border-radius: var(--radius-control);
    background-color: var(--bg-base);
    border: 1px solid var(--border);
    transition: border-color var(--dur-fast) var(--ease-out), background-color var(--dur-fast) var(--ease-out);
  }

  .stage-card.is-running {
    border-color: var(--accent-border);
    background-color: var(--accent-soft);
  }

  .stage-card.is-failed {
    border-color: rgb(201 104 104 / 0.45);
    background-color: var(--err-soft);
  }

  .stage-card.is-skipped {
    opacity: 0.55;
  }

  .stage-head,
  .stage-foot {
    display: flex;
    align-items: center;
    gap: 6px;
    min-width: 0;
  }

  .stage-foot {
    justify-content: space-between;
  }

  .stage-name {
    font-size: 12px;
    font-weight: 500;
    color: var(--text-primary);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .stage-compute {
    margin-left: auto;
    font-size: 10px;
    color: var(--text-muted);
    background-color: var(--bg-raised);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 1px 4px;
    flex-shrink: 0;
  }

  .stage-compute.is-cloud {
    color: var(--text-secondary);
    border-color: var(--accent-border);
    background-color: var(--accent-soft);
  }

  .stage-state {
    font-size: 11px;
    color: var(--text-secondary);
  }

  .stage-dur {
    font-size: 11px;
    color: var(--text-muted);
  }

  .stage-arrow {
    color: var(--text-muted);
    display: inline-flex;
    align-items: center;
    flex-shrink: 0;
    opacity: 0.6;
  }

  .log-toggle {
    flex-shrink: 0;
    height: 36px;
    padding: 0 10px;
  }

  .log-count {
    font-size: 11px;
    color: var(--text-muted);
  }

  .log-drawer {
    border-top: 1px solid var(--border);
    background-color: var(--bg-base);
    display: flex;
    flex-direction: column;
    height: 176px;
  }

  .log-toolbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 4px 12px;
    background-color: var(--bg-surface);
    border-bottom: 1px solid var(--border);
    flex-shrink: 0;
  }

  .log-title {
    font-size: 11px;
    color: var(--text-secondary);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .log-actions {
    display: flex;
    align-items: center;
    gap: 8px;
  }

  .autoscroll-check {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 11px;
    color: var(--text-secondary);
    cursor: pointer;
    user-select: none;
  }

  .autoscroll-check input {
    accent-color: var(--accent);
    margin: 0;
  }

  .log-body {
    flex: 1;
    overflow-y: auto;
    padding: 8px 12px;
    font-size: 11px;
    line-height: 1.5;
    color: var(--text-secondary);
  }

  .log-line {
    white-space: pre-wrap;
    word-break: break-word;
  }

  .log-line.is-err {
    color: #e49797;
  }

  .log-empty {
    color: var(--text-muted);
    padding: 8px 0;
  }
</style>
