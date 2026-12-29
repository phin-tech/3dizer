<script lang="ts">
  import type { JobSummary } from '../lib/types';
  import { formatCompactCount, formatDuration, relativeTime } from '../lib/format';
  import Icon from './Icon.svelte';

  let {
    jobs,
    selectedRunId,
    onSelect,
  }: {
    jobs: JobSummary[];
    selectedRunId: string | null;
    onSelect: (runId: string) => void;
  } = $props();

  function statusText(job: JobSummary): string {
    if (job.status === 'running') {
      return job.current_stage ? `Running · ${job.current_stage}` : 'Running';
    }
    if (job.status === 'queued') {
      return job.queue_position ? `Queued #${job.queue_position}` : 'Queued';
    }
    if (job.status === 'failed') return 'Failed';
    if (job.status === 'cancelled') return 'Cancelled';
    return job.report?.godot_ready === false ? 'Needs check' : 'Ready';
  }

  function rigBadge(job: JobSummary): string {
    const rig = job.params?.rig;
    if (!rig || rig === 'none') return 'static';
    return String(rig);
  }
</script>

<section class="run-list-section" aria-label="Recent runs">
  <div class="section-header">
    <h2 class="section-title">Recent runs</h2>
    <span class="mono count">{jobs.length}</span>
  </div>

  {#if jobs.length === 0}
    <div class="empty-runs">
      <Icon name="cube" size={18} />
      <p>No runs yet. Drop a concept image above to queue your first asset.</p>
    </div>
  {:else}
    <div class="run-list" role="listbox" aria-label="Asset generation runs">
      {#each jobs as job (job.run_id)}
        {@const thumbUrl = job.urls?.rgba || job.urls?.input || job.urls?.preview || null}
        {@const isSelected = job.run_id === selectedRunId}
        {@const tris = job.report?.triangles}
        <button
          type="button"
          role="option"
          aria-selected={isSelected}
          class="run-row"
          class:is-selected={isSelected}
          onclick={() => onSelect(job.run_id)}
        >
          <div class="thumb thumb-outline">
            {#if thumbUrl}
              <img src={thumbUrl} alt="" loading="lazy" />
            {:else}
              <Icon name="image" size={14} />
            {/if}
          </div>

          <div class="run-meta">
            <div class="run-top">
              <span class="run-name">{job.asset_name || job.run_id}</span>
              <span class="mono run-age">{relativeTime(job.updated_at || job.created_at)}</span>
            </div>

            <div class="run-mid">
              <span class="run-tags">
                {job.params?.preset || 'indie'} · {rigBadge(job)}
              </span>
            </div>

            <div class="run-bottom">
              <span class="run-status">
                <span
                  class="status-dot"
                  class:running={job.status === 'running'}
                  class:completed={job.status === 'completed' && job.report?.godot_ready !== false}
                  class:warning={job.status === 'completed' && job.report?.godot_ready === false}
                  class:queued={job.status === 'queued'}
                  class:failed={job.status === 'failed' || job.status === 'cancelled'}
                ></span>
                <span>{statusText(job)}</span>
              </span>
              <span class="mono run-metric">
                {#if tris}
                  {formatCompactCount(tris)} tris
                {:else if job.duration_s}
                  {formatDuration(job.duration_s)}
                {:else}
                  —
                {/if}
              </span>
            </div>
          </div>
        </button>
      {/each}
    </div>
  {/if}
</section>

<style>
  .run-list-section {
    display: flex;
    flex-direction: column;
    min-height: 0;
    flex: 1;
    border-top: 1px solid var(--border);
  }

  .section-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 12px 16px 8px;
    flex-shrink: 0;
  }

  .section-title {
    font-size: 12px;
    font-weight: 500;
    color: var(--text-secondary);
  }

  .count {
    font-size: 11px;
    color: var(--text-muted);
  }

  .empty-runs {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 8px;
    padding: 28px 20px;
    text-align: center;
    color: var(--text-muted);
    font-size: 12px;
  }

  .empty-runs p {
    max-width: 210px;
  }

  .run-list {
    display: flex;
    flex-direction: column;
    gap: 2px;
    padding: 0 8px 12px;
    overflow-y: auto;
    min-height: 0;
    flex: 1;
  }

  .run-row {
    display: flex;
    align-items: center;
    gap: 10px;
    width: 100%;
    padding: 8px;
    border-radius: var(--radius-control);
    border: 1px solid transparent;
    text-align: left;
    transition: background-color var(--dur-fast) var(--ease-out), border-color var(--dur-fast) var(--ease-out), transform var(--dur-press) var(--ease-out);
  }

  .run-row:hover {
    background-color: var(--bg-raised);
  }

  .run-row:active {
    transform: scale(0.98);
  }

  .run-row.is-selected {
    background-color: var(--bg-hover);
    border-color: var(--border-selected);
  }

  .thumb {
    width: 40px;
    height: 40px;
    border-radius: var(--radius-sm);
    background-color: var(--bg-base);
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--text-muted);
    overflow: hidden;
    flex-shrink: 0;
  }

  .thumb img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
  }

  .run-meta {
    display: flex;
    flex-direction: column;
    gap: 2px;
    min-width: 0;
    flex: 1;
  }

  .run-top,
  .run-bottom {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }

  .run-name {
    font-size: 12px;
    font-weight: 500;
    color: var(--text-primary);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .run-age {
    font-size: 11px;
    color: var(--text-muted);
    flex-shrink: 0;
  }

  .run-mid {
    font-size: 11px;
    color: var(--text-secondary);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .run-status {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 11px;
    color: var(--text-secondary);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .run-metric {
    font-size: 11px;
    color: var(--text-muted);
    flex-shrink: 0;
  }
</style>
