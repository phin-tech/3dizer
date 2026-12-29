<script lang="ts">
  import type { JobDetail, JobParams, JobSummary, LandmarksPayload, SystemInfo } from '../lib/types';
  import { formatBytes, formatMeter, formatNumber, formatPercent } from '../lib/format';
  import Icon from './Icon.svelte';
  import LandmarkEditor from './LandmarkEditor.svelte';

  const GODOT_DIR_STORAGE_KEY = '3dizer_godot_export_dir';

  let {
    system = null,
    job,
    detail,
    editedLandmarks,
    activeLandmarkBone,
    showLandmarksInViewport,
    busyAction,
    onResume,
    onExportGodot,
    onDelete,
    onLandmarksChange,
    onSelectLandmarkBone,
    onToggleLandmarksEditor,
  }: {
    system?: SystemInfo | null;
    job: JobSummary | null;
    detail: JobDetail | null;
    editedLandmarks: LandmarksPayload | null;
    activeLandmarkBone: string | null;
    showLandmarksInViewport: boolean;
    busyAction: string | null;
    onResume: (fromStage: string, params: JobParams, landmarks?: LandmarksPayload | null) => Promise<void>;
    onExportGodot: (destPath: string) => Promise<{ ok: boolean; bytes?: number; message: string }>;
    onDelete: (runId: string) => Promise<void>;
    onLandmarksChange: (next: LandmarksPayload) => void;
    onSelectLandmarkBone: (boneName: string | null) => void;
    onToggleLandmarksEditor: (open: boolean) => void;
  } = $props();

  const PROMOTE_TARGETS: Array<{ id: 'modal' | 'colab' | 'runpod'; label: string }> = [
    { id: 'modal', label: 'Modal' },
    { id: 'colab', label: 'Colab' },
    { id: 'runpod', label: 'RunPod' },
  ];

  // Cloud promotion target
  let promoteCompute = $state<'modal' | 'colab' | 'runpod'>('colab');
  let promoteUserPicked = $state(false);

  $effect(() => {
    if (!promoteUserPicked && system) {
      promoteCompute = system.modal_ok ? 'modal' : 'colab';
    }
  });

  const promoteLabel = $derived(
    promoteCompute === 'modal'
      ? 'Promote to Modal Hero (L40S)'
      : promoteCompute === 'runpod'
        ? 'Promote to RunPod Hero'
        : 'Promote to Colab Hero',
  );

  // Retopo quick controls
  let retopoFaces = $state(5000);
  let retopoTexSize = $state(2048);
  let retopoCollision = $state('none');

  // Re-rig controls
  let rigMode = $state('humanoid');
  let rigTestAnim = $state(true);
  let rigFingers = $state(false);

  // Godot export path
  let exportPath = $state('');
  let exportFeedback = $state<{ ok: boolean; text: string } | null>(null);
  let confirmingDelete = $state(false);
  let lastJobId = $state<string | null>(null);

  $effect(() => {
    if (!job || job.run_id === lastJobId) return;
    lastJobId = job.run_id;
    confirmingDelete = false;
    exportFeedback = null;

    retopoFaces = Number(job.params?.faces || job.report?.target_faces || 5000);
    retopoTexSize = Number(job.params?.tex_size || 2048);
    retopoCollision = String(job.params?.collision || job.report?.collision_mode || 'none');

    const currentRig = String(job.params?.rig || 'humanoid');
    rigMode = currentRig === 'none' ? 'humanoid' : currentRig;
    rigTestAnim = Boolean(job.params?.test_anim ?? true);
    rigFingers = Boolean(job.params?.fingers ?? false);

    let savedDir = '~/src/my-game/res/assets';
    try {
      const stored = window.localStorage.getItem(GODOT_DIR_STORAGE_KEY);
      if (stored) savedDir = stored;
    } catch {
      // Ignore storage failures.
    }
    const cleanDir = savedDir.replace(/\/+$/, '');
    exportPath = `${cleanDir}/${job.asset_name || job.run_id}.glb`;
  });

  const report = $derived(job?.report || null);
  const warnings = $derived(report?.warnings || []);
  const errors = $derived(report?.errors || []);
  const isReady = $derived(Boolean(report && report.godot_ready !== false && errors.length === 0));
  const dims = $derived(report?.dimensions_m);
  const hasHighpoly = $derived(Boolean(job?.urls?.high_glb || job?.stages?.gen?.status === 'completed'));
  const hasLowpoly = $derived(Boolean(job?.urls?.low_glb || job?.stages?.retopo?.status === 'completed'));
  const hasLandmarks = $derived(Boolean(detail?.landmarks?.bones && Object.keys(detail.landmarks.bones).length > 0));
  const isJobRunning = $derived(job?.status === 'running' || job?.status === 'queued');

  const texLabel = $derived.by(() => {
    if (!report) return '—';
    const count = report.embedded_image_count ?? report.gltf_texture_count ?? 0;
    if (report.orm_shared) return `${count} · ORM shared`;
    return String(count);
  });

  const boneLabel = $derived.by(() => {
    if (!report?.bone_count) return '—';
    if (report.godot_humanoid_mapped_bones) {
      return `${report.godot_humanoid_mapped_bones}/${report.bone_count} humanoid`;
    }
    return String(report.bone_count);
  });

  async function handleExport() {
    if (!job || !exportPath.trim()) return;
    exportFeedback = null;
    const trimmed = exportPath.trim();
    const lastSlash = trimmed.lastIndexOf('/');
    if (lastSlash > 0) {
      try {
        window.localStorage.setItem(GODOT_DIR_STORAGE_KEY, trimmed.slice(0, lastSlash));
      } catch {
        // Ignore storage failures.
      }
    }
    const res = await onExportGodot(trimmed);
    exportFeedback = {
      ok: res.ok,
      text: res.ok ? `Exported ${res.bytes ? formatBytes(res.bytes) : '.glb'}` : res.message,
    };
  }

  async function handleDeleteClick() {
    if (!job) return;
    if (!confirmingDelete) {
      confirmingDelete = true;
      return;
    }
    confirmingDelete = false;
    await onDelete(job.run_id);
  }
</script>

<aside class="inspector" aria-label="Godot asset inspector">
  {#if !job}
    <div class="inspector-empty">
      <Icon name="cube" size={20} />
      <p>Select a run to inspect Godot 4 readiness, re-bake topology, tweak landmarks, or export.</p>
    </div>
  {:else}
    <div class="inspector-scroll">
      <!-- Header -->
      <div class="ins-header">
        <div class="ins-title-row">
          <h2 class="ins-title">{job.asset_name || job.run_id}</h2>
          <span class="mono ins-preset">{job.params?.preset || 'indie'}</span>
        </div>
        <span class="mono ins-runid">{job.run_id}</span>
      </div>

      <!-- Godot readiness card -->
      <section class="ins-card">
        <div class="ready-head">
          <span
            class="status-dot"
            class:ready={isReady}
            class:warning={Boolean(report && isReady && warnings.length > 0)}
            class:failed={Boolean(report && !isReady)}
          ></span>
          <span class="ready-title">
            {#if !report}
              {job.status === 'failed' ? 'Run failed' : job.status === 'running' ? 'Building asset' : 'Awaiting package'}
            {:else if !isReady}
              Needs fixes
            {:else if warnings.length > 0}
              Godot 4 ready · {warnings.length} note{warnings.length === 1 ? '' : 's'}
            {:else}
              Godot 4 ready
            {/if}
          </span>
        </div>

        {#if job.error}
          <p class="issue-item is-err">{job.error}</p>
        {/if}

        {#if errors.length > 0}
          <ul class="issue-list">
            {#each errors as err}
              <li class="issue-item is-err">
                <Icon name="alert" size={12} />
                <span>{err}</span>
              </li>
            {/each}
          </ul>
        {/if}

        {#if warnings.length > 0}
          <ul class="issue-list">
            {#each warnings as warn}
              <li class="issue-item is-warn">
                <Icon name="alert" size={12} />
                <span>{warn}</span>
              </li>
            {/each}
          </ul>
        {/if}

        {#if report}
          <dl class="metrics-grid">
            <div class="metric">
              <dt>Triangles</dt>
              <dd class="mono">{formatNumber(report.triangles)}</dd>
            </div>
            <div class="metric">
              <dt>Faces</dt>
              <dd class="mono">{formatNumber(report.faces)}</dd>
            </div>
            <div class="metric">
              <dt>Quad ratio</dt>
              <dd class="mono">{formatPercent(report.quad_ratio)}</dd>
            </div>
            <div class="metric">
              <dt>Materials</dt>
              <dd class="mono">
                {report.material_count ?? report.gltf_material_count ?? '—'}
                {#if (report.material_count ?? 0) === 1}
                  <span class="metric-sub">draw call</span>
                {/if}
              </dd>
            </div>
            <div class="metric metric-wide">
              <dt>Textures</dt>
              <dd class="mono">{texLabel}</dd>
            </div>
            <div class="metric metric-wide">
              <dt>Dimensions</dt>
              <dd class="mono">
                {#if dims}
                  {formatMeter(dims.width_x)} × {formatMeter(dims.height_y)} × {formatMeter(dims.depth_z)} m
                {:else}
                  —
                {/if}
              </dd>
            </div>
            <div class="metric">
              <dt>Floor offset</dt>
              <dd class="mono">
                {report.floor_offset_y !== undefined ? `${report.floor_offset_y.toFixed(4)} m` : '—'}
              </dd>
            </div>
            <div class="metric">
              <dt>Collision</dt>
              <dd class="mono">{report.collision_mode || 'none'}</dd>
            </div>

            {#if report.has_skeleton}
              <div class="metric metric-wide">
                <dt>Bones</dt>
                <dd class="mono">{boneLabel}</dd>
              </div>
              <div class="metric">
                <dt>Max weights</dt>
                <dd class="mono">{report.max_influences_per_vertex ?? '—'}/vert</dd>
              </div>
              <div class="metric">
                <dt>Unweighted</dt>
                <dd class="mono">{report.unweighted_vertices ?? 0}</dd>
              </div>
              {#if report.animations?.length}
                <div class="metric metric-wide">
                  <dt>Animations</dt>
                  <dd class="mono">{report.animations.join(', ')}</dd>
                </div>
              {/if}
            {/if}
          </dl>
        {/if}
      </section>

      <!-- Promote to cloud Hero -->
      <section class="ins-section">
        <div class="ins-section-head">
          <h3 class="ins-section-title">Promote quality</h3>
        </div>
        <div class="segmented" style="grid-template-columns: repeat(3, 1fr);">
          {#each PROMOTE_TARGETS as target}
            <button
              type="button"
              class:is-active={promoteCompute === target.id}
              onclick={() => {
                promoteCompute = target.id;
                promoteUserPicked = true;
              }}
            >
              {target.label}
            </button>
          {/each}
        </div>
        <button
          type="button"
          class="btn-secondary full-btn"
          disabled={isJobRunning || busyAction !== null}
          onclick={() =>
            onResume('gen', {
              compute: promoteCompute,
              preset: 'hero',
              modal_gpu: 'L40S',
              backend: 'hunyuan',
              faces: 15000,
              tex_size: 4096,
            })}
        >
          <Icon name="arrow-up-right" size={14} />
          <span>{busyAction === 'gen' ? 'Queueing…' : promoteLabel}</span>
        </button>
        {#if promoteCompute === 'modal' && system && system.modal_ok === false}
          <p class="setup-hint">Run: <code class="mono">3dize modal deploy</code></p>
        {:else if promoteCompute === 'runpod' && system && system.runpod_ok === false}
          <p class="setup-hint">Set <code class="mono">[runpod] endpoint_id &amp; api_key</code> in config.toml</p>
        {/if}
      </section>

      <!-- Re-bake topology & textures -->
      <section class="ins-section">
        <div class="ins-section-head">
          <h3 class="ins-section-title">Re-bake topology & textures</h3>
        </div>

        <div class="face-chips">
          {#each [1500, 5000, 15000] as presetFaces}
            <button
              type="button"
              class="chip mono"
              class:is-active={retopoFaces === presetFaces}
              onclick={() => (retopoFaces = presetFaces)}
            >
              {presetFaces}
            </button>
          {/each}
        </div>

        <div class="two-col">
          <label class="field-block">
            <span class="field-label">Faces</span>
            <input type="number" class="field-input tabular" min="300" max="50000" step="500" bind:value={retopoFaces} />
          </label>
          <label class="field-block">
            <span class="field-label">Textures</span>
            <select class="field-select tabular" bind:value={retopoTexSize}>
              <option value={1024}>1024</option>
              <option value={2048}>2048</option>
              <option value={4096}>4096</option>
            </select>
          </label>
        </div>

        <label class="field-block">
          <span class="field-label">Collision</span>
          <select class="field-select" bind:value={retopoCollision}>
            <option value="none">None</option>
            <option value="convex">Convex (-convcolonly)</option>
            <option value="trimesh">Trimesh (-colonly)</option>
          </select>
        </label>

        <button
          type="button"
          class="btn-secondary full-btn"
          disabled={!hasHighpoly || isJobRunning || busyAction !== null}
          onclick={() =>
            onResume('retopo', {
              faces: Number(retopoFaces),
              tex_size: Number(retopoTexSize),
              collision: retopoCollision,
            })}
        >
          <Icon name="refresh" size={13} />
          <span>{busyAction === 'retopo' ? 'Queueing…' : 'Re-bake (~15s)'}</span>
        </button>
      </section>

      <!-- Re-rig & Joint Landmarks -->
      <section class="ins-section">
        <div class="ins-section-head">
          <h3 class="ins-section-title">Re-rig & landmarks</h3>
        </div>

        <div class="segmented" style="grid-template-columns: repeat(3, 1fr);">
          {#each ['humanoid', 'quadruped', 'auto'] as mode}
            <button
              type="button"
              class:is-active={rigMode === mode}
              onclick={() => (rigMode = mode)}
            >
              {mode.charAt(0).toUpperCase() + mode.slice(1)}
            </button>
          {/each}
        </div>

        <div class="check-row">
          <label class="check-item">
            <input type="checkbox" bind:checked={rigTestAnim} />
            <span>Test loop anim</span>
          </label>
          {#if rigMode === 'humanoid'}
            <label class="check-item">
              <input type="checkbox" bind:checked={rigFingers} />
              <span>Fingers</span>
            </label>
          {/if}
        </div>

        {#if hasLandmarks && detail?.landmarks && editedLandmarks}
          <button
            type="button"
            class="btn-secondary full-btn"
            class:is-active={showLandmarksInViewport}
            onclick={() => onToggleLandmarksEditor(!showLandmarksInViewport)}
          >
            <Icon name="bone" size={13} />
            <span>{showLandmarksInViewport ? 'Hide joint landmarks' : 'Edit joint landmarks'}</span>
          </button>

          {#if showLandmarksInViewport}
            <LandmarkEditor
              original={detail.landmarks}
              edited={editedLandmarks}
              activeBone={activeLandmarkBone}
              onSelectBone={onSelectLandmarkBone}
              onChange={onLandmarksChange}
            />
          {/if}
        {/if}

        <button
          type="button"
          class="btn-secondary full-btn"
          disabled={!hasLowpoly || isJobRunning || busyAction !== null}
          onclick={() =>
            onResume(
              'rig',
              {
                rig: rigMode,
                test_anim: rigTestAnim,
                fingers: rigMode === 'humanoid' ? rigFingers : false,
              },
              showLandmarksInViewport ? editedLandmarks : null,
            )}
        >
          <Icon name="bone" size={13} />
          <span>{busyAction === 'rig' ? 'Queueing…' : 'Re-rig (~1s)'}</span>
        </button>
      </section>
    </div>

    <!-- Export bar -->
    <div class="export-bar">
      {#if job.urls?.download_glb}
        <a class="btn-primary full-btn" href={job.urls.download_glb} download={`${job.asset_name || job.run_id}.glb`}>
          <Icon name="download" size={14} />
          <span>Download .glb</span>
        </a>
      {/if}

      <div class="godot-export-group">
        <span class="field-label">Send to Godot project</span>
        <div class="export-row">
          <input
            type="text"
            class="field-input mono export-input"
            bind:value={exportPath}
            placeholder="~/src/my-game/res/assets/asset.glb"
            aria-label="Godot destination path"
          />
          <button
            type="button"
            class="btn-secondary"
            disabled={!job.urls?.final_glb || busyAction !== null}
            onclick={handleExport}
          >
            <Icon name="folder-output" size={13} />
            <span>Export</span>
          </button>
        </div>
        {#if exportFeedback}
          <span class="export-feedback" class:is-ok={exportFeedback.ok} class:is-err={!exportFeedback.ok}>
            {exportFeedback.text}
          </span>
        {/if}
      </div>

      <div class="delete-row">
        {#if confirmingDelete}
          <button type="button" class="btn-danger delete-confirm" onclick={handleDeleteClick}>
            <Icon name="trash" size={13} />
            <span>Confirm delete</span>
          </button>
          <button type="button" class="btn-ghost" onclick={() => (confirmingDelete = false)}>
            Cancel
          </button>
        {:else}
          <button
            type="button"
            class="btn-ghost delete-trigger"
            disabled={busyAction !== null}
            onclick={handleDeleteClick}
          >
            <Icon name="trash" size={13} />
            <span>Delete run</span>
          </button>
        {/if}
      </div>
    </div>
  {/if}
</aside>

<style>
  .inspector {
    width: var(--right-w);
    display: flex;
    flex-direction: column;
    background-color: var(--bg-surface);
    border-left: 1px solid var(--border);
    min-height: 0;
    flex-shrink: 0;
  }

  .inspector-empty {
    flex: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 10px;
    padding: 32px 24px;
    text-align: center;
    color: var(--text-muted);
    font-size: 12px;
  }

  .inspector-scroll {
    flex: 1;
    overflow-y: auto;
    padding: 12px 16px;
    display: flex;
    flex-direction: column;
    gap: 14px;
    min-height: 0;
  }

  .ins-header {
    display: flex;
    flex-direction: column;
    gap: 2px;
  }

  .ins-title-row {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 8px;
  }

  .ins-title {
    font-size: 14px;
    font-weight: 500;
    color: var(--text-primary);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  .ins-preset {
    font-size: 11px;
    color: var(--text-secondary);
    flex-shrink: 0;
  }

  .ins-runid {
    font-size: 11px;
    color: var(--text-muted);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  .ins-card {
    display: flex;
    flex-direction: column;
    gap: 10px;
    padding: 12px;
    border-radius: var(--radius-panel);
    background-color: var(--bg-base);
    border: 1px solid var(--border);
  }

  .ready-head {
    display: flex;
    align-items: center;
    gap: 7px;
  }

  .ready-title {
    font-size: 12px;
    font-weight: 500;
    color: var(--text-primary);
  }

  .issue-list {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }

  .issue-item {
    display: flex;
    align-items: flex-start;
    gap: 6px;
    font-size: 11px;
    line-height: 1.35;
    padding: 5px 7px;
    border-radius: var(--radius-sm);
  }

  .issue-item.is-err {
    background-color: var(--err-soft);
    color: #e49797;
  }

  .issue-item.is-warn {
    background-color: var(--warn-soft);
    color: #dfbf83;
  }

  .metrics-grid {
    margin: 0;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px 10px;
  }

  .metric {
    display: flex;
    flex-direction: column;
    gap: 1px;
    min-width: 0;
  }

  .metric-wide {
    grid-column: span 2;
  }

  .metric dt {
    font-size: 11px;
    color: var(--text-muted);
  }

  .metric dd {
    margin: 0;
    font-size: 12px;
    color: var(--text-primary);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  .metric-sub {
    font-family: var(--font-sans);
    font-size: 11px;
    color: var(--text-muted);
    margin-left: 3px;
  }

  .ins-section {
    display: flex;
    flex-direction: column;
    gap: 8px;
    padding-top: 12px;
    border-top: 1px solid var(--border);
  }

  .ins-section-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
  }

  .ins-section-title {
    font-size: 12px;
    font-weight: 500;
    color: var(--text-secondary);
  }

  .face-chips {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 4px;
  }

  .chip {
    height: 26px;
    border-radius: var(--radius-sm);
    background-color: var(--bg-base);
    border: 1px solid var(--border);
    color: var(--text-secondary);
    font-size: 11px;
    transition: background-color var(--dur-fast) var(--ease-out), border-color var(--dur-fast) var(--ease-out), color var(--dur-fast) var(--ease-out), transform var(--dur-press) var(--ease-out);
  }

  .chip:hover {
    color: var(--text-primary);
    border-color: var(--border-strong);
  }

  .chip.is-active {
    background-color: var(--bg-hover);
    border-color: var(--border-selected);
    color: var(--text-primary);
  }

  .chip:active {
    transform: scale(0.96);
  }

  .two-col {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }

  .field-block {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }

  .field-label {
    font-size: 11px;
    color: var(--text-muted);
  }

  .setup-hint {
    font-size: 11px;
    line-height: 1.35;
    color: var(--text-muted);
  }

  .setup-hint code {
    color: var(--text-secondary);
  }

  .check-row {
    display: flex;
    align-items: center;
    gap: 12px;
  }

  .check-item {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    color: var(--text-secondary);
    cursor: pointer;
    user-select: none;
  }

  .check-item input {
    accent-color: var(--accent);
    margin: 0;
  }

  .full-btn {
    width: 100%;
  }

  .export-bar {
    display: flex;
    flex-direction: column;
    gap: 10px;
    padding: 12px 16px;
    border-top: 1px solid var(--border);
    background-color: var(--bg-surface);
    flex-shrink: 0;
  }

  .godot-export-group {
    display: flex;
    flex-direction: column;
    gap: 5px;
  }

  .export-row {
    display: flex;
    align-items: center;
    gap: 6px;
  }

  .export-input {
    font-size: 11px;
    height: 32px;
  }

  .export-feedback {
    font-size: 11px;
  }

  .export-feedback.is-ok {
    color: var(--ok);
  }

  .export-feedback.is-err {
    color: #e49797;
  }

  .delete-row {
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 6px;
  }

  .delete-confirm {
    flex: 1;
  }

  .delete-trigger {
    color: var(--text-muted);
  }

  .delete-trigger:hover:not(:disabled) {
    color: #e49797;
  }
</style>
