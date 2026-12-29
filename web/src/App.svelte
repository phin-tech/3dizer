<script lang="ts">
  import {
    colabControl,
    connectEvents,
    createJob,
    deleteJob,
    exportPixelToGodot,
    exportToGodot,
    getJob,
    getSystem,
    listJobs,
    renderPixelSheet,
    resumeJob,
  } from './lib/api';
  import type {
    JobDetail,
    JobParams,
    JobSummary,
    LandmarksPayload,
    PixelRenderParams,
    SystemInfo,
  } from './lib/types';
  import TopBar from './components/TopBar.svelte';
  import CreatePanel from './components/CreatePanel.svelte';
  import RunList from './components/RunList.svelte';
  import Viewport3D from './components/Viewport3D.svelte';
  import PipelineStrip from './components/PipelineStrip.svelte';
  import InspectorPanel from './components/InspectorPanel.svelte';

  let system = $state<SystemInfo | null>(null);
  let jobs = $state<JobSummary[]>([]);
  let selectedRunId = $state<string | null>(null);
  let selectedDetail = $state<JobDetail | null>(null);
  let logsByRun = $state<Record<string, string[]>>({});
  let connected = $state(false);
  let colabBusy = $state(false);
  let submitting = $state(false);
  let busyAction = $state<string | null>(null);
  let toast = $state<{ text: string; kind: 'ok' | 'err' } | null>(null);
  let toastTimer: number | null = null;
  let pastedFiles = $state<File[]>([]);
  let focusNewSignal = $state(0);

  // Landmark editing state synced between InspectorPanel and Viewport3D
  let editedLandmarks = $state<LandmarksPayload | null>(null);
  let activeLandmarkBone = $state<string | null>(null);
  let showLandmarksInViewport = $state(false);
  let pixelSwitchSignal = $state(0);

  // Elapsed timer for active running job
  let nowTick = $state(Date.now());

  const selectedJob = $derived(
    jobs.find((j) => j.run_id === selectedRunId) || null,
  );
  const selectedLogs = $derived(
    selectedRunId ? logsByRun[selectedRunId] || [] : [],
  );
  const runningJobs = $derived(jobs.filter((j) => j.status === 'running'));
  const queuedCount = $derived(jobs.filter((j) => j.status === 'queued').length);

  const activeElapsedS = $derived.by(() => {
    const active = runningJobs[0];
    if (!active) return null;
    const stageStart =
      active.current_stage ? active.stages?.[active.current_stage]?.started_at : null;
    const baseIso = active.created_at || stageStart || active.updated_at;
    if (!baseIso) return active.duration_s ?? null;
    const startedMs = Date.parse(baseIso);
    if (Number.isNaN(startedMs)) return active.duration_s ?? null;
    return Math.max(0, (nowTick - startedMs) / 1000);
  });

  function showToast(text: string, kind: 'ok' | 'err' = 'ok') {
    toast = { text, kind };
    if (toastTimer !== null) window.clearTimeout(toastTimer);
    toastTimer = window.setTimeout(() => {
      toast = null;
    }, 3200);
  }

  function cloneLandmarks(src: LandmarksPayload): LandmarksPayload {
    const bones: LandmarksPayload['bones'] = {};
    for (const [k, v] of Object.entries(src.bones || {})) {
      bones[k] = {
        head: [v.head[0], v.head[1], v.head[2]],
        tail: [v.tail[0], v.tail[1], v.tail[2]],
      };
    }
    return { meta: src.meta ? { ...src.meta } : {}, bones };
  }

  function upsertJob(next: JobSummary) {
    const idx = jobs.findIndex((j) => j.run_id === next.run_id);
    if (idx === -1) {
      jobs = [next, ...jobs];
    } else {
      const updated = [...jobs];
      updated[idx] = { ...updated[idx], ...next };
      jobs = updated;
    }
    // Keep most recently updated/created running/queued order consistent if needed.
    jobs = [...jobs].sort((a, b) => {
      const ta = Date.parse(b.created_at || b.updated_at || '') || 0;
      const tb = Date.parse(a.created_at || a.updated_at || '') || 0;
      return ta - tb;
    });
  }

  async function loadDetail(runId: string) {
    try {
      const detail = await getJob(runId);
      if (selectedRunId !== runId) return;
      selectedDetail = detail;
      if (detail.logs?.length) {
        logsByRun = {
          ...logsByRun,
          [runId]: detail.logs,
        };
      }
      if (detail.landmarks) {
        editedLandmarks = cloneLandmarks(detail.landmarks);
      } else {
        editedLandmarks = null;
        showLandmarksInViewport = false;
        activeLandmarkBone = null;
      }
      upsertJob(detail);
    } catch {
      // Keep summary view if detail fetch transiently fails.
    }
  }

  function selectRun(runId: string) {
    if (selectedRunId === runId) return;
    selectedRunId = runId;
    selectedDetail = null;
    editedLandmarks = null;
    activeLandmarkBone = null;
    showLandmarksInViewport = false;
    void loadDetail(runId);
  }

  async function handleColabAction(action: 'up' | 'down', gpu?: string) {
    colabBusy = true;
    try {
      const res = await colabControl(action, gpu);
      if (system) {
        system = {
          ...system,
          colab: {
            ...system.colab,
            active: res.active ?? action === 'up',
            gpu: res.gpu || gpu || system.colab.gpu,
            session_name: res.session_name || system.colab.session_name,
          },
        };
      }
      showToast(action === 'up' ? 'Colab warm VM started' : 'Colab warm VM stopped');
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Colab control failed', 'err');
    } finally {
      colabBusy = false;
    }
  }

  async function handleCreateSubmit(
    items: Array<{ file: File; assetName: string }>,
    params: JobParams,
  ): Promise<boolean> {
    submitting = true;
    let firstCreated: string | null = null;
    let failures = 0;
    try {
      for (const item of items) {
        try {
          const created = await createJob(item.file, item.assetName, params);
          upsertJob(created);
          if (!firstCreated) firstCreated = created.run_id;
        } catch (err) {
          failures += 1;
          showToast(err instanceof Error ? err.message : 'Failed to queue asset', 'err');
        }
      }
      if (firstCreated) {
        selectRun(firstCreated);
        const queuedOk = items.length - failures;
        if (queuedOk > 0 && failures === 0) {
          showToast(queuedOk === 1 ? 'Asset queued' : `${queuedOk} assets queued`);
        }
        return failures === 0;
      }
      return false;
    } finally {
      submitting = false;
    }
  }

  async function handleResume(
    fromStage: string,
    params: JobParams,
    landmarks?: LandmarksPayload | null,
  ) {
    if (!selectedRunId) return;
    busyAction = fromStage;
    try {
      const updated = await resumeJob(selectedRunId, fromStage, params, landmarks);
      upsertJob(updated);
      const promoteTarget =
        params.compute === 'modal'
          ? 'Modal'
          : params.compute === 'runpod'
            ? 'RunPod'
            : 'Colab';
      showToast(
        fromStage === 'gen'
          ? `Promoted run to ${promoteTarget} Hero`
          : fromStage === 'retopo'
            ? 'Re-bake queued'
            : 'Re-rig queued',
      );
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Resume request failed', 'err');
    } finally {
      busyAction = null;
    }
  }

  async function handleExportGodot(
    destPath: string,
  ): Promise<{ ok: boolean; bytes?: number; message: string }> {
    if (!selectedRunId) return { ok: false, message: 'No run selected' };
    busyAction = 'export';
    try {
      const res = await exportToGodot(selectedRunId, destPath);
      showToast(`Sent .glb to ${res.dest_path}`);
      return { ok: true, bytes: res.bytes, message: 'Exported' };
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Export failed';
      showToast(message, 'err');
      return { ok: false, message };
    } finally {
      busyAction = null;
    }
  }

  async function handleRenderPixel(params: PixelRenderParams) {
    if (!selectedRunId) return;
    busyAction = 'pixel';
    try {
      const updated = await renderPixelSheet(selectedRunId, params);
      upsertJob(updated);
      if (selectedDetail && selectedDetail.run_id === updated.run_id) {
        selectedDetail = { ...selectedDetail, ...updated };
      }
      if (updated.urls?.pixel_diffuse && updated.pixel) {
        pixelSwitchSignal += 1;
      }
      showToast('Pixel sheet rendered');
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Pixel render failed', 'err');
    } finally {
      busyAction = null;
    }
  }

  async function handleExportPixelGodot(
    destDir: string,
  ): Promise<{ ok: boolean; files?: string[]; message: string }> {
    if (!selectedRunId) return { ok: false, message: 'No run selected' };
    busyAction = 'pixel_export';
    try {
      const res = await exportPixelToGodot(selectedRunId, destDir);
      showToast(`Sent pixel pack to ${res.dest_dir}`);
      return { ok: true, files: res.files, message: 'Exported' };
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Pixel export failed';
      showToast(message, 'err');
      return { ok: false, message };
    } finally {
      busyAction = null;
    }
  }

  async function handleDelete(runId: string) {
    busyAction = 'delete';
    try {
      await deleteJob(runId, true);
      jobs = jobs.filter((j) => j.run_id !== runId);
      const nextLogs = { ...logsByRun };
      delete nextLogs[runId];
      logsByRun = nextLogs;
      if (selectedRunId === runId) {
        selectedRunId = jobs[0]?.run_id || null;
        selectedDetail = null;
        editedLandmarks = null;
        showLandmarksInViewport = false;
        activeLandmarkBone = null;
        if (selectedRunId) void loadDetail(selectedRunId);
      }
      showToast('Run deleted');
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Delete failed', 'err');
    } finally {
      busyAction = null;
    }
  }

  function clearSelectedLogs() {
    if (!selectedRunId) return;
    logsByRun = { ...logsByRun, [selectedRunId]: [] };
  }

  // Initial bootstrap + SSE connection.
  $effect(() => {
    void (async () => {
      try {
        system = await getSystem();
      } catch (err) {
        showToast(err instanceof Error ? err.message : 'Could not load host info', 'err');
      }
      try {
        const res = await listJobs();
        jobs = res.jobs || [];
        if (!selectedRunId && jobs.length > 0) {
          selectRun(jobs[0].run_id);
        }
      } catch (err) {
        showToast(err instanceof Error ? err.message : 'Could not load runs', 'err');
      }
    })();

    const disconnect = connectEvents({
      onConnectionChange: (isUp) => {
        connected = isUp;
      },
      onJobUpdated: (job) => {
        const prev = jobs.find((j) => j.run_id === job.run_id);
        const hadPixel = Boolean(prev?.urls?.pixel_diffuse && prev?.pixel);
        const hasPixelNow = Boolean(job.urls?.pixel_diffuse && job.pixel);
        upsertJob(job);
        if (job.run_id === selectedRunId && !hadPixel && hasPixelNow) {
          pixelSwitchSignal += 1;
        }
        // Refresh full detail (landmarks + report) when the active job finishes or changes stage.
        if (job.run_id === selectedRunId && (job.status === 'completed' || job.status === 'failed')) {
          void loadDetail(job.run_id);
        }
      },
      onJobLog: (entry) => {
        const prev = logsByRun[entry.run_id] || [];
        const line = entry.stage ? `[${entry.stage}] ${entry.line}` : entry.line;
        const next = prev.length >= 600 ? [...prev.slice(-599), line] : [...prev, line];
        logsByRun = {
          ...logsByRun,
          [entry.run_id]: next,
        };
      },
      onJobDeleted: (runId) => {
        jobs = jobs.filter((j) => j.run_id !== runId);
        if (selectedRunId === runId) {
          selectedRunId = jobs[0]?.run_id || null;
          selectedDetail = null;
          editedLandmarks = null;
          if (selectedRunId) void loadDetail(selectedRunId);
        }
      },
      onColabStatus: (status) => {
        if (system) {
          system = {
            ...system,
            colab: {
              ...system.colab,
              active: status.active,
              gpu: status.gpu || system.colab.gpu,
              session_name: status.session_name || system.colab.session_name,
            },
          };
        }
      },
    });

    const tick = window.setInterval(() => {
      if (runningJobs.length > 0) {
        nowTick = Date.now();
      }
    }, 500);

    return () => {
      disconnect();
      window.clearInterval(tick);
      if (toastTimer !== null) window.clearTimeout(toastTimer);
    };
  });

  // Global clipboard paste (`Cmd+V` image anywhere on the page).
  $effect(() => {
    const onPaste = (ev: ClipboardEvent) => {
      const target = ev.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA')) {
        return;
      }
      const items = ev.clipboardData?.items;
      if (!items) return;
      const imageFiles: File[] = [];
      for (const item of Array.from(items)) {
        if (item.kind === 'file' && item.type.startsWith('image/')) {
          const f = item.getAsFile();
          if (f) imageFiles.push(f);
        }
      }
      if (imageFiles.length > 0) {
        ev.preventDefault();
        pastedFiles = imageFiles;
        showToast(
          imageFiles.length === 1
            ? 'Pasted image added to composer'
            : `${imageFiles.length} pasted images added`,
        );
      }
    };

    window.addEventListener('paste', onPaste);
    return () => window.removeEventListener('paste', onPaste);
  });
</script>

<div class="workbench">
  <TopBar
    {system}
    {connected}
    runningCount={runningJobs.length}
    {queuedCount}
    {activeElapsedS}
    {colabBusy}
    onColabAction={handleColabAction}
    onNewAsset={() => (focusNewSignal += 1)}
  />

  <main class="shell">
    <aside class="left-rail" aria-label="New asset composer and runs">
      <CreatePanel
        {system}
        {submitting}
        externalFiles={pastedFiles}
        onClearExternalFiles={() => (pastedFiles = [])}
        onSubmit={handleCreateSubmit}
        focusSignal={focusNewSignal}
      />
      <RunList
        {jobs}
        {selectedRunId}
        onSelect={selectRun}
      />
    </aside>

    <section class="center-stage" aria-label="3D viewport and pipeline">
      <Viewport3D
        job={selectedJob}
        landmarks={editedLandmarks}
        showLandmarks={showLandmarksInViewport}
        {activeLandmarkBone}
        {pixelSwitchSignal}
      />
      <PipelineStrip
        job={selectedJob}
        logs={selectedLogs}
        onClearLogs={clearSelectedLogs}
      />
    </section>

    <InspectorPanel
      {system}
      job={selectedJob}
      detail={selectedDetail}
      {editedLandmarks}
      {activeLandmarkBone}
      {showLandmarksInViewport}
      {busyAction}
      onResume={handleResume}
      onExportGodot={handleExportGodot}
      onRenderPixel={handleRenderPixel}
      onExportPixelGodot={handleExportPixelGodot}
      onDelete={handleDelete}
      onLandmarksChange={(next) => (editedLandmarks = next)}
      onSelectLandmarkBone={(bone) => (activeLandmarkBone = bone)}
      onToggleLandmarksEditor={(open) => (showLandmarksInViewport = open)}
    />
  </main>

  {#if toast}
    <div class="toast" class:is-err={toast.kind === 'err'} role="status" aria-live="polite">
      <span class="status-dot" class:completed={toast.kind === 'ok'} class:failed={toast.kind === 'err'}></span>
      <span>{toast.text}</span>
    </div>
  {/if}
</div>

<style>
  .workbench {
    width: 100vw;
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    background-color: var(--bg-base);
  }

  .shell {
    flex: 1;
    min-height: 0;
    display: flex;
    overflow: hidden;
  }

  .left-rail {
    width: var(--left-w);
    display: flex;
    flex-direction: column;
    background-color: var(--bg-surface);
    border-right: 1px solid var(--border);
    min-height: 0;
    flex-shrink: 0;
  }

  .center-stage {
    flex: 1;
    min-width: 0;
    min-height: 0;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }

  .toast {
    position: fixed;
    bottom: 72px;
    left: 50%;
    transform: translateX(-50%);
    z-index: 40;
    display: inline-flex;
    align-items: center;
    gap: 8px;
    height: 32px;
    padding: 0 12px;
    border-radius: var(--radius-control);
    background-color: var(--bg-raised);
    border: 1px solid var(--border-strong);
    color: var(--text-primary);
    font-size: 12px;
    box-shadow: 0 8px 24px oklch(0 0 0 / 0.4);
    animation: toast-in var(--dur-enter) var(--ease-out);
  }

  .toast.is-err {
    border-color: rgb(201 104 104 / 0.45);
    color: #e49797;
  }

  @keyframes toast-in {
    from {
      opacity: 0;
      transform: translate(-50%, 6px);
    }
    to {
      opacity: 1;
      transform: translate(-50%, 0);
    }
  }

  @media (max-width: 1120px) {
    :root {
      --left-w: 268px;
      --right-w: 280px;
    }
  }

  @media (max-width: 860px) {
    .shell {
      overflow-x: auto;
    }
    .center-stage {
      min-width: 420px;
    }
  }
</style>
