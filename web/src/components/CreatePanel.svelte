<script lang="ts">
  import type { ComposerFile, JobParams, PresetInfo, SystemInfo } from '../lib/types';
  import { slugFromFilename } from '../lib/format';
  import Icon from './Icon.svelte';

  const FALLBACK_PRESETS: PresetInfo[] = [
    { name: 'draft', backend: 'triposg', faces: 2000, tex_size: 1024, topology: 'auto' },
    { name: 'mobile', backend: 'hunyuan', faces: 1500, tex_size: 1024, topology: 'auto' },
    { name: 'indie', backend: 'hunyuan', faces: 5000, tex_size: 2048, topology: 'auto' },
    { name: 'hero', backend: 'hunyuan', faces: 15000, tex_size: 4096, topology: 'auto' },
  ];

  const BACKEND_LABELS: Record<string, string> = {
    hunyuan: 'Hunyuan3D-2.1',
    trellis: 'TRELLIS',
    triposg: 'TripoSG',
    mock: 'Mock (offline test)',
  };

  const COMPUTE_LABELS: Record<string, string> = {
    mac: 'Mac mini local',
    modal: 'Modal serverless',
    runpod: 'RunPod serverless',
    colab: 'Colab CLI',
    'colab-drive': 'Colab Drive queue',
    cuda: 'RTX 4070 CUDA',
  };

  const MODAL_GPU_LABELS: Record<string, string> = {
    L4: 'L4 · 24 GB',
    L40S: 'L40S · 48 GB',
    A100: 'A100 · 80 GB',
    H100: 'H100 · 80 GB',
  };

  const RIG_LABELS: Record<string, string> = {
    none: 'None (static prop)',
    humanoid: 'Humanoid (Godot)',
    quadruped: 'Quadruped',
    auto: 'Auto (UniRig)',
  };

  const COLLISION_LABELS: Record<string, string> = {
    none: 'None',
    convex: 'Convex (-convcolonly)',
    trimesh: 'Trimesh (-colonly)',
  };

  let {
    system,
    submitting,
    externalFiles,
    onClearExternalFiles,
    onSubmit,
    focusSignal = 0,
  }: {
    system: SystemInfo | null;
    submitting: boolean;
    externalFiles: File[];
    onClearExternalFiles: () => void;
    onSubmit: (items: Array<{ file: File; assetName: string }>, params: JobParams) => Promise<boolean>;
    focusSignal?: number;
  } = $props();

  let files = $state<ComposerFile[]>([]);
  let isDragging = $state(false);
  let showAdvanced = $state(false);
  let dropError = $state<string | null>(null);
  let fileInputEl: HTMLInputElement | undefined = $state();
  let dropzoneEl: HTMLDivElement | undefined = $state();

  // Form params
  let preset = $state('indie');
  let backend = $state('hunyuan');
  let compute = $state('mac');
  let colabGpu = $state('L4');
  let modalGpu = $state('L40S');
  let rig = $state('none');
  let testAnim = $state(true);
  let fingers = $state(false);
  let height = $state(1.0);
  let collision = $state('convex');
  let faces = $state(5000);
  let texSize = $state(2048);

  const presets = $derived(system?.presets?.length ? system.presets : FALLBACK_PRESETS);
  const backendOptions = $derived(
    system?.options?.backends?.length
      ? system.options.backends
      : ['hunyuan', 'trellis', 'triposg', 'mock'],
  );
  const computeOptions = $derived(
    system?.options?.computes?.length
      ? system.options.computes
      : ['mac', 'modal', 'colab', 'colab-drive', 'runpod', 'cuda'],
  );
  const colabGpuOptions = $derived(
    system?.options?.colab_gpus?.length ? system.options.colab_gpus : ['L4', 'A100', 'H100'],
  );
  const modalGpuOptions = $derived(
    system?.options?.modal_gpus?.length ? system.options.modal_gpus : ['L4', 'L40S', 'A100', 'H100'],
  );
  const rigOptions = $derived(
    system?.options?.rigs?.length ? system.options.rigs : ['none', 'humanoid', 'quadruped', 'auto'],
  );
  const collisionOptions = $derived(
    system?.options?.collisions?.length ? system.options.collisions : ['none', 'convex', 'trimesh'],
  );

  // Sync pasted image files from App-level clipboard handler.
  $effect(() => {
    if (externalFiles.length > 0) {
      addFiles(externalFiles);
      onClearExternalFiles();
    }
  });

  // Focus dropzone when TopBar "New asset" is clicked.
  $effect(() => {
    if (focusSignal > 0 && dropzoneEl) {
      dropzoneEl.focus();
      dropzoneEl.scrollIntoView({ block: 'nearest' });
    }
  });

  // Cleanup blob URLs on unmount.
  $effect(() => {
    return () => {
      for (const item of files) {
        URL.revokeObjectURL(item.previewUrl);
      }
    };
  });

  function applyPreset(name: string) {
    preset = name;
    const match = presets.find((p) => p.name === name);
    if (!match) return;
    backend = match.backend;
    faces = match.faces;
    texSize = match.tex_size;
  }

  function handleRigChange(nextRig: string) {
    rig = nextRig;
    if (nextRig === 'humanoid') {
      height = 1.8;
      if (collision === 'convex') collision = 'none';
    } else if (nextRig === 'none') {
      height = 1.0;
    }
  }

  function addFiles(incoming: FileList | File[]) {
    dropError = null;
    const added: ComposerFile[] = [];
    for (const file of Array.from(incoming)) {
      if (!file.type.startsWith('image/') && !/\.(png|jpe?g|webp)$/i.test(file.name)) {
        dropError = 'Only PNG, JPG, or WebP concept images are supported.';
        continue;
      }
      const fallbackName = file.name && file.name !== 'image.png' ? file.name : `concept_${files.length + added.length + 1}.png`;
      added.push({
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
        file,
        previewUrl: URL.createObjectURL(file),
        assetName: slugFromFilename(fallbackName),
      });
    }
    if (added.length > 0) {
      files = [...files, ...added];
    }
  }

  function removeFile(id: string) {
    const target = files.find((f) => f.id === id);
    if (target) URL.revokeObjectURL(target.previewUrl);
    files = files.filter((f) => f.id !== id);
  }

  function clearFiles() {
    for (const item of files) URL.revokeObjectURL(item.previewUrl);
    files = [];
  }

  function handleDragOver(ev: DragEvent) {
    ev.preventDefault();
    isDragging = true;
  }

  function handleDragLeave(ev: DragEvent) {
    ev.preventDefault();
    isDragging = false;
  }

  function handleDrop(ev: DragEvent) {
    ev.preventDefault();
    isDragging = false;
    if (ev.dataTransfer?.files?.length) {
      addFiles(ev.dataTransfer.files);
    }
  }

  function handleBrowseChange(ev: Event) {
    const input = ev.currentTarget as HTMLInputElement;
    if (input.files?.length) {
      addFiles(input.files);
      input.value = '';
    }
  }

  async function handleSubmit(ev: SubmitEvent) {
    ev.preventDefault();
    if (files.length === 0 || submitting) return;
    const params: JobParams = {
      preset,
      backend,
      compute,
      colab_gpu: colabGpu,
      ...(compute === 'modal' ? { modal_gpu: modalGpu } : {}),
      faces: Number(faces) || 5000,
      tex_size: Number(texSize) || 2048,
      rig,
      test_anim: rig !== 'none' ? testAnim : false,
      fingers: rig === 'humanoid' ? fingers : false,
      height: Number(height) || 1.0,
      collision,
    };
    const items = files.map((f) => ({
      file: f.file,
      assetName: slugFromFilename(f.assetName || f.file.name),
    }));
    const ok = await onSubmit(items, params);
    if (ok) {
      clearFiles();
    }
  }

  function formatPresetLabel(name: string): string {
    return name.charAt(0).toUpperCase() + name.slice(1);
  }
</script>

<form class="create-panel" onsubmit={handleSubmit}>
  <div class="panel-header">
    <h2 class="panel-title">New asset</h2>
    <span class="paste-hint">
      <kbd>⌘V</kbd>
      <span>paste</span>
    </span>
  </div>

  <!-- Dropzone -->
  <div
    class="dropzone"
    class:is-dragging={isDragging}
    class:has-files={files.length > 0}
    role="button"
    tabindex="0"
    bind:this={dropzoneEl}
    aria-label="Drop concept images or click to browse"
    ondragover={handleDragOver}
    ondragleave={handleDragLeave}
    ondrop={handleDrop}
    onclick={() => fileInputEl?.click()}
    onkeydown={(ev) => {
      if (ev.key === 'Enter' || ev.key === ' ') {
        ev.preventDefault();
        fileInputEl?.click();
      }
    }}
  >
    <input
      bind:this={fileInputEl}
      type="file"
      accept="image/png,image/jpeg,image/webp"
      multiple
      class="sr-only"
      onchange={handleBrowseChange}
    />
    <Icon name="upload" size={16} />
    <div class="drop-copy">
      <span class="drop-main">Drop PNG, JPG, or WebP</span>
      <span class="drop-sub">Browse or paste from clipboard</span>
    </div>
  </div>

  {#if dropError}
    <p class="drop-error">{dropError}</p>
  {/if}

  {#if files.length > 0}
    <div class="file-list">
      {#each files as item (item.id)}
        <div class="file-row">
          <img class="file-thumb thumb-outline" src={item.previewUrl} alt="" />
          <input
            type="text"
            class="field-input file-name-input"
            aria-label="Asset name"
            bind:value={item.assetName}
            placeholder="asset_name"
          />
          <button
            type="button"
            class="icon-btn"
            aria-label="Remove image"
            onclick={() => removeFile(item.id)}
          >
            <Icon name="x" size={14} />
          </button>
        </div>
      {/each}
    </div>
  {/if}

  <!-- Preset segmented control -->
  <div class="field-group">
    <div class="field-label-row">
      <span class="field-label">Preset</span>
      <span class="mono field-meta">{faces.toLocaleString()}f · {texSize}px</span>
    </div>
    <div class="segmented" style="grid-template-columns: repeat({presets.length}, 1fr);">
      {#each presets as p}
        <button
          type="button"
          class:is-active={preset === p.name}
          onclick={() => applyPreset(p.name)}
        >
          {formatPresetLabel(p.name)}
        </button>
      {/each}
    </div>
  </div>

  <!-- Collapsible fine controls -->
  <button
    type="button"
    class="advanced-toggle"
    aria-expanded={showAdvanced}
    onclick={() => (showAdvanced = !showAdvanced)}
  >
    <Icon name="sliders" size={14} />
    <span>Pipeline options</span>
    <span class="advanced-summary mono">{compute} · {rig === 'none' ? collision : rig}</span>
    <Icon name={showAdvanced ? 'chevron-up' : 'chevron-down'} size={13} />
  </button>

  {#if showAdvanced}
    <div class="advanced-grid">
      <label class="field-block">
        <span class="field-label">Backend</span>
        <select class="field-select" bind:value={backend}>
          {#each backendOptions as opt}
            <option value={opt}>{BACKEND_LABELS[opt] || opt}</option>
          {/each}
        </select>
      </label>

      <label class="field-block">
        <span class="field-label">Compute</span>
        <select class="field-select" bind:value={compute}>
          {#each computeOptions as opt}
            <option value={opt}>{COMPUTE_LABELS[opt] || opt}</option>
          {/each}
        </select>
      </label>

      {#if compute === 'modal'}
        <label class="field-block">
          <span class="field-label">Modal GPU</span>
          <select class="field-select tabular" bind:value={modalGpu}>
            {#each modalGpuOptions as opt}
              <option value={opt}>{MODAL_GPU_LABELS[opt] || opt}</option>
            {/each}
          </select>
        </label>
        {#if system && system.modal_ok === false}
          <p class="setup-hint">Run: <code class="mono">3dize modal deploy</code></p>
        {/if}
      {/if}

      {#if compute === 'runpod' && system && system.runpod_ok === false}
        <p class="setup-hint">Set <code class="mono">[runpod] endpoint_id &amp; api_key</code> in config.toml</p>
      {/if}

      {#if compute === 'colab'}
        <label class="field-block">
          <span class="field-label">Colab GPU</span>
          <select class="field-select" bind:value={colabGpu}>
            {#each colabGpuOptions as opt}
              <option value={opt}>{opt}</option>
            {/each}
          </select>
        </label>
      {/if}

      <label class="field-block">
        <span class="field-label">Rigging</span>
        <select
          class="field-select"
          value={rig}
          onchange={(ev) => handleRigChange((ev.currentTarget as HTMLSelectElement).value)}
        >
          {#each rigOptions as opt}
            <option value={opt}>{RIG_LABELS[opt] || opt}</option>
          {/each}
        </select>
      </label>

      {#if rig !== 'none'}
        <div class="check-row">
          <label class="check-item">
            <input type="checkbox" bind:checked={testAnim} />
            <span>Test loop anim</span>
          </label>
          {#if rig === 'humanoid'}
            <label class="check-item">
              <input type="checkbox" bind:checked={fingers} />
              <span>Finger bones</span>
            </label>
          {/if}
        </div>
      {/if}

      <div class="two-col">
        <label class="field-block">
          <span class="field-label">Height (m)</span>
          <input
            type="number"
            class="field-input tabular"
            min="0.1"
            max="20"
            step="0.1"
            bind:value={height}
          />
        </label>

        <label class="field-block">
          <span class="field-label">Collision</span>
          <select class="field-select" bind:value={collision}>
            {#each collisionOptions as opt}
              <option value={opt}>{COLLISION_LABELS[opt] || opt}</option>
            {/each}
          </select>
        </label>
      </div>

      <div class="two-col">
        <label class="field-block">
          <span class="field-label">Faces</span>
          <input
            type="number"
            class="field-input tabular"
            min="300"
            max="50000"
            step="500"
            bind:value={faces}
          />
        </label>

        <label class="field-block">
          <span class="field-label">Texture size</span>
          <select class="field-select tabular" bind:value={texSize}>
            <option value={1024}>1024</option>
            <option value={2048}>2048</option>
            <option value={4096}>4096</option>
          </select>
        </label>
      </div>
    </div>
  {/if}

  <button
    type="submit"
    class="btn-primary submit-btn"
    disabled={files.length === 0 || submitting}
  >
    {#if submitting}
      Queueing…
    {:else if files.length > 1}
      Queue {files.length} assets
    {:else}
      Generate asset
    {/if}
  </button>
</form>

<style>
  .create-panel {
    display: flex;
    flex-direction: column;
    gap: 10px;
    padding: 12px 16px 14px;
    flex-shrink: 0;
  }

  .panel-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
  }

  .panel-title {
    font-size: 13px;
    font-weight: 500;
    color: var(--text-primary);
  }

  .paste-hint {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 11px;
    color: var(--text-muted);
  }

  .dropzone {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 12px;
    border-radius: var(--radius-panel);
    background-color: var(--bg-base);
    border: 1px dashed var(--border-strong);
    color: var(--text-secondary);
    cursor: pointer;
    transition: border-color var(--dur-fast) var(--ease-out), background-color var(--dur-fast) var(--ease-out), color var(--dur-fast) var(--ease-out);
  }

  .dropzone:hover {
    border-color: var(--border-selected);
    color: var(--text-primary);
  }

  .dropzone.is-dragging {
    border-style: solid;
    border-color: var(--accent);
    background-color: var(--accent-soft);
    color: var(--text-primary);
  }

  .dropzone.has-files {
    padding: 8px 12px;
  }

  .drop-copy {
    display: flex;
    flex-direction: column;
    gap: 1px;
    min-width: 0;
  }

  .drop-main {
    font-size: 12px;
    font-weight: 500;
    color: var(--text-primary);
  }

  .drop-sub {
    font-size: 11px;
    color: var(--text-muted);
  }

  .drop-error {
    font-size: 11px;
    color: #e49797;
  }

  .setup-hint {
    font-size: 11px;
    line-height: 1.35;
    color: var(--text-muted);
  }

  .setup-hint code {
    color: var(--text-secondary);
  }

  .file-list {
    display: flex;
    flex-direction: column;
    gap: 6px;
    max-height: 140px;
    overflow-y: auto;
  }

  .file-row {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 4px;
    border-radius: var(--radius-control);
    background-color: var(--bg-raised);
    border: 1px solid var(--border);
  }

  .file-thumb {
    width: 30px;
    height: 30px;
    border-radius: 5px;
    object-fit: cover;
    background-color: var(--bg-base);
    flex-shrink: 0;
  }

  .file-name-input {
    height: 28px;
    border-color: transparent;
    background-color: transparent;
    padding: 0 6px;
    font-family: var(--font-mono);
    font-size: 11px;
  }

  .file-name-input:hover,
  .file-name-input:focus {
    background-color: var(--bg-base);
    border-color: var(--border-strong);
  }

  .icon-btn {
    width: 26px;
    height: 26px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    border-radius: 5px;
    color: var(--text-muted);
    flex-shrink: 0;
    transition: background-color var(--dur-fast) var(--ease-out), color var(--dur-fast) var(--ease-out);
  }

  .icon-btn:hover {
    background-color: var(--bg-hover);
    color: var(--text-primary);
  }

  .field-group,
  .field-block {
    display: flex;
    flex-direction: column;
    gap: 5px;
  }

  .field-label-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
  }

  .field-label {
    font-size: 11px;
    color: var(--text-secondary);
  }

  .field-meta {
    font-size: 11px;
    color: var(--text-muted);
  }

  .advanced-toggle {
    display: flex;
    align-items: center;
    gap: 6px;
    width: 100%;
    height: 30px;
    padding: 0 8px;
    border-radius: var(--radius-control);
    background-color: var(--bg-raised);
    border: 1px solid var(--border);
    color: var(--text-secondary);
    font-size: 12px;
    transition: background-color var(--dur-fast) var(--ease-out), color var(--dur-fast) var(--ease-out), border-color var(--dur-fast) var(--ease-out);
  }

  .advanced-toggle:hover {
    background-color: var(--bg-hover);
    color: var(--text-primary);
    border-color: var(--border-strong);
  }

  .advanced-summary {
    margin-left: auto;
    font-size: 11px;
    color: var(--text-muted);
  }

  .advanced-grid {
    display: flex;
    flex-direction: column;
    gap: 8px;
    padding: 10px;
    border-radius: var(--radius-panel);
    background-color: var(--bg-base);
    border: 1px solid var(--border);
    max-height: 280px;
    overflow-y: auto;
  }

  .two-col {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }

  .check-row {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    padding: 2px 0;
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

  .submit-btn {
    width: 100%;
    margin-top: 2px;
  }

  .sr-only {
    position: absolute;
    width: 1px;
    height: 1px;
    padding: 0;
    margin: -1px;
    overflow: hidden;
    clip: rect(0, 0, 0, 0);
    white-space: nowrap;
    border: 0;
  }
</style>
