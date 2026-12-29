<script lang="ts">
  import type { SystemInfo } from '../lib/types';
  import { formatDuration } from '../lib/format';
  import Icon from './Icon.svelte';

  let {
    system,
    connected,
    runningCount,
    queuedCount,
    activeElapsedS,
    colabBusy,
    onColabAction,
    onNewAsset,
  }: {
    system: SystemInfo | null;
    connected: boolean;
    runningCount: number;
    queuedCount: number;
    activeElapsedS: number | null;
    colabBusy: boolean;
    onColabAction: (action: 'up' | 'down', gpu?: string) => void;
    onNewAsset: () => void;
  } = $props();

  let selectedGpu = $state('L4');
  let copied = $state(false);
  let copyTimer: number | null = null;

  $effect(() => {
    if (system?.colab?.gpu && !colabBusy) {
      selectedGpu = system.colab.gpu;
    }
  });

  const lanUrl = $derived(
    system?.lan_urls?.[0] ||
      (system?.hostname ? `http://${system.hostname}:8432` : window.location.origin),
  );
  const hostLabel = $derived(system?.hostname || window.location.host);
  const colabAvailable = $derived(system?.colab_cli_ok === true);
  const colabActive = $derived(system?.colab?.active === true);
  const colabGpus = $derived(system?.options?.colab_gpus?.length ? system.options.colab_gpus : ['L4', 'A100', 'H100']);
  const modalReady = $derived(system?.modal_ok === true);
  const modalGpu = $derived(system?.modal?.gpu || 'L40S');

  async function copyLanUrl() {
    try {
      await navigator.clipboard.writeText(lanUrl);
      copied = true;
      if (copyTimer !== null) window.clearTimeout(copyTimer);
      copyTimer = window.setTimeout(() => {
        copied = false;
      }, 1500);
    } catch {
      // Fallback silently if clipboard API is unavailable over HTTP LAN.
      const input = document.createElement('input');
      input.value = lanUrl;
      document.body.appendChild(input);
      input.select();
      try {
        document.execCommand('copy');
        copied = true;
        if (copyTimer !== null) window.clearTimeout(copyTimer);
        copyTimer = window.setTimeout(() => {
          copied = false;
        }, 1500);
      } finally {
        input.remove();
      }
    }
  }
</script>

<header class="topbar">
  <div class="topbar-left">
    <div class="brand" aria-label="3dizer">
      <svg class="brand-mark" width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true">
        <path d="M12 2.5 20.5 7.25v9.5L12 21.5 3.5 16.75v-9.5L12 2.5Z" stroke="currentColor" stroke-width="1.6" />
        <path d="M12 12 20.5 7.25M12 12 3.5 7.25M12 12v9.5" stroke="currentColor" stroke-width="1.4" opacity="0.65" />
        <circle cx="12" cy="12" r="2" fill="#478cbf" />
      </svg>
      <span class="wordmark">3dizer</span>
    </div>

    <span class="divider" aria-hidden="true"></span>

    <button
      type="button"
      class="host-btn"
      title={`Copy LAN URL: ${lanUrl}`}
      onclick={copyLanUrl}
    >
      <span class="status-dot" class:completed={connected} class:warning={!connected}></span>
      <span class="mono host-text">{copied ? 'Copied URL' : hostLabel}</span>
      <Icon name={copied ? 'check' : 'copy'} size={13} />
    </button>
  </div>

  <div class="topbar-center">
    <div class="queue-pill" class:is-running={runningCount > 0} role="status" aria-live="polite">
      <span
        class="status-dot"
        class:running={runningCount > 0}
        class:queued={runningCount === 0 && queuedCount > 0}
      ></span>
      {#if runningCount > 0}
        <span>Running {runningCount}</span>
        {#if queuedCount > 0}
          <span class="sep">·</span>
          <span>Queued {queuedCount}</span>
        {/if}
        {#if activeElapsedS !== null}
          <span class="sep">·</span>
          <span class="mono elapsed">{formatDuration(activeElapsedS)}</span>
        {/if}
      {:else if queuedCount > 0}
        <span>Queued {queuedCount}</span>
      {:else}
        <span class="muted">Idle</span>
      {/if}
    </div>
  </div>

  <div class="topbar-right">
    <div
      class="modal-pill"
      class:is-ready={modalReady}
      title={modalReady
        ? `Modal serverless worker ready (${modalGpu}) — scales to zero automatically`
        : 'Deploy serverless worker: 3dize modal deploy'}
      aria-label={modalReady ? `Modal ready on ${modalGpu}` : 'Modal not deployed'}
    >
      <span class="status-dot" class:ready={modalReady}></span>
      {#if modalReady}
        <span class="modal-text">Modal</span>
        <span class="sep modal-gpu">·</span>
        <span class="mono modal-gpu">{modalGpu}</span>
      {:else}
        <span class="modal-text muted">Modal off</span>
      {/if}
    </div>

    <div
      class="colab-control"
      title={colabAvailable
        ? 'Colab AI Ultra warm GPU session'
        : 'google-colab-cli is not installed on this Mac host'}
    >
      <span class="status-dot" class:running={colabActive}></span>
      <span class="colab-label">Colab</span>
      <select
        class="colab-select"
        aria-label="Colab GPU type"
        bind:value={selectedGpu}
        disabled={!colabAvailable || colabActive || colabBusy}
      >
        {#each colabGpus as gpu}
          <option value={gpu}>{gpu}</option>
        {/each}
      </select>
      <button
        type="button"
        class="btn-secondary colab-btn"
        disabled={!colabAvailable || colabBusy}
        onclick={() => onColabAction(colabActive ? 'down' : 'up', selectedGpu)}
      >
        {#if colabBusy}
          {colabActive ? 'Stopping…' : 'Starting…'}
        {:else}
          {colabActive ? 'Stop VM' : 'Start warm VM'}
        {/if}
      </button>
    </div>

    <button type="button" class="btn-primary new-asset-btn" onclick={onNewAsset}>
      <Icon name="plus" size={14} stroke={1.8} />
      <span>New asset</span>
    </button>
  </div>
</header>

<style>
  .topbar {
    height: var(--topbar-h);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 0 12px 0 16px;
    background-color: var(--bg-surface);
    border-bottom: 1px solid var(--border);
    flex-shrink: 0;
    z-index: 20;
  }

  .topbar-left,
  .topbar-center,
  .topbar-right {
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
  }

  .topbar-left {
    flex: 1;
  }

  .topbar-center {
    flex: 0 0 auto;
  }

  .topbar-right {
    flex: 1;
    justify-content: flex-end;
  }

  .brand {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    color: var(--text-primary);
    flex-shrink: 0;
  }

  .brand-mark {
    display: block;
    color: var(--text-primary);
  }

  .wordmark {
    font-size: 14px;
    font-weight: 500;
    letter-spacing: -0.01em;
    color: var(--text-primary);
  }

  .divider {
    width: 1px;
    height: 16px;
    background-color: var(--border);
    flex-shrink: 0;
  }

  .host-btn {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    height: 28px;
    padding: 0 8px;
    border-radius: var(--radius-sm);
    color: var(--text-secondary);
    font-size: 12px;
    transition: background-color var(--dur-fast) var(--ease-out), color var(--dur-fast) var(--ease-out), transform var(--dur-press) var(--ease-out);
    min-width: 0;
  }

  .host-btn:hover {
    background-color: var(--bg-hover);
    color: var(--text-primary);
  }

  .host-btn:active {
    transform: scale(0.96);
  }

  .host-text {
    max-width: 180px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  .queue-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    height: 28px;
    padding: 0 10px;
    border-radius: var(--radius-control);
    background-color: var(--bg-base);
    border: 1px solid var(--border);
    color: var(--text-secondary);
    font-size: 12px;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }

  .queue-pill.is-running {
    border-color: var(--accent-border);
    color: var(--text-primary);
  }

  .queue-pill .muted {
    color: var(--text-muted);
  }

  .queue-pill .sep {
    color: var(--text-muted);
  }

  .elapsed {
    color: var(--text-secondary);
  }

  .colab-control {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    height: 32px;
    padding: 0 3px 0 10px;
    border-radius: var(--radius-control);
    background-color: var(--bg-base);
    border: 1px solid var(--border);
    white-space: nowrap;
  }

  .modal-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    height: 32px;
    padding: 0 10px;
    border-radius: var(--radius-control);
    background-color: var(--bg-base);
    border: 1px solid var(--border);
    color: var(--text-secondary);
    font-size: 12px;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
    flex-shrink: 0;
  }

  .modal-pill.is-ready {
    color: var(--text-primary);
  }

  .modal-pill .muted {
    color: var(--text-muted);
  }

  .modal-pill .sep {
    color: var(--text-muted);
  }

  .modal-gpu {
    font-size: 11px;
    color: var(--text-secondary);
  }

  .colab-label {
    font-size: 12px;
    color: var(--text-secondary);
  }

  .colab-select {
    height: 24px;
    padding: 0 6px;
    border-radius: 5px;
    background-color: var(--bg-raised);
    border: 1px solid var(--border);
    color: var(--text-primary);
    font-family: var(--font-mono);
    font-size: 11px;
    cursor: pointer;
    transition: border-color var(--dur-fast) var(--ease-out);
  }

  .colab-select:disabled {
    opacity: 0.5;
    cursor: not-allowed;
  }

  .colab-btn {
    height: 24px;
    padding: 0 8px;
    border-radius: 5px;
    font-size: 12px;
  }

  .new-asset-btn {
    height: 32px;
    padding: 0 12px;
    font-size: 12px;
  }

  @media (max-width: 960px) {
    .colab-label,
    .host-text,
    .modal-gpu {
      display: none;
    }
  }
</style>
