<script lang="ts">
  import type { BoneLandmark, LandmarksPayload } from '../lib/types';
  import Icon from './Icon.svelte';

  let {
    original,
    edited,
    activeBone,
    onSelectBone,
    onChange,
  }: {
    original: LandmarksPayload;
    edited: LandmarksPayload;
    activeBone: string | null;
    onSelectBone: (boneName: string | null) => void;
    onChange: (next: LandmarksPayload) => void;
  } = $props();

  let filter = $state('');

  const boneNames = $derived(Object.keys(edited.bones || {}));
  const filteredBones = $derived(
    filter.trim()
      ? boneNames.filter((n) => n.toLowerCase().includes(filter.trim().toLowerCase()))
      : boneNames,
  );

  function clonePayload(src: LandmarksPayload): LandmarksPayload {
    const bones: Record<string, BoneLandmark> = {};
    for (const [k, v] of Object.entries(src.bones || {})) {
      bones[k] = {
        head: [v.head[0], v.head[1], v.head[2]],
        tail: [v.tail[0], v.tail[1], v.tail[2]],
      };
    }
    return { meta: src.meta ? { ...src.meta } : {}, bones };
  }

  function updateCoord(boneName: string, end: 'head' | 'tail', axis: 0 | 1 | 2, rawValue: string) {
    const num = Number(rawValue);
    if (!Number.isFinite(num)) return;
    const next = clonePayload(edited);
    if (!next.bones[boneName]) return;
    next.bones[boneName][end][axis] = Math.round(num * 1000) / 1000;
    onChange(next);
  }

  function resetBone(boneName: string) {
    const src = original.bones?.[boneName];
    if (!src) return;
    const next = clonePayload(edited);
    next.bones[boneName] = {
      head: [src.head[0], src.head[1], src.head[2]],
      tail: [src.tail[0], src.tail[1], src.tail[2]],
    };
    onChange(next);
  }

  function resetAll() {
    onChange(clonePayload(original));
  }

  function isModified(boneName: string): boolean {
    const a = original.bones?.[boneName];
    const b = edited.bones?.[boneName];
    if (!a || !b) return false;
    return (
      a.head.some((v, i) => Math.abs(v - b.head[i]) > 1e-4) ||
      a.tail.some((v, i) => Math.abs(v - b.tail[i]) > 1e-4)
    );
  }

  const AXES: Array<{ idx: 0 | 1 | 2; label: string }> = [
    { idx: 0, label: 'X' },
    { idx: 1, label: 'Y' },
    { idx: 2, label: 'Z' },
  ];
</script>

<div class="landmark-editor">
  <div class="lm-toolbar">
    <input
      type="search"
      class="field-input lm-search"
      placeholder="Filter bones"
      bind:value={filter}
      aria-label="Filter landmark bones"
    />
    <button type="button" class="btn-ghost lm-reset-all" onclick={resetAll} title="Reset all landmarks">
      <Icon name="rotate-ccw" size={12} />
      <span>Reset</span>
    </button>
  </div>

  <p class="lm-caption">
    Coordinates in Blender Z-up meters. Select a bone to highlight it in the viewport.
  </p>

  <div class="lm-list">
    {#each filteredBones as boneName (boneName)}
      {@const lm = edited.bones[boneName]}
      {@const selected = activeBone === boneName}
      {@const dirty = isModified(boneName)}
      <div class="lm-item" class:is-selected={selected}>
        <button
          type="button"
          class="lm-head"
          onclick={() => onSelectBone(selected ? null : boneName)}
        >
          <span class="lm-dot" class:is-dirty={dirty} class:is-selected={selected}></span>
          <span class="lm-name mono">{boneName}</span>
          {#if dirty}
            <span class="lm-edited">edited</span>
          {/if}
          <Icon name={selected ? 'chevron-up' : 'chevron-down'} size={12} />
        </button>

        {#if selected && lm}
          <div class="lm-coords">
            <div class="coord-group">
              <div class="coord-row-head">
                <span class="coord-label">Head</span>
                {#if dirty}
                  <button
                    type="button"
                    class="lm-bone-reset"
                    onclick={() => resetBone(boneName)}
                  >
                    Reset bone
                  </button>
                {/if}
              </div>
              <div class="axis-grid">
                {#each AXES as ax}
                  <label class="axis-field">
                    <span class="axis-key mono">{ax.label}</span>
                    <input
                      type="number"
                      class="axis-input mono"
                      step="0.01"
                      value={lm.head[ax.idx].toFixed(3)}
                      onchange={(ev) =>
                        updateCoord(boneName, 'head', ax.idx, (ev.currentTarget as HTMLInputElement).value)}
                    />
                  </label>
                {/each}
              </div>
            </div>

            <div class="coord-group">
              <span class="coord-label">Tail</span>
              <div class="axis-grid">
                {#each AXES as ax}
                  <label class="axis-field">
                    <span class="axis-key mono">{ax.label}</span>
                    <input
                      type="number"
                      class="axis-input mono"
                      step="0.01"
                      value={lm.tail[ax.idx].toFixed(3)}
                      onchange={(ev) =>
                        updateCoord(boneName, 'tail', ax.idx, (ev.currentTarget as HTMLInputElement).value)}
                    />
                  </label>
                {/each}
              </div>
            </div>
          </div>
        {/if}
      </div>
    {/each}
  </div>
</div>

<style>
  .landmark-editor {
    display: flex;
    flex-direction: column;
    gap: 8px;
    padding: 8px;
    border-radius: var(--radius-control);
    background-color: var(--bg-base);
    border: 1px solid var(--border);
  }

  .lm-toolbar {
    display: flex;
    align-items: center;
    gap: 6px;
  }

  .lm-search {
    height: 26px;
    font-size: 11px;
  }

  .lm-reset-all {
    height: 26px;
    padding: 0 6px;
    font-size: 11px;
    flex-shrink: 0;
  }

  .lm-caption {
    font-size: 11px;
    color: var(--text-muted);
    line-height: 1.35;
  }

  .lm-list {
    display: flex;
    flex-direction: column;
    gap: 2px;
    max-height: 240px;
    overflow-y: auto;
  }

  .lm-item {
    border-radius: var(--radius-sm);
    border: 1px solid transparent;
    background-color: var(--bg-surface);
  }

  .lm-item.is-selected {
    border-color: var(--accent-border);
    background-color: var(--bg-raised);
  }

  .lm-head {
    display: flex;
    align-items: center;
    gap: 6px;
    width: 100%;
    padding: 5px 8px;
    text-align: left;
    color: var(--text-secondary);
    transition: color var(--dur-fast) var(--ease-out);
  }

  .lm-head:hover {
    color: var(--text-primary);
  }

  .lm-dot {
    width: 5px;
    height: 5px;
    border-radius: 999px;
    background-color: var(--text-muted);
    flex-shrink: 0;
  }

  .lm-dot.is-dirty {
    background-color: var(--warn);
  }

  .lm-dot.is-selected {
    background-color: var(--accent);
  }

  .lm-name {
    font-size: 11px;
    color: var(--text-primary);
    flex: 1;
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  .lm-edited {
    font-size: 10px;
    color: var(--warn);
  }

  .lm-coords {
    display: flex;
    flex-direction: column;
    gap: 6px;
    padding: 4px 8px 8px;
    border-top: 1px solid var(--border);
  }

  .coord-group {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }

  .coord-row-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
  }

  .coord-label {
    font-size: 11px;
    color: var(--text-muted);
  }

  .lm-bone-reset {
    font-size: 10px;
    color: var(--text-secondary);
    text-decoration: underline;
    text-underline-offset: 2px;
  }

  .lm-bone-reset:hover {
    color: var(--text-primary);
  }

  .axis-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 4px;
  }

  .axis-field {
    display: flex;
    align-items: center;
    gap: 3px;
    height: 24px;
    padding: 0 5px;
    border-radius: 4px;
    background-color: var(--bg-base);
    border: 1px solid var(--border);
  }

  .axis-field:focus-within {
    border-color: var(--accent-border);
  }

  .axis-key {
    font-size: 10px;
    color: var(--text-muted);
    flex-shrink: 0;
  }

  .axis-input {
    width: 100%;
    min-width: 0;
    border: 0;
    background: transparent;
    color: var(--text-primary);
    font-size: 11px;
    padding: 0;
    outline: none;
  }
</style>
