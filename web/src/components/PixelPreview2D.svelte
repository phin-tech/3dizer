<script lang="ts">
  import type { JobSummary, PixelClipInfo, PixelMeta } from '../lib/types';
  import Icon from './Icon.svelte';

  type ChannelMode = 'torch' | 'diffuse' | 'normal' | 'specular' | 'atlas';
  type ZoomChoice = 'auto' | 3 | 5 | 7 | 9;

  const COMPASS_CELLS: Array<{ dir: string; label: string; isCenter?: boolean }> = [
    { dir: 'nw', label: 'NW' },
    { dir: 'n', label: 'N' },
    { dir: 'ne', label: 'NE' },
    { dir: 'w', label: 'W' },
    { dir: 'center', label: '•', isCenter: true },
    { dir: 'e', label: 'E' },
    { dir: 'sw', label: 'SW' },
    { dir: 's', label: 'S' },
    { dir: 'se', label: 'SE' },
  ];

  const CHANNEL_ITEMS: Array<{ key: ChannelMode; label: string }> = [
    { key: 'torch', label: '2D torch lit' },
    { key: 'diffuse', label: 'Flat diffuse' },
    { key: 'normal', label: '2D normal' },
    { key: 'specular', label: '2D specular' },
    { key: 'atlas', label: 'Full atlas' },
  ];

  const ZOOM_ITEMS: Array<{ key: ZoomChoice; label: string }> = [
    { key: 'auto', label: 'Auto' },
    { key: 3, label: '3×' },
    { key: 5, label: '5×' },
    { key: 7, label: '7×' },
    { key: 9, label: '9×' },
  ];

  let { job }: { job: JobSummary } = $props();

  const pixel = $derived(job.pixel as PixelMeta);
  const diffuseUrl = $derived(job.urls?.pixel_diffuse || null);
  const normalUrl = $derived(job.urls?.pixel_normal || null);
  const specularUrl = $derived(job.urls?.pixel_specular || null);

  // Cache key forces fresh texture reload whenever a new render completes on the same run ID.
  const assetKey = $derived(
    [
      job.run_id,
      job.updated_at || '',
      diffuseUrl || '',
      normalUrl || '',
      specularUrl || '',
      pixel.atlas_w,
      pixel.atlas_h,
      pixel.cell_w,
      pixel.cell_h,
      pixel.pitch_deg,
      pixel.palette,
      pixel.outline,
      pixel.dither,
      pixel.clips.length,
    ].join('|'),
  );

  let stageEl: HTMLDivElement | undefined = $state();
  let canvasEl: HTMLCanvasElement | undefined = $state();
  let atlasCanvasEl: HTMLCanvasElement | undefined = $state();
  let frameWrapEl: HTMLDivElement | undefined = $state();

  let channel = $state<ChannelMode>('torch');
  let zoomChoice = $state<ZoomChoice>('auto');
  let autoZoom = $state(5);
  let showGrid = $state(false);
  let showPivot = $state(true);
  let orbitTorch = $state(true);

  let loading = $state(true);
  let loadError = $state<string | null>(null);
  let texturesReadyVersion = $state(0);

  // Selection state
  let activeClipName = $state('');
  let activeDir = $state('');
  let frameIdx = $state(0);
  let isPlaying = $state(true);
  let lastInitRunKey = '';

  // Torch position in native cell pixel coordinates
  let torchX = $state(48);
  let torchY = $state(16);
  let pointerHovering = $state(false);
  let orbitAngle = -Math.PI * 0.35;

  // Offscreen decoded atlas buffers (non-reactive for zero GC overhead)
  let diffuseAtlas: ImageData | null = null;
  let normalAtlas: ImageData | null = null;
  let specularAtlas: ImageData | null = null;
  let outImageData: ImageData | null = null;
  let outW = 0;
  let outH = 0;
  let loadToken = 0;
  let objectUrls: string[] = [];

  const availableDirs = $derived(
    new Set((pixel.directions || []).map((d) => d.toLowerCase())),
  );

  const uniqueClips = $derived.by(() => {
    const seen = new Set<string>();
    const out: string[] = [];
    for (const c of pixel.clips || []) {
      if (!seen.has(c.clip)) {
        seen.add(c.clip);
        out.push(c.clip);
      }
    }
    return out;
  });

  const activeClipInfo = $derived.by((): PixelClipInfo | null => {
    const list = pixel.clips || [];
    if (list.length === 0) return null;
    const clipLow = activeClipName.toLowerCase();
    const dirLow = activeDir.toLowerCase();
    return (
      list.find((c) => c.clip.toLowerCase() === clipLow && c.direction.toLowerCase() === dirLow) ||
      list.find((c) => c.clip.toLowerCase() === clipLow) ||
      list.find((c) => c.direction.toLowerCase() === dirLow) ||
      list[0]
    );
  });

  const totalFrames = $derived(Math.max(1, activeClipInfo?.frames?.length || 1));
  const activeFps = $derived(Math.max(1, activeClipInfo?.fps || pixel.fps || 10));
  const effectiveZoom = $derived(zoomChoice === 'auto' ? autoZoom : zoomChoice);
  const atlasZoom = $derived(zoomChoice === 'auto' ? Math.max(1, Math.min(3, Math.floor(autoZoom * 0.45) || 1)) : Math.max(1, Math.min(4, Math.round(zoomChoice * 0.5))));

  const displayW = $derived(pixel.cell_w * effectiveZoom);
  const displayH = $derived(pixel.cell_h * effectiveZoom);

  // Torch overlay coordinates in CSS px relative to the scaled sprite box
  const torchCssX = $derived(torchX * effectiveZoom);
  const torchCssY = $derived(torchY * effectiveZoom);

  function resetTorchDefault() {
    orbitTorch = false;
    torchX = pixel.cell_w * 0.78;
    torchY = pixel.cell_h * 0.22;
  }

  function revokeObjectUrls() {
    for (const u of objectUrls) {
      URL.revokeObjectURL(u);
    }
    objectUrls = [];
  }

  async function loadImageFromUrl(url: string, token: number): Promise<HTMLImageElement | null> {
    const res = await fetch(url, { cache: 'no-cache' });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status} loading sprite texture`);
    }
    const blob = await res.blob();
    if (token !== loadToken) return null;
    const objUrl = URL.createObjectURL(blob);
    objectUrls.push(objUrl);

    return await new Promise<HTMLImageElement>((resolve, reject) => {
      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error('Could not decode sprite PNG'));
      img.src = objUrl;
    });
  }

  function imageToImageData(img: HTMLImageElement, targetW: number, targetH: number): ImageData | null {
    const c = document.createElement('canvas');
    c.width = targetW;
    c.height = targetH;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    if (!ctx) return null;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(img, 0, 0, targetW, targetH);
    return ctx.getImageData(0, 0, targetW, targetH);
  }

  function renderAtlasCanvas() {
    if (!atlasCanvasEl || !diffuseAtlas) return;
    const w = diffuseAtlas.width;
    const h = diffuseAtlas.height;
    if (atlasCanvasEl.width !== w || atlasCanvasEl.height !== h) {
      atlasCanvasEl.width = w;
      atlasCanvasEl.height = h;
    }
    const ctx = atlasCanvasEl.getContext('2d');
    if (!ctx) return;
    ctx.imageSmoothingEnabled = false;
    ctx.putImageData(diffuseAtlas, 0, 0);
  }

  function renderFrame() {
    if (!canvasEl || !diffuseAtlas) return;
    const clip = activeClipInfo;
    if (!clip || !clip.frames || clip.frames.length === 0) return;

    const safeIdx = ((frameIdx % clip.frames.length) + clip.frames.length) % clip.frames.length;
    const rect = clip.frames[safeIdx];
    const cw = Math.max(1, rect.w || pixel.cell_w);
    const ch = Math.max(1, rect.h || pixel.cell_h);

    if (canvasEl.width !== cw || canvasEl.height !== ch) {
      canvasEl.width = cw;
      canvasEl.height = ch;
    }
    const ctx = canvasEl.getContext('2d');
    if (!ctx) return;

    if (!outImageData || outW !== cw || outH !== ch) {
      outImageData = ctx.createImageData(cw, ch);
      outW = cw;
      outH = ch;
    }

    const aw = diffuseAtlas.width;
    const ah = diffuseAtlas.height;
    const dData = diffuseAtlas.data;
    const nData = normalAtlas && normalAtlas.width === aw && normalAtlas.height === ah ? normalAtlas.data : null;
    const sData = specularAtlas && specularAtlas.width === aw && specularAtlas.height === ah ? specularAtlas.data : null;
    const oData = outImageData.data;

    const lx = torchX;
    const ly = torchY;
    const lz = Math.max(18, cw * 0.48);
    const radius = Math.max(cw, ch) * 1.55;
    const invRadius2 = 1 / (radius * radius);

    // Warm torch color + cool ambient base (Dead Cells dynamic lighting look)
    const ambR = 0.38;
    const ambG = 0.42;
    const ambB = 0.50;
    const torchR = 1.0;
    const torchG = 0.86;
    const torchB = 0.66;
    const torchIntensity = 1.6;

    const mode = channel;

    for (let y = 0; y < ch; y++) {
      const sy = rect.y + y;
      const outRow = y * cw;
      const inBoundsY = sy >= 0 && sy < ah;
      const srcRow = sy * aw;

      for (let x = 0; x < cw; x++) {
        const oi = (outRow + x) * 4;
        const sx = rect.x + x;

        if (!inBoundsY || sx < 0 || sx >= aw) {
          oData[oi] = 0;
          oData[oi + 1] = 0;
          oData[oi + 2] = 0;
          oData[oi + 3] = 0;
          continue;
        }

        const si = (srcRow + sx) * 4;
        const alpha = dData[si + 3];

        if (alpha === 0) {
          oData[oi] = 0;
          oData[oi + 1] = 0;
          oData[oi + 2] = 0;
          oData[oi + 3] = 0;
          continue;
        }

        if (mode === 'diffuse') {
          oData[oi] = dData[si];
          oData[oi + 1] = dData[si + 1];
          oData[oi + 2] = dData[si + 2];
          oData[oi + 3] = alpha;
          continue;
        }

        if (mode === 'normal') {
          if (nData) {
            oData[oi] = nData[si];
            oData[oi + 1] = nData[si + 1];
            oData[oi + 2] = nData[si + 2];
          } else {
            oData[oi] = 128;
            oData[oi + 1] = 128;
            oData[oi + 2] = 255;
          }
          oData[oi + 3] = alpha;
          continue;
        }

        if (mode === 'specular') {
          const sv = sData ? sData[si] : 0;
          oData[oi] = sv;
          oData[oi + 1] = sv;
          oData[oi + 2] = sv;
          oData[oi + 3] = alpha;
          continue;
        }

        // Exact Godot 4 PointLight2D equation (+X right, +Y down, +Z out)
        let nx = 0;
        let ny = 0;
        let nz = 1;
        if (nData) {
          nx = (nData[si] / 255) * 2 - 1;
          ny = (nData[si + 1] / 255) * 2 - 1;
          nz = (nData[si + 2] / 255) * 2 - 1;
          const nLen = Math.hypot(nx, ny, nz);
          if (nLen > 1e-4) {
            nx /= nLen;
            ny /= nLen;
            nz /= nLen;
          } else {
            nx = 0;
            ny = 0;
            nz = 1;
          }
        }

        const dx = lx - (x + 0.5);
        const dy = ly - (y + 0.5);
        const dist2 = dx * dx + dy * dy + lz * lz;
        const dist = Math.sqrt(dist2);
        const lxDir = dx / dist;
        const lyDir = dy / dist;
        const lzDir = lz / dist;

        const att = 1 / (1 + dist2 * invRadius2 * 2.1);
        const ndotl = Math.max(0, nx * lxDir + ny * lyDir + nz * lzDir);
        const diff = ndotl * att * torchIntensity;

        // Blinn-Phong specular glint (view V = (0, 0, 1))
        let spec = 0;
        if (sData && ndotl > 0) {
          const specWeight = sData[si] / 255;
          if (specWeight > 0.01) {
            const hx = lxDir;
            const hy = lyDir;
            const hz = lzDir + 1;
            const hLen = Math.hypot(hx, hy, hz) || 1;
            const ndoth = Math.max(0, (nx * hx + ny * hy + nz * hz) / hLen);
            spec = specWeight * Math.pow(ndoth, 24) * 1.25 * att;
          }
        }

        const baseR = dData[si] / 255;
        const baseG = dData[si + 1] / 255;
        const baseB = dData[si + 2] / 255;

        const r = baseR * (ambR + torchR * diff) + spec * 1.0;
        const g = baseG * (ambG + torchG * diff) + spec * 0.92;
        const b = baseB * (ambB + torchB * diff) + spec * 0.78;

        oData[oi] = r <= 0 ? 0 : r >= 1 ? 255 : (r * 255 + 0.5) | 0;
        oData[oi + 1] = g <= 0 ? 0 : g >= 1 ? 255 : (g * 255 + 0.5) | 0;
        oData[oi + 2] = b <= 0 ? 0 : b >= 1 ? 255 : (b * 255 + 0.5) | 0;
        oData[oi + 3] = alpha;
      }
    }

    ctx.putImageData(outImageData, 0, 0);
  }

  function updateTorchFromPointer(ev: PointerEvent) {
    if (!frameWrapEl) return;
    const rect = frameWrapEl.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const nx = (ev.clientX - rect.left) / rect.width;
    const ny = (ev.clientY - rect.top) / rect.height;
    torchX = Math.max(-pixel.cell_w * 0.35, Math.min(pixel.cell_w * 1.35, nx * pixel.cell_w));
    torchY = Math.max(-pixel.cell_h * 0.35, Math.min(pixel.cell_h * 1.35, ny * pixel.cell_h));
  }

  function handleStagePointerMove(ev: PointerEvent) {
    if (channel !== 'torch') return;
    pointerHovering = true;
    updateTorchFromPointer(ev);
  }

  function handleStagePointerLeave() {
    pointerHovering = false;
  }

  function selectClip(clipName: string) {
    activeClipName = clipName;
    frameIdx = 0;
  }

  function selectDirection(dir: string) {
    if (dir === 'center') {
      resetTorchDefault();
      return;
    }
    if (!availableDirs.has(dir)) return;
    activeDir = dir;
    frameIdx = 0;
  }

  function stepFrame(delta: number) {
    isPlaying = false;
    frameIdx = ((frameIdx + delta) % totalFrames + totalFrames) % totalFrames;
  }

  // Initialize default clip & direction whenever the run or available metadata changes significantly.
  $effect(() => {
    const key = `${job.run_id}|${(pixel.directions || []).join(',')}|${uniqueClips.join(',')}|${pixel.default_animation}`;
    if (key === lastInitRunKey) return;
    lastInitRunKey = key;

    const defaultClipObj =
      pixel.clips.find((c) => c.name === pixel.default_animation) || pixel.clips[0] || null;
    if (defaultClipObj) {
      activeClipName = defaultClipObj.clip;
      activeDir = defaultClipObj.direction.toLowerCase();
    } else {
      activeClipName = uniqueClips[0] || '';
      activeDir = pixel.directions[0]?.toLowerCase() || '';
    }
    frameIdx = 0;
    torchX = pixel.cell_w * 0.78;
    torchY = pixel.cell_h * 0.22;
  });

  // Fetch & decode diffuse/normal/specular PNG sheets offscreen.
  $effect(() => {
    const _k = assetKey;
    const dUrl = diffuseUrl;
    const nUrl = normalUrl;
    const sUrl = specularUrl;

    if (!dUrl) {
      loading = false;
      loadError = 'No pixel spritesheet URL available.';
      return;
    }

    const token = ++loadToken;
    loading = true;
    loadError = null;

    void (async () => {
      try {
        const [dImg, nImg, sImg] = await Promise.all([
          loadImageFromUrl(dUrl, token),
          nUrl ? loadImageFromUrl(nUrl, token).catch(() => null) : Promise.resolve(null),
          sUrl ? loadImageFromUrl(sUrl, token).catch(() => null) : Promise.resolve(null),
        ]);
        if (token !== loadToken || !dImg) return;

        const aw = dImg.naturalWidth || pixel.atlas_w || pixel.cell_w;
        const ah = dImg.naturalHeight || pixel.atlas_h || pixel.cell_h;
        diffuseAtlas = imageToImageData(dImg, aw, ah);
        normalAtlas = nImg ? imageToImageData(nImg, aw, ah) : null;
        specularAtlas = sImg ? imageToImageData(sImg, aw, ah) : null;
        outImageData = null;

        loading = false;
        texturesReadyVersion += 1;
      } catch (err) {
        if (token !== loadToken) return;
        loading = false;
        loadError = err instanceof Error ? err.message : 'Failed to load pixel spritesheet';
      }
    })();

    return () => {
      revokeObjectUrls();
    };
  });

  // Compute crisp integer auto-zoom when container resizes.
  $effect(() => {
    if (!stageEl) return;
    const calc = () => {
      if (!stageEl) return;
      const availW = Math.max(64, stageEl.clientWidth - 180);
      const availH = Math.max(64, stageEl.clientHeight - 160);
      const fit = Math.floor(Math.min(availW / Math.max(1, pixel.cell_w), availH / Math.max(1, pixel.cell_h)));
      autoZoom = Math.max(2, Math.min(12, fit || 5));
    };
    calc();
    const ro = new ResizeObserver(calc);
    ro.observe(stageEl);
    return () => ro.disconnect();
  });

  // Re-render canvas whenever frame, channel, torch position, or loaded textures change.
  $effect(() => {
    const _v = texturesReadyVersion;
    const _ch = channel;
    const _c = activeClipInfo;
    const _f = frameIdx;
    const _tx = torchX;
    const _ty = torchY;
    const _canvas = canvasEl;
    const _atlasCanvas = atlasCanvasEl;

    if (channel === 'atlas') {
      renderAtlasCanvas();
    } else {
      renderFrame();
    }
  });

  // Sprite frame playback timer
  $effect(() => {
    if (channel === 'atlas' || !isPlaying || totalFrames <= 1) return;
    const intervalMs = Math.max(30, Math.round(1000 / activeFps));
    const timer = window.setInterval(() => {
      frameIdx = (frameIdx + 1) % totalFrames;
    }, intervalMs);
    return () => window.clearInterval(timer);
  });

  // Gentle hands-free torch orbit when enabled and pointer is not hovering
  $effect(() => {
    if (channel !== 'torch' || !orbitTorch || pointerHovering) return;
    let raf = 0;
    let prev = performance.now();
    const tick = (now: number) => {
      const dt = Math.min(0.1, (now - prev) / 1000);
      prev = now;
      orbitAngle += dt * 1.1;
      const cx = pixel.cell_w * 0.5;
      const cy = pixel.cell_h * 0.44;
      const rx = pixel.cell_w * 0.48;
      const ry = pixel.cell_h * 0.36;
      torchX = cx + Math.cos(orbitAngle) * rx;
      torchY = cy + Math.sin(orbitAngle) * ry;
      raf = window.requestAnimationFrame(tick);
    };
    raf = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(raf);
  });

  // Spacebar toggles play/pause while inspecting 2D pixel animations.
  $effect(() => {
    const onKeyDown = (ev: KeyboardEvent) => {
      const target = ev.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable)
      ) {
        return;
      }
      if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
      if (ev.code === 'Space' && channel !== 'atlas' && totalFrames > 1) {
        ev.preventDefault();
        isPlaying = !isPlaying;
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  });
</script>

<div
  class="pixel-stage"
  role="region"
  aria-label="2D pixel sprite preview"
  bind:this={stageEl}
  onpointermove={handleStagePointerMove}
  onpointerleave={handleStagePointerLeave}
>
  <!-- Channel mode, zoom, and overlay row (sits cleanly below Viewport3D variant bar) -->
  <div class="px-controls-row">
    <div class="toolbar-group" role="toolbar" aria-label="Pixel preview channel">
      {#each CHANNEL_ITEMS as item}
        <button
          type="button"
          class="tb-btn"
          class:is-active={channel === item.key}
          onclick={() => (channel = item.key)}
        >
          {item.label}
        </button>
      {/each}
    </div>

    <div class="px-right-tools" role="toolbar" aria-label="Pixel preview zoom and overlays">
      <div class="toolbar-group">
        {#each ZOOM_ITEMS as z}
          <button
            type="button"
            class="tb-btn mono"
            class:is-active={zoomChoice === z.key}
            onclick={() => (zoomChoice = z.key)}
          >
            {z.label}
          </button>
        {/each}
      </div>

      <div class="toolbar-group">
        <button
          type="button"
          class="tb-btn"
          class:is-active={orbitTorch}
          disabled={channel !== 'torch'}
          title="Orbit 2D torch around sprite"
          onclick={() => (orbitTorch = !orbitTorch)}
        >
          <Icon name="sun" size={12} />
          <span>Orbit torch</span>
        </button>

        <button
          type="button"
          class="tb-btn"
          class:is-active={showGrid}
          title="Toggle pixel grid overlay"
          onclick={() => (showGrid = !showGrid)}
        >
          <Icon name="grid" size={12} />
          <span>Grid</span>
        </button>

        <button
          type="button"
          class="tb-btn"
          class:is-active={showPivot}
          disabled={channel === 'atlas'}
          title="Toggle foot pivot crosshair"
          onclick={() => (showPivot = !showPivot)}
        >
          <Icon name="crosshair" size={12} />
          <span>Pivot</span>
        </button>
      </div>
    </div>
  </div>

  <!-- Main crisp sprite / atlas preview -->
  {#if loading}
    <div class="px-status mono">Loading spritesheet…</div>
  {:else if loadError}
    <div class="px-status is-err">
      <Icon name="alert" size={16} />
      <span>{loadError}</span>
    </div>
  {:else if channel === 'atlas'}
    <div class="atlas-scroll">
      <div
        class="atlas-frame checker-bg thumb-outline"
        style:width={`${pixel.atlas_w * atlasZoom}px`}
        style:height={`${pixel.atlas_h * atlasZoom}px`}
      >
        <canvas bind:this={atlasCanvasEl} class="pixel-canvas"></canvas>
        {#if showGrid}
          <div
            class="atlas-cell-grid"
            style:background-size={`${pixel.cell_w * atlasZoom}px ${pixel.cell_h * atlasZoom}px`}
          ></div>
        {/if}
      </div>
    </div>
  {:else}
    <div class="sprite-center">
      <div
        class="sprite-frame checker-bg thumb-outline"
        bind:this={frameWrapEl}
        style:width={`${displayW}px`}
        style:height={`${displayH}px`}
      >
        <canvas bind:this={canvasEl} class="pixel-canvas"></canvas>

        {#if showGrid && effectiveZoom >= 3}
          <div
            class="pixel-grid"
            style:background-size={`${effectiveZoom}px ${effectiveZoom}px`}
          ></div>
        {/if}

        {#if showPivot && pixel.pivot_px}
          <div
            class="pivot-x"
            style:left={`${pixel.pivot_px[0] * effectiveZoom}px`}
          ></div>
          <div
            class="pivot-y"
            style:top={`${pixel.pivot_px[1] * effectiveZoom}px`}
          ></div>
          <div
            class="pivot-dot"
            style:left={`${pixel.pivot_px[0] * effectiveZoom}px`}
            style:top={`${pixel.pivot_px[1] * effectiveZoom}px`}
          ></div>
        {/if}

        {#if channel === 'torch'}
          <div
            class="torch-marker"
            class:is-hover={pointerHovering}
            style:left={`${torchCssX}px`}
            style:top={`${torchCssY}px`}
            aria-hidden="true"
          ></div>
        {/if}
      </div>

      {#if channel === 'torch'}
        <span class="torch-hint mono">
          {pointerHovering ? 'Move cursor to aim torch' : orbitTorch ? 'Hover sprite to aim torch' : 'Hover sprite to light · click • to reset'}
        </span>
      {/if}
    </div>
  {/if}

  <!-- Bottom-left metadata readout -->
  <div class="px-meta mono">
    <span>{pixel.cell_w}×{pixel.cell_h}px</span>
    <span>·</span>
    <span>{pixel.pitch_deg.toFixed(1)}°</span>
    <span>·</span>
    <span>{pixel.dirs_count} dir{pixel.dirs_count === 1 ? '' : 's'}</span>
    <span>·</span>
    <span>{pixel.palette}</span>
    {#if activeClipInfo}
      <span>·</span>
      <span>{activeClipInfo.name}</span>
    {/if}
  </div>

  <!-- 8-way compass selector (bottom-right) -->
  {#if channel !== 'atlas'}
    <div class="compass-card" role="group" aria-label="Sprite direction compass">
      <div class="compass-grid">
        {#each COMPASS_CELLS as cell}
          {#if cell.isCenter}
            <button
              type="button"
              class="compass-btn compass-center"
              title="Reset torch light"
              onclick={() => selectDirection('center')}
            >
              {cell.label}
            </button>
          {:else}
            {@const enabled = availableDirs.has(cell.dir)}
            <button
              type="button"
              class="compass-btn mono"
              class:is-active={activeDir.toLowerCase() === cell.dir}
              disabled={!enabled}
              onclick={() => selectDirection(cell.dir)}
            >
              {cell.label}
            </button>
          {/if}
        {/each}
      </div>
    </div>
  {/if}

  <!-- Animation transport bar (bottom-center) -->
  {#if channel !== 'atlas'}
    <div class="px-transport">
      {#if uniqueClips.length > 0}
        <div class="clip-pills" role="group" aria-label="Animation clip">
          {#each uniqueClips as clipName}
            <button
              type="button"
              class="clip-pill"
              class:is-active={activeClipInfo?.clip === clipName}
              onclick={() => selectClip(clipName)}
            >
              {clipName}
            </button>
          {/each}
        </div>
      {/if}

      <div class="transport-controls">
        <button
          type="button"
          class="t-btn"
          disabled={totalFrames <= 1}
          title="Previous frame"
          aria-label="Previous frame"
          onclick={() => stepFrame(-1)}
        >
          <Icon name="step-back" size={11} />
        </button>

        <button
          type="button"
          class="t-btn t-play"
          disabled={totalFrames <= 1}
          title={isPlaying ? 'Pause (Space)' : 'Play (Space)'}
          aria-label={isPlaying ? 'Pause animation' : 'Play animation'}
          onclick={() => (isPlaying = !isPlaying)}
        >
          <Icon name={isPlaying ? 'pause' : 'play'} size={12} />
        </button>

        <button
          type="button"
          class="t-btn"
          disabled={totalFrames <= 1}
          title="Next frame"
          aria-label="Next frame"
          onclick={() => stepFrame(1)}
        >
          <Icon name="step-forward" size={11} />
        </button>

        <span class="mono t-readout">
          {((frameIdx % totalFrames) + totalFrames) % totalFrames + 1}/{totalFrames}
        </span>
        <span class="mono t-fps">{activeFps} fps</span>
      </div>
    </div>
  {/if}
</div>

<style>
  .pixel-stage {
    position: absolute;
    inset: 0;
    background-color: var(--bg-base);
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    z-index: 2;
  }

  .px-controls-row {
    position: absolute;
    top: 50px;
    left: 12px;
    right: 12px;
    z-index: 6;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 6px;
    pointer-events: none;
  }

  .px-controls-row > * {
    pointer-events: auto;
  }

  .px-right-tools {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px;
  }

  .toolbar-group {
    display: inline-flex;
    align-items: center;
    gap: 2px;
    padding: 3px;
    border-radius: var(--radius-control);
    background-color: rgb(22 24 27 / 0.9);
    backdrop-filter: blur(8px);
    border: 1px solid var(--border);
  }

  .tb-btn {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    height: 24px;
    padding: 0 8px;
    border-radius: 5px;
    color: var(--text-secondary);
    font-size: 11px;
    font-weight: 400;
    white-space: nowrap;
    transition: background-color var(--dur-fast) var(--ease-out), color var(--dur-fast) var(--ease-out), transform var(--dur-press) var(--ease-out);
  }

  .tb-btn:hover:not(:disabled):not(.is-active) {
    background-color: var(--bg-hover);
    color: var(--text-primary);
  }

  .tb-btn.is-active {
    background-color: var(--accent-soft);
    color: var(--text-primary);
    box-shadow: inset 0 0 0 1px var(--accent-border);
  }

  .tb-btn:active:not(:disabled) {
    transform: scale(0.96);
  }

  .sprite-center {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 10px;
    padding-top: 28px;
    padding-bottom: 24px;
  }

  .checker-bg {
    background-color: #16181c;
    background-image:
      linear-gradient(45deg, #1d2026 25%, transparent 25%),
      linear-gradient(-45deg, #1d2026 25%, transparent 25%),
      linear-gradient(45deg, transparent 75%, #1d2026 75%),
      linear-gradient(-45deg, transparent 75%, #1d2026 75%);
    background-size: 16px 16px;
    background-position: 0 0, 0 8px, 8px -8px, -8px 0;
  }

  .sprite-frame {
    position: relative;
    border-radius: var(--radius-control);
    overflow: visible;
    flex-shrink: 0;
    box-shadow: 0 12px 40px oklch(0 0 0 / 0.45);
  }

  .pixel-canvas {
    width: 100%;
    height: 100%;
    display: block;
    border-radius: var(--radius-control);
    image-rendering: pixelated;
    image-rendering: crisp-edges;
  }

  .pixel-grid {
    position: absolute;
    inset: 0;
    pointer-events: none;
    border-radius: var(--radius-control);
    background-image:
      linear-gradient(to right, oklch(1 0 0 / 0.08) 1px, transparent 1px),
      linear-gradient(to bottom, oklch(1 0 0 / 0.08) 1px, transparent 1px);
  }

  .pivot-x {
    position: absolute;
    top: 0;
    bottom: 0;
    width: 1px;
    background-color: rgb(73 179 196 / 0.55);
    pointer-events: none;
  }

  .pivot-y {
    position: absolute;
    left: 0;
    right: 0;
    height: 1px;
    background-color: rgb(73 179 196 / 0.55);
    pointer-events: none;
  }

  .pivot-dot {
    position: absolute;
    width: 7px;
    height: 7px;
    border-radius: 999px;
    border: 1.5px solid var(--collider);
    background-color: var(--bg-base);
    transform: translate(-50%, -50%);
    pointer-events: none;
  }

  .torch-marker {
    position: absolute;
    width: 12px;
    height: 12px;
    border-radius: 999px;
    border: 1.5px solid rgb(255 220 168 / 0.9);
    background-color: rgb(255 220 168 / 0.28);
    box-shadow: 0 0 14px rgb(255 204 128 / 0.55);
    transform: translate(-50%, -50%);
    pointer-events: none;
  }

  .torch-marker.is-hover {
    width: 14px;
    height: 14px;
  }

  .torch-hint {
    font-size: 11px;
    color: var(--text-muted);
    pointer-events: none;
  }

  .atlas-scroll {
    width: 100%;
    height: 100%;
    overflow: auto;
    display: flex;
    align-items: flex-start;
    justify-content: center;
    padding: 96px 24px 48px;
  }

  .atlas-frame {
    position: relative;
    border-radius: var(--radius-control);
    flex-shrink: 0;
  }

  .atlas-cell-grid {
    position: absolute;
    inset: 0;
    pointer-events: none;
    border-radius: var(--radius-control);
    background-image:
      linear-gradient(to right, rgb(71 140 191 / 0.35) 1px, transparent 1px),
      linear-gradient(to bottom, rgb(71 140 191 / 0.35) 1px, transparent 1px);
  }

  .px-status {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 10px 14px;
    border-radius: var(--radius-control);
    background-color: var(--bg-raised);
    border: 1px solid var(--border);
    color: var(--text-secondary);
    font-size: 12px;
  }

  .px-status.is-err {
    border-color: rgb(201 104 104 / 0.4);
    color: #e49797;
  }

  .px-meta {
    position: absolute;
    bottom: 12px;
    left: 12px;
    z-index: 5;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 11px;
    color: var(--text-muted);
    pointer-events: none;
  }

  .compass-card {
    position: absolute;
    right: 12px;
    bottom: 12px;
    z-index: 6;
    padding: 4px;
    border-radius: var(--radius-panel);
    background-color: rgb(22 24 27 / 0.92);
    backdrop-filter: blur(8px);
    border: 1px solid var(--border);
  }

  .compass-grid {
    display: grid;
    grid-template-columns: repeat(3, 28px);
    grid-template-rows: repeat(3, 24px);
    gap: 2px;
  }

  .compass-btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    border-radius: var(--radius-sm);
    font-size: 10px;
    color: var(--text-secondary);
    background-color: var(--bg-base);
    border: 1px solid transparent;
    transition: background-color var(--dur-fast) var(--ease-out), color var(--dur-fast) var(--ease-out), border-color var(--dur-fast) var(--ease-out), transform var(--dur-press) var(--ease-out);
  }

  .compass-btn:hover:not(:disabled):not(.is-active) {
    background-color: var(--bg-hover);
    color: var(--text-primary);
  }

  .compass-btn.is-active {
    background-color: var(--accent-soft);
    border-color: var(--accent-border);
    color: var(--text-primary);
  }

  .compass-btn:active:not(:disabled) {
    transform: scale(0.94);
  }

  .compass-btn:disabled {
    opacity: 0.25;
  }

  .compass-center {
    color: var(--text-muted);
    font-size: 14px;
    background-color: transparent;
  }

  .px-transport {
    position: absolute;
    bottom: 12px;
    left: 50%;
    transform: translateX(-50%);
    z-index: 6;
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 4px 10px 4px 4px;
    border-radius: var(--radius-control);
    background-color: rgb(22 24 27 / 0.92);
    backdrop-filter: blur(8px);
    border: 1px solid var(--border);
    max-width: calc(100% - 220px);
    overflow-x: auto;
  }

  .clip-pills {
    display: inline-flex;
    align-items: center;
    gap: 2px;
    padding: 2px;
    border-radius: 6px;
    background-color: var(--bg-base);
    border: 1px solid var(--border);
  }

  .clip-pill {
    height: 22px;
    padding: 0 8px;
    border-radius: 4px;
    font-size: 11px;
    color: var(--text-secondary);
    white-space: nowrap;
    transition: background-color var(--dur-fast) var(--ease-out), color var(--dur-fast) var(--ease-out);
  }

  .clip-pill:hover:not(.is-active) {
    color: var(--text-primary);
    background-color: var(--bg-hover);
  }

  .clip-pill.is-active {
    background-color: var(--bg-hover);
    color: var(--text-primary);
    font-weight: 500;
  }

  .transport-controls {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    flex-shrink: 0;
  }

  .t-btn {
    width: 24px;
    height: 24px;
    border-radius: 5px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: var(--text-secondary);
    background-color: var(--bg-raised);
    border: 1px solid var(--border);
    transition: background-color var(--dur-fast) var(--ease-out), color var(--dur-fast) var(--ease-out), transform var(--dur-press) var(--ease-out);
  }

  .t-btn:hover:not(:disabled) {
    background-color: var(--bg-hover);
    color: var(--text-primary);
  }

  .t-btn:active:not(:disabled) {
    transform: scale(0.94);
  }

  .t-play {
    color: var(--text-primary);
  }

  .t-readout {
    font-size: 11px;
    color: var(--text-primary);
    min-width: 28px;
    text-align: center;
    margin-left: 4px;
  }

  .t-fps {
    font-size: 11px;
    color: var(--text-muted);
    white-space: nowrap;
  }

  @media (max-width: 1260px) {
    .px-meta {
      display: none;
    }
    .px-transport {
      left: 12px;
      transform: none;
      max-width: calc(100% - 130px);
    }
  }
</style>
