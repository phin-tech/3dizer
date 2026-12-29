<script lang="ts">
  import * as THREE from 'three';
  import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
  import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
  import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
  import type { JobSummary, LandmarksPayload, ShadingMode, ViewportVariant } from '../lib/types';
  import { formatTimecode } from '../lib/format';
  import Icon from './Icon.svelte';
  import PixelPreview2D from './PixelPreview2D.svelte';

  const VARIANT_ITEMS: Array<{ key: ViewportVariant; label: string; isImage?: boolean }> = [
    { key: 'final_glb', label: 'Final Godot GLB' },
    { key: 'rigged_glb', label: 'Rigged' },
    { key: 'low_glb', label: 'Game low-poly' },
    { key: 'high_glb', label: 'Raw high-poly' },
    { key: 'preview', label: '2x2 sheet', isImage: true },
    { key: 'rgba', label: 'Cutout RGBA', isImage: true },
    { key: 'pixel_2d', label: '2D pixel', isImage: true },
  ];

  const SHADING_ITEMS: Array<{ key: ShadingMode; label: string }> = [
    { key: 'pbr', label: 'PBR' },
    { key: 'basecolor', label: 'Base color' },
    { key: 'normal', label: 'Normal' },
    { key: 'ao', label: 'AO' },
    { key: 'roughness', label: 'Roughness' },
    { key: 'metallic', label: 'Metallic' },
    { key: 'clay', label: 'Clay' },
  ];

  let {
    job,
    landmarks,
    showLandmarks,
    activeLandmarkBone,
    pixelSwitchSignal = 0,
  }: {
    job: JobSummary | null;
    landmarks: LandmarksPayload | null;
    showLandmarks: boolean;
    activeLandmarkBone: string | null;
    pixelSwitchSignal?: number;
  } = $props();

  let containerEl: HTMLDivElement | undefined = $state();
  let variant = $state<ViewportVariant>('final_glb');
  let shading = $state<ShadingMode>('pbr');
  let showWireframe = $state(false);
  let showSkeleton = $state(false);
  let showCollider = $state(false);

  // Model / loading state
  let loading = $state(false);
  let loadError = $state<string | null>(null);
  let hasSkeleton = $state(false);
  let hasColliders = $state(false);

  // Animation state
  let clipNames = $state<string[]>([]);
  let activeClipIdx = $state(0);
  let isPlaying = $state(true);
  let animSpeed = $state(1);
  let animTime = $state(0);
  let animDuration = $state(0);

  // Track which job/url we last loaded to avoid duplicate fetches.
  let lastJobId = $state<string | null>(null);
  let lastPixelSwitchSignal = 0;
  let loadedUrl = $state<string | null>(null);

  // Non-reactive Three.js scene references
  let scene: THREE.Scene | null = null;
  let camera: THREE.PerspectiveCamera | null = null;
  let renderer: THREE.WebGLRenderer | null = null;
  let controls: OrbitControls | null = null;
  let pmremGenerator: THREE.PMREMGenerator | null = null;
  let envRT: THREE.WebGLRenderTarget | null = null;
  let modelRoot: THREE.Group | null = null;
  let wireframeGroup: THREE.Group | null = null;
  let skeletonHelper: THREE.SkeletonHelper | null = null;
  let landmarksGroup: THREE.Group | null = null;
  let mixer: THREE.AnimationMixer | null = null;
  let currentAction: THREE.AnimationAction | null = null;
  let clips: THREE.AnimationClip[] = [];
  let visualMeshes: THREE.Mesh[] = [];
  let colliderMeshes: THREE.Mesh[] = [];
  let originalMaterials = new Map<THREE.Mesh, THREE.Material | THREE.Material[]>();
  let overrideMaterials: THREE.Material[] = [];
  let channelTextures = new Map<string, THREE.CanvasTexture>();
  let colliderOverlayMat: THREE.MeshBasicMaterial | null = null;
  let rafId = 0;
  let lastFrameTime = 0;
  let activeLoadToken = 0;
  let isScrubbing = false;
  let lastModelCenter = new THREE.Vector3(0, 0.85, 0);
  let lastModelRadius = 1.2;

  function urlForVariant(j: JobSummary | null, v: ViewportVariant): string | null {
    if (!j?.urls) return null;
    switch (v) {
      case 'final_glb':
        return j.urls.final_glb || null;
      case 'rigged_glb':
        return j.urls.rigged_glb || null;
      case 'low_glb':
        return j.urls.low_glb || null;
      case 'high_glb':
        return j.urls.high_glb || null;
      case 'preview':
        return j.urls.preview || null;
      case 'rgba':
        return j.urls.rgba || j.urls.input || null;
      case 'pixel_2d':
        return j.urls.pixel_diffuse && j.pixel ? j.urls.pixel_diffuse : null;
    }
  }

  function bestVariantForJob(j: JobSummary | null): ViewportVariant {
    if (!j) return 'final_glb';
    if (j.urls?.final_glb) return 'final_glb';
    if (j.urls?.rigged_glb) return 'rigged_glb';
    if (j.urls?.low_glb) return 'low_glb';
    if (j.urls?.high_glb) return 'high_glb';
    if (j.urls?.preview) return 'preview';
    if (j.urls?.rgba || j.urls?.input) return 'rgba';
    return 'final_glb';
  }

  const activeUrl = $derived(urlForVariant(job, variant));
  const isImageMode = $derived(
    variant === 'preview' || variant === 'rgba' || variant === 'pixel_2d',
  );

  function isColliderNodeName(name: string): boolean {
    const lower = name.toLowerCase();
    return lower.endsWith('-convcolonly') || lower.endsWith('-colonly');
  }

  function isUnderColliderNode(obj: THREE.Object3D): boolean {
    let curr: THREE.Object3D | null = obj;
    while (curr) {
      if (isColliderNodeName(curr.name)) return true;
      curr = curr.parent;
    }
    return false;
  }

  function disposeMaterial(mat: THREE.Material) {
    const record = mat as unknown as Record<string, unknown>;
    const texKeys = [
      'map',
      'normalMap',
      'roughnessMap',
      'metalnessMap',
      'aoMap',
      'emissiveMap',
      'bumpMap',
    ];
    for (const key of texKeys) {
      const val = record[key];
      if (val && val instanceof THREE.Texture) {
        val.dispose();
      }
    }
    mat.dispose();
  }

  function clearOverrideMaterials() {
    for (const mat of overrideMaterials) {
      mat.dispose();
    }
    overrideMaterials = [];
  }

  function clearChannelTextures() {
    for (const tex of channelTextures.values()) {
      tex.dispose();
    }
    channelTextures.clear();
  }

  function clearWireframeOverlay() {
    if (wireframeGroup && scene) {
      scene.remove(wireframeGroup);
      wireframeGroup.traverse((child) => {
        if (child instanceof THREE.Mesh || child instanceof THREE.LineSegments) {
          child.geometry.dispose();
          const mats = Array.isArray(child.material) ? child.material : [child.material];
          for (const m of mats) m.dispose();
        }
      });
      wireframeGroup = null;
    }
  }

  function clearCurrentModel() {
    if (mixer) {
      mixer.stopAllAction();
      mixer = null;
    }
    currentAction = null;
    clips = [];
    clipNames = [];
    activeClipIdx = 0;
    animTime = 0;
    animDuration = 0;

    if (skeletonHelper && scene) {
      scene.remove(skeletonHelper);
      skeletonHelper.geometry.dispose();
      (skeletonHelper.material as THREE.Material).dispose();
      skeletonHelper = null;
    }

    clearWireframeOverlay();
    clearOverrideMaterials();
    clearChannelTextures();

    if (modelRoot && scene) {
      scene.remove(modelRoot);
      const disposedGeoms = new Set<THREE.BufferGeometry>();
      const disposedMats = new Set<THREE.Material>();
      modelRoot.traverse((child) => {
        if (child instanceof THREE.Mesh) {
          if (child.geometry && !disposedGeoms.has(child.geometry)) {
            disposedGeoms.add(child.geometry);
            child.geometry.dispose();
          }
          const orig = originalMaterials.get(child) ?? child.material;
          const mats = Array.isArray(orig) ? orig : [orig];
          for (const m of mats) {
            if (m && !disposedMats.has(m)) {
              disposedMats.add(m);
              disposeMaterial(m);
            }
          }
        }
      });
      modelRoot = null;
    }

    visualMeshes = [];
    colliderMeshes = [];
    originalMaterials.clear();
    hasSkeleton = false;
    hasColliders = false;
  }

  function extractChannelTexture(
    source: THREE.Texture,
    channel: 'r' | 'g' | 'b',
  ): THREE.CanvasTexture | null {
    const img = source.image as HTMLImageElement | ImageBitmap | HTMLCanvasElement | undefined;
    if (!img) return null;
    const key = `${source.uuid}:${channel}`;
    const existing = channelTextures.get(key);
    if (existing) return existing;

    const w = Math.min(512, Number((img as HTMLImageElement).width || 512));
    const h = Math.min(512, Number((img as HTMLImageElement).height || 512));
    if (!w || !h) return null;

    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return null;
    try {
      ctx.drawImage(img as CanvasImageSource, 0, 0, w, h);
      const imageData = ctx.getImageData(0, 0, w, h);
      const d = imageData.data;
      const offset = channel === 'r' ? 0 : channel === 'g' ? 1 : 2;
      for (let i = 0; i < d.length; i += 4) {
        const v = d[i + offset];
        d[i] = v;
        d[i + 1] = v;
        d[i + 2] = v;
        d[i + 3] = 255;
      }
      ctx.putImageData(imageData, 0, 0);
    } catch {
      return null;
    }

    const out = new THREE.CanvasTexture(canvas);
    out.flipY = source.flipY;
    out.wrapS = source.wrapS;
    out.wrapT = source.wrapT;
    out.colorSpace = THREE.NoColorSpace;
    out.needsUpdate = true;
    channelTextures.set(key, out);
    return out;
  }

  function makeInspectionMaterial(orig: THREE.Material, mode: ShadingMode): THREE.Material {
    if (mode === 'pbr') return orig;
    const std = orig as THREE.MeshStandardMaterial;

    if (mode === 'clay') {
      const m = new THREE.MeshStandardMaterial({
        color: 0x9aa0aa,
        roughness: 0.72,
        metalness: 0.0,
        flatShading: false,
      });
      overrideMaterials.push(m);
      return m;
    }

    if (mode === 'normal') {
      const m = new THREE.MeshNormalMaterial({
        flatShading: false,
      });
      overrideMaterials.push(m);
      return m;
    }

    if (mode === 'basecolor') {
      const m = new THREE.MeshBasicMaterial({
        map: std.map ?? null,
        color: std.map ? 0xffffff : std.color?.clone() ?? 0x808080,
      });
      overrideMaterials.push(m);
      return m;
    }

    if (mode === 'ao') {
      const tex = std.aoMap || std.roughnessMap || std.metalnessMap || null;
      const ch = tex ? extractChannelTexture(tex, 'r') : null;
      const m = new THREE.MeshBasicMaterial({
        map: ch,
        color: ch ? 0xffffff : 0xffffff,
      });
      overrideMaterials.push(m);
      return m;
    }

    if (mode === 'roughness') {
      const tex = std.roughnessMap || std.metalnessMap || null;
      const ch = tex ? extractChannelTexture(tex, 'g') : null;
      const fallbackVal = Math.round((std.roughness ?? 0.5) * 255);
      const m = new THREE.MeshBasicMaterial({
        map: ch,
        color: ch ? 0xffffff : new THREE.Color().setRGB(fallbackVal / 255, fallbackVal / 255, fallbackVal / 255),
      });
      overrideMaterials.push(m);
      return m;
    }

    if (mode === 'metallic') {
      const tex = std.metalnessMap || std.roughnessMap || null;
      const ch = tex ? extractChannelTexture(tex, 'b') : null;
      const fallbackVal = Math.round((std.metalness ?? 0.0) * 255);
      const m = new THREE.MeshBasicMaterial({
        map: ch,
        color: ch ? 0xffffff : new THREE.Color().setRGB(fallbackVal / 255, fallbackVal / 255, fallbackVal / 255),
      });
      overrideMaterials.push(m);
      return m;
    }

    return orig;
  }

  function applyShadingAndWireframe() {
    if (!modelRoot) return;
    clearOverrideMaterials();

    for (const mesh of visualMeshes) {
      const orig = originalMaterials.get(mesh);
      if (!orig) continue;
      if (shading === 'pbr') {
        mesh.material = orig;
      } else if (Array.isArray(orig)) {
        mesh.material = orig.map((m) => makeInspectionMaterial(m, shading));
      } else {
        mesh.material = makeInspectionMaterial(orig, shading);
      }

      // Apply wireframe flag cleanly to non-overlay material copy when enabled.
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      for (const m of mats) {
        if ('wireframe' in m) {
          (m as THREE.MeshStandardMaterial).wireframe = false;
        }
      }
    }

    // Separate crisp wireframe overlay so PBR surface stays readable underneath!
    clearWireframeOverlay();
    if (showWireframe && scene) {
      const group = new THREE.Group();
      group.name = '__wireframe_overlay';
      const wireMat = new THREE.MeshBasicMaterial({
        color: 0xffffff,
        wireframe: true,
        transparent: true,
        opacity: 0.16,
        depthTest: true,
      });
      // For skinned meshes, keep wireframe attached to the same mesh transform/skeleton.
      for (const mesh of visualMeshes) {
        const clone = mesh.clone();
        clone.material = wireMat;
        clone.castShadow = false;
        clone.receiveShadow = false;
        clone.matrixAutoUpdate = false;
        clone.matrix.copy(mesh.matrixWorld);
        if (mesh instanceof THREE.SkinnedMesh) {
          clone.visible = false;
        }
        group.add(clone);
      }
      // Also enable subtle wireframe directly on SkinnedMesh materials when active so animations deform it.
      for (const mesh of visualMeshes) {
        if (mesh instanceof THREE.SkinnedMesh) {
          const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
          for (const m of mats) {
            if ('wireframe' in m) (m as THREE.MeshStandardMaterial).wireframe = true;
          }
        }
      }
      scene.add(group);
      wireframeGroup = group;
    }
  }

  function applyColliderVisibility() {
    for (const mesh of colliderMeshes) {
      mesh.visible = showCollider;
    }
  }

  function applySkeletonVisibility() {
    if (skeletonHelper) {
      skeletonHelper.visible = showSkeleton;
    }
  }

  function rebuildLandmarksOverlay() {
    if (!scene) return;
    if (landmarksGroup) {
      scene.remove(landmarksGroup);
      landmarksGroup.traverse((obj) => {
        if (obj instanceof THREE.Mesh || obj instanceof THREE.LineSegments) {
          obj.geometry.dispose();
          const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
          for (const m of mats) m.dispose();
        }
      });
      landmarksGroup = null;
    }

    if (!showLandmarks || !landmarks?.bones) return;

    const group = new THREE.Group();
    group.name = '__landmark_overlay';

    const sphereGeom = new THREE.SphereGeometry(0.022, 12, 12);
    const activeSphereGeom = new THREE.SphereGeometry(0.032, 16, 16);
    const baseMat = new THREE.MeshBasicMaterial({
      color: 0xededef,
      depthTest: false,
      transparent: true,
      opacity: 0.72,
    });
    const activeMat = new THREE.MeshBasicMaterial({
      color: 0x478cbf,
      depthTest: false,
    });
    const lineMat = new THREE.LineBasicMaterial({
      color: 0x9ca1aa,
      depthTest: false,
      transparent: true,
      opacity: 0.65,
    });
    const activeLineMat = new THREE.LineBasicMaterial({
      color: 0x478cbf,
      depthTest: false,
    });

    const toThree = (p: [number, number, number]) => new THREE.Vector3(p[0], p[2], -p[1]);

    for (const [name, bone] of Object.entries(landmarks.bones)) {
      const isActive = name === activeLandmarkBone;
      const head = toThree(bone.head);
      const tail = toThree(bone.tail);

      const sphere = new THREE.Mesh(
        isActive ? activeSphereGeom : sphereGeom,
        isActive ? activeMat : baseMat,
      );
      sphere.position.copy(head);
      sphere.renderOrder = isActive ? 999 : 990;
      group.add(sphere);

      const segGeom = new THREE.BufferGeometry().setFromPoints([head, tail]);
      const line = new THREE.LineSegments(segGeom, isActive ? activeLineMat : lineMat);
      line.renderOrder = isActive ? 998 : 989;
      group.add(line);
    }

    scene.add(group);
    landmarksGroup = group;
  }

  function resetCamera() {
    if (!camera || !controls) return;
    const dist = Math.max(1.6, lastModelRadius * 2.55);
    camera.position.set(dist * 0.62, lastModelCenter.y + dist * 0.36, dist * 0.85);
    controls.target.copy(lastModelCenter);
    controls.update();
  }

  function playClip(idx: number) {
    if (!mixer || !clips[idx]) return;
    activeClipIdx = idx;
    const clip = clips[idx];
    if (currentAction) {
      currentAction.stop();
    }
    const action = mixer.clipAction(clip);
    action.reset();
    action.setLoop(THREE.LoopRepeat, Infinity);
    action.play();
    action.paused = !isPlaying;
    currentAction = action;
    animDuration = clip.duration;
    animTime = 0;
  }

  function togglePlay() {
    if (!currentAction) return;
    isPlaying = !isPlaying;
    currentAction.paused = !isPlaying;
  }

  function handleScrub(ev: Event) {
    if (!currentAction || !mixer) return;
    const val = Number((ev.currentTarget as HTMLInputElement).value);
    animTime = val;
    currentAction.time = val;
    mixer.update(0);
  }

  async function loadGlb(url: string) {
    if (!scene || !camera || !controls) return;
    const token = ++activeLoadToken;
    loading = true;
    loadError = null;
    loadedUrl = url;

    clearCurrentModel();

    const loader = new GLTFLoader();
    try {
      const gltf = await loader.loadAsync(url);
      if (token !== activeLoadToken) {
        // Stale request: dispose immediately.
        gltf.scene.traverse((child) => {
          if (child instanceof THREE.Mesh) {
            child.geometry.dispose();
            const ms = Array.isArray(child.material) ? child.material : [child.material];
            for (const m of ms) disposeMaterial(m);
          }
        });
        return;
      }

      const root = gltf.scene;
      modelRoot = root;
      let foundSkeleton = false;

      if (!colliderOverlayMat) {
        colliderOverlayMat = new THREE.MeshBasicMaterial({
          color: 0x49b3c4,
          wireframe: true,
          transparent: true,
          opacity: 0.72,
          depthTest: true,
        });
      }

      root.traverse((obj) => {
        if (obj instanceof THREE.SkinnedMesh) {
          foundSkeleton = true;
        }
        if (obj instanceof THREE.Mesh) {
          if (isUnderColliderNode(obj)) {
            colliderMeshes.push(obj);
            originalMaterials.set(obj, obj.material);
            obj.material = colliderOverlayMat!;
            obj.visible = showCollider;
            obj.castShadow = false;
            obj.receiveShadow = false;
          } else {
            visualMeshes.push(obj);
            originalMaterials.set(obj, obj.material);
            obj.castShadow = true;
            obj.receiveShadow = true;
          }
        }
      });

      scene.add(root);
      root.updateMatrixWorld(true);

      // Compute bounding box from visual meshes only so colliders don't distort framing.
      const box = new THREE.Box3();
      if (visualMeshes.length > 0) {
        for (const m of visualMeshes) box.expandByObject(m);
      } else {
        box.setFromObject(root);
      }

      const sphere = new THREE.Sphere();
      if (!box.isEmpty()) {
        box.getBoundingSphere(sphere);
        lastModelCenter.copy(sphere.center);
        lastModelRadius = Math.max(0.3, sphere.radius);
      } else {
        lastModelCenter.set(0, 0.85, 0);
        lastModelRadius = 1.0;
      }

      resetCamera();

      hasSkeleton = foundSkeleton;
      hasColliders = colliderMeshes.length > 0;

      if (foundSkeleton) {
        const helper = new THREE.SkeletonHelper(root);
        helper.visible = showSkeleton;
        scene.add(helper);
        skeletonHelper = helper;
      }

      if (gltf.animations && gltf.animations.length > 0) {
        clips = gltf.animations;
        clipNames = clips.map((c, i) => c.name || `Clip ${i + 1}`);
        mixer = new THREE.AnimationMixer(root);
        isPlaying = true;
        playClip(0);
      }

      applyShadingAndWireframe();
      applyColliderVisibility();
      applySkeletonVisibility();
      rebuildLandmarksOverlay();
      loading = false;
    } catch (err) {
      if (token !== activeLoadToken) return;
      loading = false;
      loadError = err instanceof Error ? err.message : 'Failed to load GLB model';
    }
  }

  // Initialize Three.js renderer once container mounts.
  $effect(() => {
    if (!containerEl) return;

    const s = new THREE.Scene();
    s.background = new THREE.Color(0x111214);
    scene = s;

    const w = Math.max(1, containerEl.clientWidth);
    const h = Math.max(1, containerEl.clientHeight);

    const cam = new THREE.PerspectiveCamera(36, w / h, 0.02, 200);
    cam.position.set(1.8, 1.5, 2.5);
    camera = cam;

    const r = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    r.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    r.setSize(w, h);
    r.outputColorSpace = THREE.SRGBColorSpace;
    r.toneMapping = THREE.ACESFilmicToneMapping;
    r.toneMappingExposure = 1.0;
    r.shadowMap.enabled = true;
    r.shadowMap.type = THREE.PCFSoftShadowMap;
    containerEl.appendChild(r.domElement);
    renderer = r;

    // Offline studio environment via RoomEnvironment (zero network fetches!)
    const pmrem = new THREE.PMREMGenerator(r);
    const env = new RoomEnvironment();
    const rt = pmrem.fromScene(env, 0.04);
    env.dispose();
    s.environment = rt.texture;
    s.environmentIntensity = 0.85;
    pmremGenerator = pmrem;
    envRT = rt;

    // Soft studio key + fill lights + contact shadow floor
    const keyLight = new THREE.DirectionalLight(0xfffaf2, 1.5);
    keyLight.position.set(3.5, 5.5, 4.0);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(1024, 1024);
    keyLight.shadow.camera.near = 0.5;
    keyLight.shadow.camera.far = 20;
    const d = 3.2;
    keyLight.shadow.camera.left = -d;
    keyLight.shadow.camera.right = d;
    keyLight.shadow.camera.top = d;
    keyLight.shadow.camera.bottom = -d;
    keyLight.shadow.bias = -0.0005;
    s.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0xd4e2f2, 0.65);
    rimLight.position.set(-3.0, 2.8, -3.2);
    s.add(rimLight);

    // Subtle ground grid (y = 0) with 1m scale ticks
    const grid = new THREE.GridHelper(10, 10, 0x353942, 0x202329);
    (grid.material as THREE.Material).transparent = true;
    (grid.material as THREE.Material).opacity = 0.65;
    s.add(grid);

    // 1-meter center floor reference cross (+Z forward subtle steel-blue tick)
    const xAxisGeom = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(-0.5, 0.001, 0),
      new THREE.Vector3(0.5, 0.001, 0),
    ]);
    const zAxisGeom = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0.001, 0),
      new THREE.Vector3(0, 0.001, 1.0),
    ]);
    s.add(new THREE.LineSegments(xAxisGeom, new THREE.LineBasicMaterial({ color: 0x454a54 })));
    s.add(new THREE.LineSegments(zAxisGeom, new THREE.LineBasicMaterial({ color: 0x478cbf })));

    // Contact shadow plane
    const shadowPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(12, 12),
      new THREE.ShadowMaterial({ opacity: 0.32 }),
    );
    shadowPlane.rotation.x = -Math.PI / 2;
    shadowPlane.position.y = -0.001;
    shadowPlane.receiveShadow = true;
    s.add(shadowPlane);

    const ctrl = new OrbitControls(cam, r.domElement);
    ctrl.enableDamping = true;
    ctrl.dampingFactor = 0.08;
    ctrl.minDistance = 0.25;
    ctrl.maxDistance = 30;
    ctrl.target.set(0, 0.85, 0);
    ctrl.update();
    controls = ctrl;

    const ro = new ResizeObserver(() => {
      if (!containerEl || !renderer || !camera) return;
      const cw = Math.max(1, containerEl.clientWidth);
      const ch = Math.max(1, containerEl.clientHeight);
      camera.aspect = cw / ch;
      camera.updateProjectionMatrix();
      renderer.setSize(cw, ch);
    });
    ro.observe(containerEl);

    lastFrameTime = performance.now();
    const animate = (now: number) => {
      rafId = window.requestAnimationFrame(animate);
      const dt = Math.min(0.1, Math.max(0, (now - lastFrameTime) / 1000));
      lastFrameTime = now;

      if (mixer && currentAction && isPlaying && !isScrubbing) {
        mixer.update(dt * animSpeed);
        if (animDuration > 0) {
          animTime = currentAction.time % animDuration;
        }
      }

      ctrl.update();
      r.render(s, cam);
    };
    rafId = window.requestAnimationFrame(animate);

    return () => {
      window.cancelAnimationFrame(rafId);
      ro.disconnect();
      clearCurrentModel();
      if (landmarksGroup) {
        s.remove(landmarksGroup);
        landmarksGroup = null;
      }
      if (colliderOverlayMat) {
        colliderOverlayMat.dispose();
        colliderOverlayMat = null;
      }
      ctrl.dispose();
      rt.dispose();
      pmrem.dispose();
      r.dispose();
      if (r.domElement.parentNode === containerEl) {
        containerEl.removeChild(r.domElement);
      }
      scene = null;
      camera = null;
      renderer = null;
      controls = null;
      pmremGenerator = null;
      envRT = null;
    };
  });

  // Auto-select best variant when job changes.
  $effect(() => {
    const id = job?.run_id || null;
    if (id !== lastJobId) {
      lastJobId = id;
      variant = bestVariantForJob(job);
      loadedUrl = null;
    }
  });

  // Auto-switch to 2D pixel preview whenever a pixel render newly completes.
  $effect(() => {
    if (pixelSwitchSignal > lastPixelSwitchSignal) {
      lastPixelSwitchSignal = pixelSwitchSignal;
      if (job?.urls?.pixel_diffuse && job?.pixel) {
        variant = 'pixel_2d';
      }
    }
  });

  // Load GLB when activeUrl changes (and not an image mode).
  $effect(() => {
    if (!renderer || !scene) return;
    if (isImageMode || !activeUrl) {
      clearCurrentModel();
      loadedUrl = null;
      loading = false;
      loadError = null;
      return;
    }
    if (activeUrl !== loadedUrl) {
      void loadGlb(activeUrl);
    }
  });

  // Sync shading & wireframe toggles.
  $effect(() => {
    const _sh = shading;
    const _wf = showWireframe;
    applyShadingAndWireframe();
  });

  // Sync skeleton & collider toggles.
  $effect(() => {
    const _sk = showSkeleton;
    applySkeletonVisibility();
  });

  $effect(() => {
    const _col = showCollider;
    applyColliderVisibility();
  });

  // Sync joint landmark overlay spheres.
  $effect(() => {
    const _show = showLandmarks;
    const _lm = landmarks;
    const _bone = activeLandmarkBone;
    rebuildLandmarksOverlay();
  });

  // Keyboard shortcuts (`W`, `B`, `C`, `R`, `Space`) when not typing in inputs.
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

      const key = ev.key.toLowerCase();
      if (isImageMode) return;
      if (key === 'w') {
        ev.preventDefault();
        showWireframe = !showWireframe;
      } else if (key === 'b') {
        ev.preventDefault();
        showSkeleton = !showSkeleton;
      } else if (key === 'c') {
        ev.preventDefault();
        showCollider = !showCollider;
      } else if (key === 'r') {
        ev.preventDefault();
        resetCamera();
      } else if (ev.code === 'Space' && clipNames.length > 0) {
        ev.preventDefault();
        togglePlay();
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  });
</script>

<div class="viewport">
  <!-- WebGL mount container (kept mounted so context isn't destroyed when viewing 2D sheet) -->
  <div class="canvas-wrap" class:is-hidden={isImageMode} bind:this={containerEl}></div>

  <!-- 2D image modes (2x2 contact sheet / Cutout RGBA / 2D pixel torch preview) -->
  {#if variant === 'pixel_2d' && job?.urls?.pixel_diffuse && job?.pixel}
    <PixelPreview2D {job} />
  {:else if isImageMode && activeUrl}
    <div class="image-stage">
      <img src={activeUrl} alt={variant === 'preview' ? '2x2 preview contact sheet' : 'Cutout RGBA'} class="thumb-outline" />
    </div>
  {/if}

  <!-- Top-left model variant switcher -->
  <div class="vp-top-left" role="toolbar" aria-label="Model variant">
    <div class="toolbar-group">
      {#each VARIANT_ITEMS as item}
        {@const available = Boolean(urlForVariant(job, item.key))}
        <button
          type="button"
          class="tb-btn"
          class:is-active={variant === item.key}
          disabled={!available}
          onclick={() => (variant = item.key)}
        >
          {item.label}
        </button>
      {/each}
    </div>
  </div>

  <!-- Top-right shading & debug toolbar -->
  {#if !isImageMode && job}
    <div class="vp-top-right" role="toolbar" aria-label="Viewport shading and helpers">
      <select class="shading-select" aria-label="Shading mode" bind:value={shading}>
        {#each SHADING_ITEMS as s}
          <option value={s.key}>{s.label}</option>
        {/each}
      </select>

      <div class="toolbar-group">
        <button
          type="button"
          class="tb-btn tb-key-btn"
          class:is-active={showWireframe}
          title="Toggle wireframe overlay (W)"
          onclick={() => (showWireframe = !showWireframe)}
        >
          <span>Wire</span>
          <kbd>W</kbd>
        </button>

        <button
          type="button"
          class="tb-btn tb-key-btn"
          class:is-active={showSkeleton}
          disabled={!hasSkeleton}
          title="Toggle skeleton helper (B)"
          onclick={() => (showSkeleton = !showSkeleton)}
        >
          <span>Bones</span>
          <kbd>B</kbd>
        </button>

        <button
          type="button"
          class="tb-btn tb-key-btn"
          class:is-active={showCollider}
          disabled={!hasColliders}
          title="Toggle Godot collision mesh (C)"
          onclick={() => (showCollider = !showCollider)}
        >
          <span>Collider</span>
          <kbd>C</kbd>
        </button>

        <button
          type="button"
          class="tb-btn tb-key-btn"
          title="Reset camera (R)"
          onclick={resetCamera}
        >
          <Icon name="rotate-ccw" size={12} />
          <kbd>R</kbd>
        </button>
      </div>
    </div>
  {/if}

  <!-- Subtle bottom-left scale legend -->
  {#if !isImageMode && job && !loadError}
    <div class="vp-scale-note mono" aria-hidden="true">
      1 grid square = 1 m · +Z forward
    </div>
  {/if}

  <!-- Loading / Error / Empty overlays -->
  {#if !job}
    <div class="vp-overlay">
      <div class="empty-card">
        <Icon name="cube" size={24} />
        <h3>Ready to build Godot 4 assets</h3>
        <p>Drop a concept image in the left column or paste one with <kbd>⌘V</kbd> to queue a run.</p>
      </div>
    </div>
  {:else if !activeUrl}
    <div class="vp-overlay">
      <div class="empty-card">
        <Icon name={job.status === 'failed' ? 'alert' : 'layers'} size={22} />
        <h3>
          {#if job.status === 'running'}
            Generating {job.asset_name}
          {:else if job.status === 'queued'}
            Queued in workbench
          {:else if job.status === 'failed'}
            No mesh produced
          {:else}
            Variant not available
          {/if}
        </h3>
        <p>
          {#if job.status === 'running'}
            Stage outputs appear here automatically as each subprocess finishes.
          {:else if job.status === 'failed'}
            {job.error || 'Inspect the live log drawer below for stage details.'}
          {:else}
            Pick another variant above once the pipeline reaches that stage.
          {/if}
        </p>
      </div>
    </div>
  {:else if loading && !isImageMode}
    <div class="vp-overlay vp-loading">
      <span class="mono">Loading model…</span>
    </div>
  {:else if loadError && !isImageMode}
    <div class="vp-overlay">
      <div class="empty-card is-err">
        <Icon name="alert" size={20} />
        <h3>Could not load GLB</h3>
        <p>{loadError}</p>
      </div>
    </div>
  {/if}

  <!-- Animation transport bar (shown when loaded GLB contains animations) -->
  {#if !isImageMode && clipNames.length > 0}
    <div class="anim-bar">
      <button
        type="button"
        class="anim-play-btn"
        onclick={togglePlay}
        title={isPlaying ? 'Pause (Space)' : 'Play (Space)'}
        aria-label={isPlaying ? 'Pause animation' : 'Play animation'}
      >
        <Icon name={isPlaying ? 'pause' : 'play'} size={13} />
      </button>

      {#if clipNames.length > 1}
        <select
          class="anim-select mono"
          aria-label="Animation clip"
          value={activeClipIdx}
          onchange={(ev) => playClip(Number((ev.currentTarget as HTMLSelectElement).value))}
        >
          {#each clipNames as name, idx}
            <option value={idx}>{name}</option>
          {/each}
        </select>
      {:else}
        <span class="mono anim-clip-name">{clipNames[0]}</span>
      {/if}

      <input
        type="range"
        class="anim-scrub"
        min="0"
        max={animDuration || 1}
        step="0.01"
        value={animTime}
        aria-label="Animation timeline"
        onpointerdown={() => (isScrubbing = true)}
        onpointerup={() => (isScrubbing = false)}
        oninput={handleScrub}
      />

      <span class="mono anim-time">
        {formatTimecode(animTime)} / {formatTimecode(animDuration)}
      </span>

      <div class="anim-speeds">
        {#each [0.25, 0.5, 1] as spd}
          <button
            type="button"
            class="spd-btn mono"
            class:is-active={animSpeed === spd}
            onclick={() => (animSpeed = spd)}
          >
            {spd}x
          </button>
        {/each}
      </div>

      <kbd>Space</kbd>
    </div>
  {/if}
</div>

<style>
  .viewport {
    position: relative;
    flex: 1;
    min-width: 0;
    min-height: 0;
    background-color: var(--bg-base);
    overflow: hidden;
  }

  .canvas-wrap {
    width: 100%;
    height: 100%;
  }

  .canvas-wrap.is-hidden {
    visibility: hidden;
    pointer-events: none;
  }

  .image-stage {
    position: absolute;
    inset: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 56px 24px 24px;
    background-color: var(--bg-base);
  }

  .image-stage img {
    max-width: 100%;
    max-height: 100%;
    object-fit: contain;
    border-radius: var(--radius-control);
    background-image:
      linear-gradient(45deg, #1b1d21 25%, transparent 25%),
      linear-gradient(-45deg, #1b1d21 25%, transparent 25%),
      linear-gradient(45deg, transparent 75%, #1b1d21 75%),
      linear-gradient(-45deg, transparent 75%, #1b1d21 75%);
    background-size: 16px 16px;
    background-position: 0 0, 0 8px, 8px -8px, -8px 0;
  }

  .vp-top-left {
    position: absolute;
    top: 12px;
    left: 12px;
    z-index: 5;
    max-width: calc(100% - 24px);
    overflow-x: auto;
  }

  .vp-top-right {
    position: absolute;
    top: 12px;
    right: 12px;
    z-index: 5;
    display: flex;
    align-items: center;
    gap: 6px;
  }

  .toolbar-group {
    display: inline-flex;
    align-items: center;
    gap: 2px;
    padding: 3px;
    border-radius: var(--radius-control);
    background-color: rgb(22 24 27 / 0.88);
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

  .tb-key-btn kbd {
    height: 15px;
    min-width: 15px;
    font-size: 10px;
    padding: 0 3px;
    background-color: var(--bg-base);
    border-color: var(--border);
  }

  .shading-select {
    height: 30px;
    padding: 0 8px;
    border-radius: var(--radius-control);
    background-color: rgb(22 24 27 / 0.88);
    backdrop-filter: blur(8px);
    border: 1px solid var(--border);
    color: var(--text-primary);
    font-size: 11px;
    cursor: pointer;
    transition: border-color var(--dur-fast) var(--ease-out);
  }

  .shading-select:hover {
    border-color: var(--border-strong);
  }

  .vp-scale-note {
    position: absolute;
    bottom: 12px;
    left: 12px;
    z-index: 4;
    font-size: 11px;
    color: var(--text-muted);
    pointer-events: none;
  }

  .vp-overlay {
    position: absolute;
    inset: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    pointer-events: none;
    z-index: 4;
  }

  .vp-loading {
    background-color: rgb(17 18 20 / 0.45);
    color: var(--text-secondary);
    font-size: 12px;
  }

  .empty-card {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 8px;
    max-width: 300px;
    padding: 20px 24px;
    border-radius: var(--radius-panel);
    background-color: rgb(22 24 27 / 0.9);
    border: 1px solid var(--border);
    text-align: center;
    color: var(--text-muted);
  }

  .empty-card.is-err {
    border-color: rgb(201 104 104 / 0.4);
    color: #e49797;
  }

  .empty-card h3 {
    font-size: 13px;
    font-weight: 500;
    color: var(--text-primary);
  }

  .empty-card p {
    font-size: 12px;
    color: var(--text-secondary);
  }

  .anim-bar {
    position: absolute;
    bottom: 12px;
    left: 50%;
    transform: translateX(-50%);
    z-index: 6;
    display: flex;
    align-items: center;
    gap: 8px;
    height: 36px;
    padding: 0 10px 0 6px;
    border-radius: var(--radius-control);
    background-color: rgb(22 24 27 / 0.92);
    backdrop-filter: blur(8px);
    border: 1px solid var(--border);
    max-width: calc(100% - 24px);
  }

  .anim-play-btn {
    width: 26px;
    height: 26px;
    border-radius: 5px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background-color: var(--bg-raised);
    border: 1px solid var(--border);
    color: var(--text-primary);
    flex-shrink: 0;
    transition: background-color var(--dur-fast) var(--ease-out), transform var(--dur-press) var(--ease-out);
  }

  .anim-play-btn:hover {
    background-color: var(--bg-hover);
  }

  .anim-play-btn:active {
    transform: scale(0.96);
  }

  .anim-clip-name {
    font-size: 11px;
    color: var(--text-secondary);
    white-space: nowrap;
  }

  .anim-select {
    height: 24px;
    padding: 0 6px;
    border-radius: 4px;
    background-color: var(--bg-base);
    border: 1px solid var(--border);
    color: var(--text-primary);
    font-size: 11px;
  }

  .anim-scrub {
    width: 140px;
    accent-color: var(--accent);
    cursor: pointer;
  }

  .anim-time {
    font-size: 11px;
    color: var(--text-secondary);
    white-space: nowrap;
    min-width: 82px;
    text-align: right;
  }

  .anim-speeds {
    display: inline-flex;
    align-items: center;
    gap: 2px;
    padding: 2px;
    border-radius: 5px;
    background-color: var(--bg-base);
    border: 1px solid var(--border);
  }

  .spd-btn {
    height: 20px;
    padding: 0 5px;
    border-radius: 3px;
    font-size: 10px;
    color: var(--text-muted);
    transition: background-color var(--dur-fast) var(--ease-out), color var(--dur-fast) var(--ease-out);
  }

  .spd-btn.is-active {
    background-color: var(--bg-hover);
    color: var(--text-primary);
  }

  @media (max-width: 1260px) {
    .vp-top-right {
      top: 52px;
      left: 12px;
      right: auto;
    }
    .vp-scale-note {
      display: none;
    }
  }
</style>
