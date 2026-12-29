# 3dizer — Local & Hybrid Image-to-Godot-3D Pipeline Design

`3dizer` is a script-first replacement for **Meshy** and **Tripo3D**, purpose-built for **Godot 4**. Given a single reference image, it outputs a **drop-in Godot 4 `.glb`** with clean low/mid-poly topology, a single packed UV0 atlas, ray-baked PBR textures (BaseColor, OpenGL `+Y` Normal, packed ORM), Godot collision/animation import suffixes, and optional skeletal rigging (`SkeletonProfileHumanoid` for bipeds or **UniRig** for arbitrary creatures/props).

It supports **both leading open-weights 3D PBR engines as first-class backends** — **Tencent `Hunyuan3D-2.1`** (`hunyuan3d-dit-v2-1` + `hunyuan3d-paintpbr-v2-1`, opted in for sharpest multi-view PBR textures) and **Microsoft `TRELLIS / TRELLIS.2`** (for structured-latent geometry & transparency), plus **`TripoSG`** for fast ~15s draft blockouts — across **three interchangeable compute targets** (`--compute mac | cuda | colab`):
1. **Apple M5 Mac (24 GB unified memory)** — 100% offline via MPS + Apple **MLX** (`Hunyuan3D-2.1-mlx` 3–5x faster UNet paint) + Metal Cycles.
2. **Local RTX 4070 Box (12 GB VRAM)** — fast local CUDA inference (native 10 GB `Hunyuan3D-DiT` shape -> sequential offloaded `PaintPBR`, 12 GB `TRELLIS`, and 4-second native CUDA **UniRig**), directly or over LAN SSH.
3. **Google Colab with Google AI Ultra (`google-colab-cli`)** — headless CLI dispatch to **L4 (24 GB)**, **A100 (40/80 GB)**, or **H100 (80 GB)** using your ~2,000 monthly AI Ultra compute units for full, uncompressed **`Hunyuan3D-2.1`** / **`TRELLIS.2 (4B)`** + **`UniRig`** runs, plus an interactive fallback `.ipynb` notebook.

---

## 1. Goals & Non-Goals

### Goals
- **One command from inside any Godot project**:
  ```bash
  3dize ./art/goblin.png -o ./res/characters/goblin.glb --rig humanoid
  ```
- **Zero-fixup Godot 4 `.glb` import**:
  - `+Y` up, `+Z` model-front (`Vector3.MODEL_FRONT`), bottom-center origin `(0, 0, 0)`, `1 unit = 1 meter`.
  - Single `StandardMaterial3D`-compatible glTF PBR material using **3 textures total**: `basecolor.png` (sRGB), `normal.png` (OpenGL `+Y`), and `orm.png` (`R=Occlusion`, `G=Roughness`, `B=Metallic` wired to both `occlusionTexture` and `metallicRoughnessTexture`).
  - Verbatim **`SkeletonProfileHumanoid`** PascalCase bone names & T-pose rest axes so Godot 4's BoneMap **Auto-Map hits 100% green** with zero manual bone clicking.
  - Native Godot 4 node-name suffixes (`-convcolonly`, `-colonly`, `-loop`) baked straight into the `.glb` scene tree.
- **Hybrid compute routing**: Keep fast geometry/Blender stages local on the M5 Mac while optionally routing heavy CUDA stages (Stage 2 3D generation & Stage 4 `UniRig`) to your **RTX 4070** or **Colab L4/A100**.
- **Script-first & resumable**: Five standalone stage scripts reading/writing deterministic files in a run directory so changing polycount, collision type, or rig mode never re-runs 3D AI generation.

### Non-Goals (for v1)
- No persistent web app, Postgres DB, or React UI — just CLI scripts, an optional Colab worker notebook, and a 2x2 PNG contact-sheet preview.
- No text-to-image generation inside `3dizer` (bring your own concept image).
- No ARKit 52 facial blendshapes or cloth/jiggle physics bones in v1.

---

## 2. Compute Targets & Hardware Budget Matrix

You have three distinct hardware tiers. Rather than forcing every stage onto one machine, `3dizer` runs **lightweight prep and Blender Metal Cycles baking locally on the Mac** and dispatches **Stage 2 (High-Poly AI Gen)** and **Stage 4 (AI Rigging)** to whichever compute target you pick:

| Hardware Tier | Memory | Stage 2 (Image -> High-Poly PBR) | Stage 3 (Retopo + UV + Bake) | Stage 4 (Optional Rigging) | Best When |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`mac`**<br/>Apple M5 | 24 GB Unified | **`hunyuan`** (`DiT` MPS -> process exit -> `PaintPBR` **MLX**, ~3–6 min), **`trellis-mac`** (~3–5 min), or **`triposg`** (~15s draft) | Local Headless Blender (**Metal Cycles**, ~15–30s) | Tier A: Blender `SkeletonProfileHumanoid` / Quadruped heatmap rigger (~5s) | 100% offline, zero compute-unit burn, 4070 powered off |
| **`cuda`**<br/>RTX 4070 | 12 GB VRAM | **`hunyuan`** (`DiT` fits natively in ~10 GB -> process exit -> `PaintPBR` with `mmgp`/CPU offload, ~60–90s) or **`trellis`** (1.2B offload, ~45–75s) | Local M5 Blender (or 4070 OptiX Cycles if run on host) | **Native CUDA `UniRig`** (~4s, uses ~8–9 GB VRAM!) | Free, fast local CUDA PBR generation + arbitrary creature rigging |
| **`colab`**<br/>Google AI Ultra | **L4 (24 GB)**<br/>**A100 (40/80 GB)**<br/>**H100 (80 GB)** | **Full `Hunyuan3D-2.1`** (`DiT` 10 GB -> free -> `PaintPBR` 21 GB fits natively on 24 GB L4!) or **`TRELLIS.2 (4B)`** (~25–45s) | Local M5 Blender Metal Cycles | **Native CUDA `UniRig`** (~3s in same session) | Uncompressed hero-quality 2K/4K PBR + 4B geometry at cloud speed |
| **`modal`**<br/>Modal Serverless | **L4 (24 GB)**<br/>**L40S (48 GB)**<br/>**A100 / H100 (80 GB)** | **Pre-baked CUDA 12.4 image** (`Hunyuan3D-2.1`, `TRELLIS.2`, `TripoSG`) + persistent `3dizer-weights` Volume | Local M5 Blender Metal Cycles | **Native CUDA `UniRig`** (~3s) | Zero-idle serverless billing ($30/mo free tier), zero cold-start wheel compile |
| **`runpod`**<br/>RunPod Serverless | Configurable Endpoint GPU | **RunPod Serverless v2** (`deploy/runpod/`) with `/runpod-volume/3dizer-cache` Network Volume | Local M5 Blender Metal Cycles | **Native CUDA `UniRig`** (~3s) | Pure HTTP REST dispatch (`urllib.request`) to custom RunPod endpoints |

### Important Hardware Engineering Notes

1. **Why Splitting `Hunyuan3D-2.1` into Subprocesses (`2a` Shape -> `2b` Paint) Unlocks Every Tier**:
   - Upstream `tencent/Hunyuan3D-2.1` uses **~29 GB VRAM** only if you keep `hunyuan3d-dit-v2-1` (~10 GB, 3.3B MoE shape DiT) and `hunyuan3d-paintpbr-v2-1` (~21 GB, multi-view RomanTex/MaterialMVP PBR diffusion + `RealESRGAN_x4plus`) loaded at the same time.
   - Because `3dizer` runs **Stage 2a (Shape)** and **Stage 2b (PaintPBR)** as **separate sequential subprocesses**:
     - **Colab L4 (24 GB)**: `2a` uses 10 GB -> exits -> `2b` uses 21 GB -> **zero CPU offloading needed on a budget L4 GPU!**
     - **RTX 4070 (12 GB)**: `2a` (`hunyuan3d-dit-v2-1`, ~10 GB) runs **100% natively in VRAM at full Tensor-core speed**! Then `2a` exits, and only `2b` (`hunyuan3d-paintpbr-v2-1`) enables `mmgp` / sequential CPU block offloading to stay within 10–11 GB VRAM.
     - **Apple M5 (24 GB)**: `2a` runs on PyTorch MPS (~10–12 GB) -> exits -> `2b` runs via **Apple MLX (`Hunyuan3D-2.1-mlx`)** + Metal rasterizer (3–5x faster UNet texture synthesis than PyTorch MPS fallback, staying under ~18–20 GB unified memory).
   - **Bonus — Mix & Match Geometry + Painter**: Because `2a` outputs an untextured `shape_raw.glb` and `2b` paints any mesh given `rgba.png`, `3dize` also supports `--backend trellis --painter hunyuan` if you ever want TRELLIS's geometry with Hunyuan3D-2.1's multi-view PBR texture painter!

2. **RTX 4070 (12 GB VRAM) Sweet Spot for `UniRig`**:
   - **UniRig** requires `>8 GB` CUDA VRAM with `spconv`/`torch_scatter` — your 4070 runs it natively at full speed in ~4 seconds after Stage 2 exits. Even if you generate meshes on Mac M5 or Colab, the 4070 can act as a zero-cost local creature rigger (`--rig-compute cuda`).

3. **Google AI Ultra + Official `google-colab-cli` Integration**:
   - Google AI Ultra includes **~2,000 Colab compute units/month**, background execution, and priority access to **L4 (24 GB)**, **A100 (40/80 GB)**, and **H100 (80 GB)**.
   - Google's official CLI (`uv tool install google-colab-cli`, binary `colab`) lets `3dizer` drive Colab headlessly from your Mac terminal — **no browser required**:
     - **Default GPU choice (`--colab-gpu L4`)**: An **L4 has 24 GB of Ada Lovelace VRAM**, which fits `Hunyuan3D-2.1` (10 GB DiT -> free -> 21 GB PaintPBR), `TRELLIS.2 (4B)`, and `UniRig` natively without CPU offload at a fraction of the hourly compute-unit burn rate of an A100/H100. Pass `--colab-gpu A100` when you want maximum throughput for batches.
     - **Google Drive Weight Cache (`colab drivemount`)**: Model checkpoints (`tencent/Hunyuan3D-2.1` + `RealESRGAN_x4plus.pth`, `TRELLIS.2-4B`, `DINOv3`, `UniRig`) are stored once under `/content/drive/MyDrive/3dizer-cache/hf` (`HF_HOME`), avoiding a 20+ GB download when spinning up new Colab VMs.
     - **Compute-Unit Guardrails (No Leaked Sessions)**:
       - *One-shot mode (default)*: Uses `colab run --gpu L4` (or `try / finally: colab stop -s 3dizer-ephemeral`) so the VM is guaranteed to terminate the second `high.glb` / `rigged.glb` downloads.
       - *Batch session mode*: `3dize colab up --gpu L4` starts a named warm session (`3dizer-warm`) so generating 10 props in a row skips VM boot & model load; `3dize colab down` stops it (and Colab's idle timeout backs it up).
     - **Browser Fallback (`notebooks/3dizer_colab.ipynb`)**: Shipped in-repo so you can also open it directly in the Colab web UI, drop images into a Google Drive `3dizer/inbox/` folder, and get finished `.glb` files synced back to `3dizer/outbox/`.

---

## 3. End-to-End Pipeline Architecture

Every stage is an **isolated OS subprocess** writing deterministic files to a run folder. On the 24 GB M5 Mac and 12 GB RTX 4070 alike, process exit between stages guarantees 100% of GPU/unified memory is freed before the next stage starts.

```mermaid
flowchart LR
    IMG["Input Image<br/>(.png / .jpg / .webp)"] --> S1["01_prep_image.py<br/>(Local Mac)<br/>BiRefNet/RMBG + 85% Pad"]
    S1 -->|"rgba.png"| S2["02_generate_highpoly.py<br/>(mac MPS/MLX | 4070 SSH | Colab L4/A100)<br/>Hunyuan3D-2.1 / TRELLIS / TripoSG"]
    S2 -->|"high.glb<br/>(200k tris + PBR)"| S3["03_retopo_bake.py<br/>(Local Mac Headless Blender Metal)<br/>QuadriFlow/Decimate + UV0 + Cycles ORM Bake"]
    S3 -->|"low.glb"| D{"--rig ?"}
    D -->|"none"| S5["05_package.py<br/>(Local Mac)<br/>Godot Suffixes + Lint + 2x2 Preview"]
    D -->|"humanoid / quadruped / auto"| S4["04_rig.py<br/>Tier A: Local Blender Godot Humanoid<br/>Tier B: 4070 / Colab CUDA UniRig"]
    S4 -->|"rigged.glb"| S5
    S5 --> OUT["Godot 4 Ready .glb<br/>(+ preview.png + report.json)"]
```

### 3.1 `Mac -> Colab -> Mac` Hybrid Workflows

You never leave your Mac terminal or your Godot project directory. `3dizer` supports **three `Mac -> Colab` patterns**:

#### Pattern A: Seamless Ping-Pong (`3dize img.png -o asset.glb --compute colab --rig auto`)
Your M5 Mac acts as the orchestrator and local Blender Metal baker, using Colab purely as an on-demand CUDA coprocessor for heavy neural weights:

```mermaid
sequenceDiagram
    participant Godot as Mac (Godot Repo)
    participant Mac as Mac M5 (Prep + Blender Metal)
    participant Colab as Colab AI Ultra (L4 / A100)
    participant Drive as Google Drive (HF Weight Cache)

    Godot->>Mac: 3dize goblin.png -o res/goblin.glb --compute colab --rig auto
    Mac->>Mac: Stage 1: Cutout + 85% square pad -> rgba.png (~400 KB, <1s)
    Mac->>Colab: Upload rgba.png (via google-colab-cli or Drive queue)
    Colab->>Drive: Read cached Hunyuan3D-2.1 / TRELLIS.2 weights (0 download wait)
    Colab->>Colab: Stage 2: Shape DiT + PaintPBR -> high.glb (~25-40s)
    Colab-->>Mac: Download high.glb (~20 MB)
    Mac->>Mac: Stage 3: Headless Blender Metal QuadriFlow + UV0 + ORM Bake -> low.glb (~3 MB, ~20s)
    Mac->>Colab: Upload clean low.glb (~3 MB)
    Colab->>Colab: Stage 4: Native CUDA UniRig skeleton + skin weights (~3s)
    Colab-->>Mac: Download rigged.glb + auto-stop ephemeral VM (if not warm pool)
    Mac->>Mac: Stage 5: Clamp <=4 weights, Godot suffixes, lint + 2x2 preview.png
    Mac-->>Godot: Write res/goblin.glb ready for Godot 4 import
```

#### Pattern B: "Draft on Mac $\rightarrow$ Promote Winners to Colab" (Saves AI Ultra Units)
Iterate silhouettes and proportions **100% locally and free on your M5 Mac**, then push *only* the assets you like to Colab for heavy 2K/4K PBR painting and `UniRig` creature rigging:
```bash
# Step 1: Fast local silhouette & shape check on M5 Mac (~15-20s, 0 Colab units)
3dize ./art/boss_concept.png -o ./tmp/boss_draft.glb --compute mac --preset draft
# (Prints run ID: 20261229-boss_concept-4b19e2c1)

# Step 2: Looks good! Promote that exact Mac run to Colab L4 for full Hunyuan PBR + UniRig
3dize --resume 20261229-boss_concept-4b19e2c1 \
  --from gen \
  --compute colab --colab-gpu L4 \
  --preset hero \
  --rig auto \
  -o ./res/enemies/boss.glb
```
*(You can even generate `02a_shape` locally on Mac MPS, inspect the untextured mesh, and `--resume <id> --from paint --compute colab` so Colab only runs `hunyuan3d-paintpbr-v2-1` + `UniRig`!)*

#### Pattern C: Dual Mac $\leftrightarrow$ Colab Transports (`colab` CLI vs `colab-drive` Folder Queue)
To make sure `Mac -> Colab` works both fully headlessly and with an open browser notebook:
1. **`--compute colab` (Direct `google-colab-cli` transport, zero browser)**: Calls `colab new / upload / exec / download / stop` over WebSocket/REST directly from the Mac script.
2. **`--compute colab-drive` (Google Drive Sync Bridge, zero CLI OAuth setup)**: If you have `notebooks/3dizer_colab.ipynb` running in Chrome (with AI Ultra background execution) and Google Drive for Desktop mounted on macOS, the Mac script drops `{job.json, rgba.png}` into `<drive_dir>/3dizer/queue/<job-id>/`, waits for the Colab notebook loop to write `<drive_dir>/3dizer/done/<job-id>/high.glb`, and immediately resumes Stage 3 Blender baking on your Mac.

---

## 4. Godot 4 Output Contract

Every `.glb` produced by `3dizer` obeys Godot 4's native glTF importer conventions out of the box:

### 4.1 Transform, Scale & LODs
- **Axes & Facing**: `+Y` up, model front facing **`+Z`** (matches glTF 2.0 character forward and Godot's `SkeletonProfileHumanoid` rest facing).
- **Origin**: Bottom-center of bounding box at `(0, 0, 0)` so `CharacterBody3D` / `RigidBody3D` floor placement has zero vertical offset.
- **Scale**: `1.0 unit = 1.0 meter` (`--height 1.8` default for `--rig humanoid`, `--height 1.0` default for props).
- **LODs**: By default, `3dizer` outputs a single clean `LOD0` mesh because **Godot 4's `.glb` importer automatically generates meshoptimizer LODs at import time** without bloating file size. (`--lods` remains available if explicit discrete LOD meshes are ever wanted.)

### 4.2 Materials & glTF ORM Packing
- Single material per asset (`1 draw call`).
- Three embedded PNG textures (configurable `1024`, `2048` default, `4096`):
  1. `basecolor.png` (`sRGB`) -> `pbrMetallicRoughness.baseColorTexture`
  2. `normal.png` (`Non-Color`, **OpenGL `+Y`** tangent space, matching Godot 4!) -> `normalTexture`
  3. `orm.png` (`Non-Color`, **`R` = Ambient Occlusion, `G` = Roughness, `B` = Metallic**) -> shared by `occlusionTexture` and `pbrMetallicRoughness.metallicRoughnessTexture`. Godot 4 maps this directly into a single ORM texture in memory.

### 4.3 Physics Collision Suffixes (`--collision`)
Godot 4 automatically builds physics nodes during `.glb` import based on node name suffixes:
- `--collision none` *(default for rigged characters, which use a `CapsuleShape3D` on `CharacterBody3D` in Godot)*: visual mesh only.
- `--collision convex` *(recommended for dynamic/static props like crates, barrels, weapons, rocks)*: adds a simplified 32–64 hull-vertex sibling mesh named `<AssetName>-convcolonly`. On import, Godot strips the proxy mesh and creates an invisible `ConvexPolygonShape3D` collider.
- `--collision trimesh` *(for static architectural/environment pieces with doorways or hollows)*: adds a heavily decimated sibling mesh named `<AssetName>-colonly` (`ConcavePolygonShape3D`).

### 4.4 Rigging & `SkeletonProfileHumanoid` Auto-Map
When `--rig humanoid` is selected:
- **Exact Bone Naming**: Uses Godot 4's verbatim `SkeletonProfileHumanoid` PascalCase bone names:
  - Core: `Root`, `Hips`, `Spine`, `Chest`, `UpperChest`, `Neck`, `Head`
  - Arms: `LeftShoulder`, `LeftUpperArm`, `LeftLowerArm`, `LeftHand` (and `Right*`)
  - Legs: `LeftUpperLeg`, `LeftLowerLeg`, `LeftFoot`, `LeftToes` (and `Right*`)
  - Optional fingers (`--fingers`, off by default on 5k-quad meshes where mittens deform cleaner): `LeftThumbMetacarpal`, `LeftThumbProximal`, `LeftThumbDistal`, `LeftIndexProximal`...
- **T-Pose Normalization**: Even if the generated 3D character is in an A-pose (arms at ~45°), Stage 4 fits joints to the actual A-pose geometry, weights the mesh, and optionally normalizes rest pose / bone axes to T-pose orientation so retargeted Mixamo / KayKit / Quaternius animation libraries in Godot play without shoulder skew.
- **GPU Skinning Invariants**: Strictly `<= 4` bone weights per vertex, sum normalized to `1.0`, single `Skeleton3D` root, zero Blender IK/control helper bones exported.
- **Test Animation Suffix**: When `--test-anim` is passed, embeds a 2-second procedural deformation check clip named `rig_test-loop` (the `-loop` suffix tells Godot 4 to enable animation looping automatically).

---

## 5. Code vs. Data Boundary & Path Resolution

`3dizer` strictly separates versioned code from per-machine weights, virtual environments, remote transport config, and job caches so `git clean -xfd` never wipes model weights or runs, and `3dize` works via a `PATH` symlink from inside any Godot project folder.

### Classification

| Artifact | Classification | Location |
| :--- | :--- | :--- |
| CLI entrypoints (`bin/3dize`, `bin/3dizer-home`) | **Code** | In-repo (`bin/`), symlinked into `~/.local/bin/` |
| Stage scripts, Blender scripts, remote drivers | **Code** | In-repo (`scripts/`, `lib/`) |
| Colab fallback notebook (`3dizer_colab.ipynb`) | **Code** | In-repo (`notebooks/`) |
| Quality presets (`draft`, `mobile`, `indie`, `hero`) | **Code** | In-repo (`presets/*.toml`) |
| Godot `SkeletonProfileHumanoid` & Quadruped rig specs | **Code** | In-repo (`assets/rigs/*.json`) |
| User config (4070 SSH host, default compute, Colab GPU) | **Data (Config)** | `${XDG_CONFIG_HOME:-~/.config}/3dizer/config.toml` |
| Isolated `uv` virtualenvs (`env-core`, `env-hunyuan`, `env-trellis`, `env-unirig`) | **Data (Runtime)** | `<DATA_DIR>/envs/` |
| Model weights & MPS/CUDA vendor checkouts | **Data (Runtime)** | `<DATA_DIR>/models/` (respects `$HF_HOME`) |
| Job workspaces, stage caches, logs (`runs/<job-id>/`) | **Data (Runtime)** | `<DATA_DIR>/runs/` |
| Final exported `.glb` | **Caller Output** | `-o / --out` path (e.g. `./res/props/crate.glb` in caller's `PWD`) |

### Store Resolver Precedence (`bin/3dizer-home` & `lib/paths.py`)
Every entry point resolves `<DATA_DIR>` via one shared precedence chain (auto-creating the default) and resolves sibling repo files via `Path(__file__).resolve().parent` (following symlinks):
1. `$THREEDIZER_HOME` environment variable (explicit override; also used for isolated test runs)
2. `data_dir` in `${XDG_CONFIG_HOME:-~/.config}/3dizer/config.toml`
3. `${XDG_DATA_HOME:-~/.local/share}/3dizer` (default)

### Sample `~/.config/3dizer/config.toml`
```toml
default_preset = "indie"
default_backend = "hunyuan"       # hunyuan (Hunyuan3D-2.1 opted in) | trellis | triposg
default_compute = "auto"          # auto: uses 4070 if reachable, else mac (colab when --compute colab)

[cuda_host]
ssh = "user@4070-box.local"       # Empty if running directly on the 4070 Linux/WSL machine
remote_bin = "~/.local/bin/3dize" # Same repo cloned on the 4070 box running --stage-only
vram_gb = 12

[colab]
gpu = "L4"                        # L4 (24GB, best value) | A100 | H100
transport = "cli"                 # "cli" (google-colab-cli) | "drive" (Google Drive folder queue)
drive_cache = "/content/drive/MyDrive/3dizer-cache"
local_drive_dir = ""              # Optional macOS Google Drive mount path for colab-drive mode
session_name = "3dizer-warm"

[modal]
app_name = "3dizer-worker"
gpu = "L40S"                      # L4 | L40S (default) | A100 | H100
endpoint_url = ""                 # Optional FastAPI endpoint URL (Mode A stdlib HTTPS)
auth_token = ""                   # Optional Bearer token for endpoint_url

[runpod]
endpoint_id = ""                  # RunPod Serverless v2 endpoint ID (or $RUNPOD_ENDPOINT_ID)
api_key = ""                      # RunPod API key (or $RUNPOD_API_KEY)
timeout_s = 600
```

### Repository Layout (Code)
```text
3dizer/
├── DESIGN.md
├── pyproject.toml
├── bin/
│   ├── 3dize                      # Main CLI orchestrator (symlink-safe)
│   └── 3dizer-home                # Prints resolved <DATA_DIR>
├── lib/
│   ├── paths.py                   # Symlink-safe repo root + <DATA_DIR> precedence resolver
│   ├── config.py                  # Loads XDG config.toml + CLI flag overrides
│   ├── manifest.py                # Stage input hashing, resume logic, timing telemetry
│   └── remote/
│       ├── ssh_cuda.py            # Rsync/SCP single-stage dispatch to 4070 host
│       ├── colab_cli.py           # Direct Mac->Colab via `google-colab-cli` (no browser)
│       ├── colab_drive.py         # Mac->Colab via Google Drive queue folder + worker notebook
│       ├── modal_cloud.py         # Modal serverless client (HTTPS endpoint or SDK via CLI/uvx)
│       └── runpod_serverless.py   # RunPod Serverless v2 REST client (pure stdlib)
├── deploy/
│   └── runpod/
│       ├── Dockerfile             # Pre-baked CUDA 12.4 RunPod Serverless worker image
│       └── handler.py             # RunPod Serverless handler (Hunyuan3D-2.1, TRELLIS.2, TripoSG, UniRig)
├── notebooks/
│   └── 3dizer_colab.ipynb         # Optional browser Colab notebook (Drive inbox/outbox + UI)
├── presets/
│   ├── draft.toml                 # TripoSG, 2k faces, 1024px (~20s total)
│   ├── mobile.toml                # Hunyuan3D-2.1 (or TRELLIS), 1.5k faces, 1024px ORM
│   ├── indie.toml                 # Hunyuan3D-2.1, 5k faces, 2048px ORM (default)
│   └── hero.toml                  # Hunyuan3D-2.1 / TRELLIS.2-4B, 15k faces, 4096px ORM
├── assets/
│   └── rigs/
│       ├── godot_humanoid.json    # Verbatim Godot 4 SkeletonProfileHumanoid hierarchy
│       └── quadruped.json         # Spine/4-leg/tail/neck/head hierarchy
└── scripts/
    ├── 00_bootstrap.py            # Installs uv envs + weights for mac, cuda-12gb, or colab
    ├── 01_prep_image.py           # BiRefNet/RMBG cutout, alpha defringe, 85% square pad
    ├── 02_generate_highpoly.py    # Local MPS, Local CUDA (12GB offload), or Remote SSH/Colab
    ├── 03_retopo_bake.py          # Headless Blender QuadriFlow/Decimate + UV0 + Cycles ORM bake
    ├── 04_rig.py                  # Tier A (Blender Godot Humanoid) or Tier B (UniRig CUDA/Colab)
    ├── 05_package.py              # Godot collision suffixes, mesh/rig linter, 2x2 preview.png
    ├── modal_worker.py            # Deployable Modal worker (`3dize modal deploy`)
    └── blender/
        ├── b_retopo_bake.py       # Runs inside Blender Python (`bpy`)
        ├── b_godot_rig.py         # Runs inside Blender Python (`bpy`)
        └── b_preview_sheet.py     # Renders 2x2 contact sheet (Front, 3/4, Back, Wire+Bones)
```

---

## 6. Stage-by-Stage Technical Details

### Stage 1: Image Preparation (`scripts/01_prep_image.py`)
Always runs locally (<1 second on M5):
1. **Cutout**: Extracts crisp foreground alpha with `RMBG-2.0` / `BiRefNet` (preserves existing alpha if already masked).
2. **Defringe & Pad**: Removes 1px background halo, centers tight foreground bbox in a 1:1 square at **85% frame fill** (prevents clipped sword tips/ears in 3D reconstruction).
3. **Humanoid Pose Check**: When `--rig humanoid` is active, warns early if limbs are heavily occluded or fused to the torso.

### Stage 2: High-Poly 3D + PBR Generation (`scripts/02_generate_highpoly.py`)
Takes `01_prep/rgba.png` (~500 KB) and produces canonicalized `02_highpoly/high.glb` (150k–300k tris + high-res PBR) using your opted-in **`hunyuan` (`tencent/Hunyuan3D-2.1`)** backend by default (switchable anytime via `--backend trellis` or `--backend triposg`):
- **Sub-stage split (`02a_shape` -> `02b_paint`)**:
  - `02a_shape`: Runs `hunyuan3d-dit-v2-1` (3.3B MoE shape DiT, ~10 GB) -> writes `02_highpoly/shape_raw.glb` and **exits process** so all 10 GB is reclaimed.
  - `02b_paint`: Runs `hunyuan3d-paintpbr-v2-1` (6–9 view multi-view PBR synthesis + `RealESRGAN_x4plus` upscaler) -> outputs `high.glb` with Albedo, Metallic-Roughness, and Normal maps.
- **Per-target execution**:
  - **On `--compute mac` (M5 24 GB)**: `02a` runs on PyTorch MPS; `02b` runs via **Apple MLX (`Hunyuan3D-2.1-mlx`)** + Metal rasterizer (or `trellis-mac` when `--backend trellis`).
  - **On `--compute cuda` (RTX 4070 12 GB)**: `02a` (~10 GB) runs natively on CUDA Tensor cores with zero offloading; `02b` runs with `mmgp` / sequential CPU offload so peak VRAM stays `<= 11 GB` (or `TRELLIS` 12 GB offload mode).
  - **On `--compute colab` (AI Ultra L4 24 GB / A100)**: `02a` (10 GB) -> free -> `02b` (21 GB) both fit **100% natively in an L4's 24 GB VRAM** with Google Drive `HF_HOME` caching.
- **Canonicalization**: Centers `X/Z = 0`, sets floor `min_y = 0.0`, scales height to `--height` meters, aligns front to `+Z`.

### Stage 3: Retopo, UV0 & Metal Cycles ORM Bake (`scripts/03_retopo_bake.py`)
Runs locally via `/opt/homebrew/bin/blender --background --python scripts/blender/b_retopo_bake.py` using **Apple M5 Metal GPU raytracing** (or OptiX on the 4070):
1. **Artifact Cleanup**: Deletes disconnected floaters `< 0.5%` main volume, welds micro-gaps, fixes normals.
2. **Mode-Aware Retopology**:
   - `--rig != none` (or `--topology quads`): Voxel pre-seal + **QuadriFlow** (`target_faces=5000` default) with optional X-symmetry for clean joint deformation.
   - `--rig none` (static props): Adaptive **Collapse + Planar Decimate** + Weighted Normals (preserves sharp weapon/crate silhouettes at low polycounts).
3. **UV0 Atlas**: Unwraps single non-overlapping UV0 chart with `>= 12px` mipmap gutter padding at `2048x2048`.
4. **High-to-Low Raycast Bake**: Casts rays from `high.glb` to `low.glb` to bake unlit `basecolor.png` (sRGB), OpenGL `+Y` tangent `normal.png`, and channel-packed `orm.png` (`R=AO, G=Roughness, B=Metallic`).

### Stage 4: Optional Rigging (`scripts/04_rig.py`)
Two complementary riggers selectable via `--rig` and `--rigger`:

1. **Tier A — Local Godot Template Rigger (`--rig humanoid | quadruped`, `--rigger template`, Zero CUDA)**:
   - Runs locally in headless Blender on Mac or Linux in ~5 seconds.
   - Computes medial-axis & cross-section landmarks (hips, spine, chest, neck, head, shoulders, elbows, wrists, knees, ankles) on `low.glb` (saving editable `04_rig/landmarks.json`).
   - Builds a pure **Godot `SkeletonProfileHumanoid`** armature (exact bone names + rest axes).
   - Binds skin weights via Blender Bone-Heat with automatic **voxelized geodesic envelope fallback** if bone-heat fails on tricky geometry, smooths weights, clamps to `<= 4` influences/vertex, and normalizes sums to `1.0`.
2. **Tier B — Neural Arbitrary Creature Rigger (`--rig auto`, or `--rigger unirig` on `cuda` / `colab`)**:
   - Dispatches `low.glb` (~2–6 MB) to **UniRig** (MIT, SIGGRAPH 2025) on either your **RTX 4070** (~4 seconds, ~8.5 GB VRAM!) or **Colab L4/A100**.
   - Predicts arbitrary skeletal topology + bone-point cross-attention skin weights (monsters, spiders, dragons, articulated chests/turrets).
   - Post-processes in local Blender to enforce `<= 4` normalized weights/vertex, single `Skeleton3D` root, and optional `SkeletonProfileHumanoid` bone-name remapping if the creature is roughly bipedal.

### Stage 5: Godot Packaging, Linting & Contact Sheet (`scripts/05_package.py`)
1. Injects requested Godot node suffixes (`-convcolonly` convex hull, `-colonly` trimesh, `-loop` test animation).
2. Writes `05_package/report.json` (actual tris/quads, draw calls `== 1`, texture RAM MB, meter dimensions, floor pivot delta, max vertex bone influences `<= 4`, humanoid bone-map coverage `%`).
3. Renders `05_package/preview.png` (2x2 contact sheet: Front, 3/4, Back, Wireframe + X-Ray Skeleton) in ~2s via headless Blender.
4. Copies final `.glb` to `-o / --out`.

---

## 7. CLI UX Examples

```bash
# 1. Offline on M5 Mac: static prop with Godot convex collision
3dize ./art/barrel.png -o ./res/props/barrel.glb --collision convex

# 2. Hybrid Mac + RTX 4070: generate & bake, then rig an arbitrary monster on the 4070 via UniRig
3dize ./art/mimic_chest.png -o ./res/enemies/mimic.glb \
  --compute cuda \
  --rig auto \
  --test-anim

# 3. Google AI Ultra Colab (L4 24GB): hero character using full TRELLIS.2-4B + Godot Humanoid rig
3dize ./art/paladin.png -o ./res/chars/paladin.glb \
  --compute colab --colab-gpu L4 \
  --preset hero \
  --rig humanoid \
  --height 1.85 \
  --test-anim

# 4. Warm Colab session for a 15-asset batch (avoids VM startup per asset, stops cleanly after)
3dize colab up --gpu A100
for img in ./art/dungeon_props/*.png; do
  name="$(basename "${img%.*}")"
  3dize "$img" -o "./res/props/${name}.glb" --compute colab --collision convex
done
3dize colab down

# 5. Re-bake an earlier run to mobile polycount locally in 15s (zero AI re-generation!)
3dize --resume 20261229-paladin-8f2c11a0 --from retopo \
  --preset mobile \
  -o ./res/chars/paladin_mobile.glb
```

---

## 8. Phased Implementation Roadmap

Each phase produces a working, testable slice from CLI to Godot 4 import:

### Phase 1 — Store Foundation, Mac Static Prop Pipeline & Godot `.glb` Export
- Build `bin/3dizer-home`, `bin/3dize`, `lib/paths.py`, `lib/config.py`, `lib/manifest.py`, and presets (`draft`, `mobile`, `indie`, `hero`), with isolated tests verifying store resolution & symlink safety.
- Build `00_bootstrap.py` (Mac `uv` envs + opted-in `tencent/Hunyuan3D-2.1` + `RealESRGAN_x4plus`, `trellis-mac`, and `triposg` weights), `01_prep_image.py` (`RMBG`/`BiRefNet`), `02_generate_highpoly.py` (`hunyuan` two-substage MPS/MLX + `trellis-mac` + `triposg`), `03_retopo_bake.py` (Headless Blender QuadriFlow/Decimate + UV0 + Metal Cycles BaseColor/Normal/ORM bake), and `05_package.py` (`-convcolonly` / `-colonly`, `report.json`, 2x2 `preview.png`).
- **Deliverable**: `3dize prop.png -o prop.glb --collision convex` runs 100% locally on M5 using `Hunyuan3D-2.1` (or `trellis` / `triposg`) and imports cleanly into Godot 4 with PBR + collision.

### Phase 2 — Godot `SkeletonProfileHumanoid` Local Auto-Rigger
- Build `04_rig.py` Tier A (`scripts/blender/b_godot_rig.py` + `assets/rigs/godot_humanoid.json` & `quadruped.json`): landmark solver, verbatim Godot humanoid bone names & T-pose axes, bone-heat + geodesic voxel fallback skinning, 4-weight clamping, and `rig_test-loop` sanity animation.
- **Deliverable**: `3dize hero.png -o hero.glb --rig humanoid --test-anim` auto-maps 100% green in Godot 4's `SkeletonProfileHumanoid` retargeter.

### Phase 3 — Google Colab (`google-colab-cli` + Notebook) & RTX 4070 CUDA Executors
- Build `lib/remote/colab_cli.py` (wrapping `google-colab-cli` with Google Drive `HF_HOME` weight caching, warm session `colab up/down`, and guaranteed teardown on ephemeral runs) + `notebooks/3dizer_colab.ipynb`.
- Build `lib/remote/ssh_cuda.py` + `-- bootstrap --target cuda-12gb` for the RTX 4070 (`TRELLIS` 12 GB sequential offload + native CUDA **UniRig** `--rig auto`).
- **Deliverable**: Same `3dize` command seamlessly scales across `--compute mac`, `--compute cuda` (RTX 4070), and `--compute colab` (AI Ultra L4/A100).
