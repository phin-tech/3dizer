# 3dizer

Local & hybrid (`Mac` / `RTX 4070 CUDA` / `Mac -> Google Colab AI Ultra`) script pipeline turning a single reference image into a **Godot 4-ready `.glb`** with retopologized geometry, single-atlas UV0, ray-baked PBR maps (`basecolor.png`, OpenGL `+Y` `normal.png`, packed `orm.png`), Godot collision suffixes (`-convcolonly` / `-colonly`), and optional skeletal rigging (`SkeletonProfileHumanoid` or **UniRig**).

See **[GETTING_STARTED.md](GETTING_STARTED.md)** for a beginner-friendly step-by-step walkthrough (from cloning & running your first test asset to importing 3D `.glb` models and 2D *Dead Cells* pixel sheets into Godot 4), and [DESIGN.md](DESIGN.md) / [DESIGN_PIXEL.md](DESIGN_PIXEL.md) for the full architecture.

---

## Quickstart

### 1. Symlink onto `PATH` & Run Doctor
```bash
mkdir -p ~/.local/bin
ln -sf "$PWD/bin/3dize" ~/.local/bin/3dize
ln -sf "$PWD/bin/3dizer-home" ~/.local/bin/3dizer-home

3dize doctor
```

### 2. Smoke-Test the Full 5-Stage Godot Pipeline Offline (No Model Downloads Needed)
Uses headless Blender 5.3 to synthesize a high-poly PBR asset, quad-remesh, UV unwrap, ray-bake ORM textures, auto-rig to Godot `SkeletonProfileHumanoid`, embed a `rig_test-loop` sanity animation, and render a 2×2 `preview.png`:
```bash
3dize ./concept.png -o ./paladin.glb --backend mock --rig humanoid --test-anim
```

### 3. Bootstrap AI Model Weights (`Hunyuan3D-2.1`, `TRELLIS`, `TripoSG`, `UniRig`)
All virtualenvs and model weights live outside the repo in `$(3dizer-home)` (`~/.local/share/3dizer` by default, or `$THREEDIZER_HOME`):
```bash
# Preview plan without downloading:
3dize bootstrap --target mac --dry-run

# Bootstrap Apple Silicon (MPS + Hunyuan3D-2.1-mlx + trellis-mac + TripoSG):
3dize bootstrap --target mac

# On your RTX 4070 (12 GB) Linux/WSL machine (includes native CUDA UniRig + 12GB offload):
3dize bootstrap --target cuda-12gb
```

---

## Common Workflows (Run Inside Your Godot 4 Project)

### Static Prop (Offline on M5 Mac, with Godot Convex Collision)
```bash
3dize ./art/barrel.png -o ./res/props/barrel.glb --collision convex
```

### Rigged Godot `SkeletonProfileHumanoid` Character
```bash
3dize ./art/knight.png -o ./res/chars/knight.glb \
  --preset indie \
  --rig humanoid \
  --height 1.8 \
  --test-anim
```

### `Mac -> Colab -> Mac` (Google AI Ultra L4 / A100)
Install Google's official Colab CLI once (`uv tool install google-colab-cli && colab auth`), or open `notebooks/3dizer_colab.ipynb` in Colab for Google Drive folder-queue mode (`--compute colab-drive`):
```bash
# Single asset (ephemeral L4 24GB VM, auto-stopped on completion; Blender baking runs locally on Mac):
3dize ./art/dragon.png -o ./res/enemies/dragon.glb \
  --compute colab --colab-gpu L4 \
  --preset hero \
  --rig auto \
  --test-anim

# Batch mode with a warm Colab session (zero repeated VM startup):
3dize colab up --gpu L4
3dize ./art/chest.png  -o ./res/props/chest.glb  --compute colab --collision convex
3dize ./art/goblin.png -o ./res/chars/goblin.glb --compute colab --rig humanoid
3dize colab down
```

### `Mac -> Modal -> Mac` (Serverless L4 / L40S / A100 / H100, $30/mo Free Tier)
Deploy the pre-baked worker image once (all CUDA extensions compile at deploy time; weights cache on a persistent `3dizer-weights` Volume). No `modal` pip dependency is required in `3dizer`'s core runtime:
```bash
# One-time setup & deploy:
uv tool install modal && modal setup
3dize modal deploy
3dize modal status

# Run a stage on Modal (default GPU: L40S 48GB):
3dize ./art/dragon.png -o ./res/enemies/dragon.glb \
  --compute modal --modal-gpu L40S \
  --preset hero \
  --rig auto \
  --test-anim
```
You can also call the deployed `@modal.fastapi_endpoint` directly over stdlib HTTPS by setting `[modal].endpoint_url` (or `$THREEDIZER_MODAL_ENDPOINT`) and optional `[modal].auth_token` (or `$THREEDIZER_MODAL_AUTH_TOKEN`).

### `Mac -> RunPod Serverless -> Mac`
Build and deploy `deploy/runpod/Dockerfile` + `deploy/runpod/handler.py` as a RunPod Serverless endpoint (attach a Network Volume mounted at `/runpod-volume` for persistent `HF_HOME` weight caching):
```bash
export RUNPOD_API_KEY="rp_..."
export RUNPOD_ENDPOINT_ID="abc123def456"

3dize ./art/dragon.png -o ./res/enemies/dragon.glb \
  --compute runpod \
  --preset hero \
  --rig auto
```
Or configure `[runpod]` (`endpoint_id`, `api_key`, `timeout_s`) in `~/.config/3dizer/config.toml`.

### Draft Locally on Mac $\rightarrow$ Promote Winners to Colab / Modal / Re-bake Polycount
```bash
# 1. Fast 15s silhouette check locally on Mac (0 Colab compute units):
3dize ./art/boss.png -o ./tmp/boss_draft.glb --compute mac --preset draft
3dize runs

# 2. Promote that run ID to Colab for full Hunyuan3D-2.1 PBR + UniRig:
3dize --resume <run-id> --from gen --compute colab --preset hero --rig auto -o ./res/boss.glb

# 3. Re-bake an existing run to mobile polycount locally in ~15s (skips Stage 1 & 2 AI generation):
3dize --resume <run-id> --from retopo --preset mobile -o ./res/boss_mobile.glb
```

### *Dead Cells*-Style 2D Pixel Spritesheets + 2D Normal Maps (`3dize pixel`)
Turn any rigged or static `3dizer` run into grid-locked, OKLab palette-quantized 2D pixel spritesheets with matching Godot 4 `CanvasTexture` 2D normal/specular maps (`PointLight2D` dynamic torch lighting), a `SpriteFrames` `.tres`, and a zero-config `<name>_sprite.tscn` scene (~1.5s locally on Mac mini, $0 cloud GPU cost):
```bash
# Side-scroller (0° tilt, 2 dirs) or custom camera tilt (0°–75°) with procedural starter animations:
3dize pixel <run-id> \
  --size 64 \
  --view side \
  --palette dead-cells-32 \
  --export-dir ./res/sprites/knight/

# Custom 30° isometric/RPG tilt across 8 compass directions:
3dize pixel <run-id> \
  --size 64 \
  --view custom --pitch 30 \
  --dirs 8 \
  --anims idle,walk,run,jump,slash,hurt \
  --palette endesga-32 \
  --dither bayer2 \
  --export-dir ./res/sprites/knight_iso/
```
*(Also available interactively in the web workbench with a `0°–75°` tilt slider, 8-way compass selector, and live mouse-controlled 2D torch lighting preview — see [DESIGN_PIXEL.md](DESIGN_PIXEL.md).)*

---

## Running Tests
```bash
/opt/homebrew/bin/python3 -m unittest discover -s tests -v
```

---

## Self-Hosted Mac mini LAN Web Workbench (`Vite + Svelte + TypeScript + Three.js`)

`3dizer` includes a full LAN web workbench served directly by `3dize serve` (no Redis/Postgres/FastAPI venv required — shares the exact same `$(3dizer-home)/runs/` store and queues jobs sequentially so two runs never fight over unified memory).

### 1. Build the Frontend Bundle & Start the LAN Server
```bash
npm --prefix ./web install
npm --prefix ./web run build

# Serve built SPA + REST/SSE API on all LAN interfaces:
3dize serve --host 0.0.0.0 --port 8432
```
Open `http://<your-mac-mini>.local:8432` from any machine on your LAN.

*(For frontend hot-reload during UI development, run `3dize serve --port 8432` in one terminal and `npm --prefix ./web run dev` in another — Vite proxies `/api` automatically.)*

### 2. Run Always-On at Boot on Your Mac mini (`launchd`)
```bash
# Install & start ~/Library/LaunchAgents/tech.phin.3dizer.plist:
3dize service install --host 0.0.0.0 --port 8432

# Check status or remove:
3dize service status
3dize service uninstall
```

