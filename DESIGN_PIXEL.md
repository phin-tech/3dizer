# 3dizer Camp A Design — *Dead Cells* 3D-to-Pixel Spritesheet & 2D Normal Pipeline

This document specifies **Stage 6 (`06_pixel_sprites.py`)**: an optional, local post-stage that turns any `3dizer` `.glb` (rigged character, creature, or static prop) into **grid-locked, palette-quantized 2D pixel-art spritesheets**, matching **2D dynamic-lighting normal & specular sheets**, and a drop-in **Godot 4 `SpriteFrames` (`.tres`)** resource.

---

## 1. Why Camp A (3D $\rightarrow$ Pixel Projection) Beats Pure 2D AI for Action Games

Pure 2D sprite diffusion struggles with temporal and directional consistency across multi-frame animations (mixels, drifting limb lengths, weapon hand-swaps, and no true surface normals). By projecting from `3dizer`'s canonicalized (`min_y = 0`), rigged 3D asset:

1. **Zero proportion or foot-plant drift** across all 8 compass angles and every animation frame.
2. **True geometric 2D normal & specular maps** (`CanvasTexture` in Godot 4), so `PointLight2D` torches, muzzle flashes, and spell projectiles cast accurate 3D rim/directional light on flat 2D pixel sprites (the signature *Dead Cells* look).
3. **100% local & free ($0 cloud GPU):** Rendering `64×64` orthographic passes in headless Blender 5.3 + NumPy OKLab quantization takes **~1–3 seconds per character** on an Apple Silicon Mac mini.
4. **Aseprite-editable output:** Produces clean integer-grid PNG atlases + Aseprite JSON metadata so artists can hand-tweak eyes or Cape pixels if desired.

---

## 2. Why Naive Low-Res 3D Looks Like Mud (and the 7 Passes That Fix It)

Simply rendering a PBR 3D mesh at `64×64` produces blurry, noisy 1990s pre-rendered mush. Stage 6 separates **3D geometric data rendering (Blender)** from **discrete pixel-art stylization (NumPy)** to eliminate every 3D tell:

```mermaid
flowchart LR
    GLB["05_package/final.glb<br/>(Rigged or Static)"] --> INFLATE["1. Silhouette Pre-Inflate<br/>(+0.8–1.5% normal push<br/>prevents 1px limb flicker)"]
    INFLATE --> ANIM["2. Pose / Clip Sampler<br/>(8–12 FPS stepped poses<br/>× 1 / 2 / 4 / 8 angles)"]
    ANIM --> PASSES["3. Blender Ortho G-Buffer<br/>filter_size=0.01 (No AA)<br/>• Unlit Albedo + Alpha<br/>• Key Shade Factor<br/>• Camera Normal + Z-Depth<br/>• Metallic/Roughness"]
    PASSES --> SHADE["4. Stepped Cel Ramp<br/>2–4 bands + cool shadow shift<br/>+ optional 2×2 Bayer dither"]
    SHADE --> LINE["5. Crease & 4-Neighbor Outline<br/>• Depth/Normal interior creases<br/>• 1px selective colored outline"]
    LINE --> PAL["6. OKLab Palette Lock<br/>Lospec .hex or auto-N LUT<br/>locked across all frames"]
    PAL --> OUT["7. Atlas + Godot 4 Export<br/>• <name>_diffuse.png<br/>• <name>_normal.png (+Y down)<br/>• <name>_specular.png<br/>• <name>_frames.tres<br/>• <name>_aseprite.json"]
```

### Pass-by-Pass Engineering Rules

#### Pass 1: Sub-Pixel Limb Protection (`--inflate`)
At `48×48` or `64×64`, thin ankles, wrists, and sword blades fall below 1 pixel wide and pop in/out between frames.
- Before rendering, a non-destructive `Displace` / `Solidify` push along vertex normals (`default: 0.010 * height_m` at `64px`, `0.016 * height_m` at `48px`, `0.0` at `128px`) slightly thickens thin limbs so silhouettes stay $\ge 2\text{ px}$ wide across motion.

#### Pass 2: Custom Camera Tilt (`0°–75°`) + Genre Quick-Presets & Locked Frustum
You can either pick a genre preset or drag a continuous **Camera tilt (`--pitch 0..75°`)** slider to match any 2D game camera:

| Preset (`--view`) | Default Tilt (`--pitch`) | Directions (`--dirs`) | Target Genres |
| :--- | :--- | :--- | :--- |
| **`side`** | `0°` (pure side profile) | `2` (`E`, `W`) or `1` | *Dead Cells*, *Hollow Knight*, *Castlevania* 2D platformers |
| **`iso`** | `26.565°` ($\arctan(0.5)$, `2:1` dimetric) | `8` (`S, SE, E, NE, N, NW, W, SW`) | *Hades*, *Diablo II*, isometric ARPGs |
| **`topdown`** *(default)* | `35°` (classic 3/4 RPG) | `4` or `8` | *Hyper Light Drifter*, *Enter the Gungeon*, 2D Zelda |
| **`tactics`** | `50°` (high tactical overview) | `4` or `8` | *Into the Breach*, high-angle grid tactics |
| **`custom`** | Any `--pitch 0..75` (degrees) | `1`, `2`, `4`, or `8` | Custom camera tilt dialed in interactively in the web UI |

- **Zero Frame-to-Frame Scale Swim:** Blender evaluates the union bounding box across **all requested animations and frames first**, adds a `3 px` safe border (room for the 1px outer outline + weapon arcs), and locks **one fixed `ortho_scale` and fixed floor-pivot pixel `(pivot_x, pivot_y)`** for the entire spritesheet. Feet never slide or rescale when switching from `idle` to `slash`.

#### Pass 3: Un-Antialiased G-Buffer Extraction (Headless Blender 5.3)
Instead of rendering noisy path-traced Cycles lighting at `64×64`, Blender renders **deterministic AOV / material-override passes** with:
- `scene.render.filter_size = 0.01` (kills Gaussian subpixel anti-aliasing blur)
- `scene.view_settings.view_transform = 'Standard'` (no AgX contrast desaturation on pixel colors)
- Binary alpha mask (`alpha >= 0.5 -> 1, else 0`)
- Four aligned `(H, W, 4)` float32 buffers per frame:
  1. **`albedo`**: Pure unlit `Base Color` texture.
  2. **`shade`**: Single directional key light (`45°` azimuth, `50°` elevation relative to camera so lighting direction stays consistent when sprites flip/rotate) $\rightarrow$ clean `[0..1]` `N·L` scalar.
  3. **`cam_normal_depth`**: `(nx_cam, ny_cam, nz_cam, linear_depth)` in **camera space**.
  4. **`mr`**: `(metallic, roughness)` for optional Godot 2D specular map generation.

#### Pass 4: Stepped Cel Shading & Ordered Bayer Dithering (`lib/pixel_post.py`)
Smooth `[0..1]` `N·L` gradients cause "pillow shading" and color banding. In NumPy:
- Quantize `shade` into `K` discrete bands (`--bands 3` default: Shadow, Midtone, Highlight):
  - **Shadow band:** multiply albedo by `0.58` and shift hue slightly toward cool blue/violet (`+0.03` OKLab `-b/+a` tint) so shadows feel hand-painted rather than muddy black.
  - **Midtone band:** `1.00 × albedo`.
  - **Highlight band:** `1.18 × albedo` (gated by `1 - roughness` so metal/skin catches crisp highlights while rough cloth stays 2-tone).
- **Optional Ordered Dither (`--dither none | bayer2 | bayer4`):** Applies a threshold offset from a `2×2` or `4×4` Bayer matrix strictly within a narrow `±0.06` transition band between cel levels — classic 16-bit checkerboard transitions without noisy scatter.

#### Pass 5: Internal Creases & Pixel-Perfect 4-Neighbor Outlines
Two linework passes make `48×48`–`96×96` sprites readable against busy game backgrounds:
1. **Interior Depth/Normal Crease Darkening:** When an arm or weapon crosses *in front* of the torso (adjacent interior pixel depth jump `Δz > 0.06 * depth_span`, or normal crease `dot(n_a, n_b) < 0.30`), darken the **farther** pixel by one shade step. Without this, a blue arm in front of blue armor merges into an unreadable blob.
2. **4-Connected 1px Outer Outline (`--outline selective | black | none`):**
   - Dilate the foreground binary mask using a **4-neighbor cross kernel (`N, S, E, W` — never 8-neighbor)** so diagonal corners never get chunky double-pixel "L-jaggies".
   - **`selective` ("sel-out", default):** Colors each outline pixel by taking its nearest interior neighbor's color and darkening lightness to `32%` in OKLab (dark navy outline around blue armor, deep umber around leather, near-black on bottom shadow edges).
   - **`black`:** Solid `#101216` arcade outline.

#### Pass 6: Perceptual `OKLab` Palette Locking (`--palette`)
- Converts every lit RGB pixel to **OKLab** (`L, a, b`) and snaps to the nearest palette entry by perceptual $\Delta E_{\text{OKLab}}$:
  - **Curated shipped palettes (`assets/palettes/*.hex`):**
    - `dead-cells-32` (moody high-contrast gothic action palette)
    - `endesga-32` (versatile vibrant indie game standard)
    - `sweetie-16` (tight 16-color retro constraints)
    - `apollo-48` / `resurrect-64` (rich dark-fantasy gradients)
  - **Adaptive locked palette (`--palette auto-24` / `auto-32`):** Runs deterministic K-means++ in OKLab **once** on the character's 8-direction rest turnaround (always reserving darker outline ramp entries) and saves `06_pixel/palette.hex`. Every animation clip snaps to that exact frozen LUT so colors never shift mid-animation.

#### Pass 7: Godot 4 `CanvasTexture` 2D Normal Map Convention
Godot 4's 2D lighting renderer (`PointLight2D` / `DirectionalLight2D` sampling `CanvasTexture.normal_texture`) expects **2D screen-space tangent normals**:
- **`R` (`+X` Right):** `round((0.5 + 0.5 * nx_cam) * 255)`
- **`G` (`+Y` Down in 2D screen coords!):** `round((0.5 - 0.5 * ny_cam) * 255)` *(Note: camera `+Y` is Up in Blender, whereas Godot 2D screen `+Y` is Down — flipping `ny_cam` guarantees a `PointLight2D` placed above the character illuminates the top of the head and shoulders!)*
- **`B` (`+Z` Out of screen):** `round((0.5 + 0.5 * max(0.0, nz_cam)) * 255)`
- **Outline & Background Pixels:** Outline pixels copy their nearest interior pixel's normal (tilted slightly outward so rim lights catch character edges!); transparent background pixels fill RGB with neutral flat `(128, 128, 255)` and `A = 0`.
- **Optional `<name>_specular.png`:** `intensity = clamp(metallic * 0.85 + (1.0 - roughness) * 0.35, 0, 1)` wired to `CanvasTexture.specular_texture` (`specular_shininess = 0.5`) so metal blades and plate armor glint as torches pass by while cloth stays diffuse!

---

## 3. Animation Sources for Stage 6

Stage 6 works on **both static props and rigged characters**:

1. **Static Props (`--rig none`):**
   - Renders a single row of `1`, `4`, or `8` directional sprites (e.g. isometric chests, barrels, statues, trees, turrets — ready for Godot `TileSet` or `Sprite2D` with 2D normal-mapped lighting!).
2. **Zero-Setup Procedural Starter Kit (`--anims idle,walk,run,jump,slash,hurt`, Default ON for Rigged Assets):**
   - No Mixamo downloads or Blender animation knowledge required: upload one image, rig it, and Stage 6 automatically generates a complete starter move-set.
   - Pixel art reads best at **8–12 FPS** with snappy pose-to-pose extremes (`4–8` frames per loop), *not* floaty 60 FPS mocap.
   - `scripts/blender/b_pixel_anims.py` synthesizes cyclic pose-to-pose clips directly onto any `SkeletonProfileHumanoid` (`idle` 6f, `walk` 8f, `run` 8f, `jump` 4f, `slash` 6f, `hurt` 3f) or `quadruped` rig (`idle` 6f, `walk` 8f, `run` 6f, `bite` 5f, `hurt` 3f).
3. **External Godot / Mixamo Animation Libraries (`--anim-glb ./anims/combat_library.glb`):**
   - Imports any external `.glb` or `.fbx` animation file, maps bone names via `assets/rigs/godot_humanoid.json` (`bone_aliases`), samples each clip at `--fps 10` (or clip keyframe markers), and renders all directions.

---

## 4. Output Layout & Drop-In Godot 4 `.tres` Structure

### Run Directory (`<DATA_DIR>/runs/<run_id>/06_pixel/`)
```text
06_pixel/
├── knight_diffuse.png             # Packed grid atlas (columns = frames, rows = anim × direction)
├── knight_normal.png              # Matching 2D normal sheet (+X right, +Y down, +Z out)
├── knight_specular.png            # Matching 2D specular mask
├── knight_frames.tres             # Godot 4 SpriteFrames + CanvasTexture resource
├── knight_sprite.tscn             # Zero-setup Godot 4 AnimatedSprite2D scene (Nearest filter + foot pivot + idle autoplay)
├── knight_aseprite.json           # Frame rects, tags, and floor pivot for Aseprite / custom loaders
├── palette.hex                    # Locked palette used across all frames
└── pixel_meta.json                # Cell size, pitch_deg, ortho_scale, pivot_px, anim list, frame count
```

### Zero-Config Godot 4 Import (`knight_frames.tres` + `knight_sprite.tscn`)
To make Godot 4 setup effortless even if you've never configured 2D normal maps or `SpriteFrames` before, Stage 6 emits **both** `knight_frames.tres` and a ready-to-drop scene **`knight_sprite.tscn`**:
- Drag the folder into Godot's `FileSystem` dock and drop **`knight_sprite.tscn`** straight into any 2D level:
  - `texture_filter = 1` (`TEXTURE_FILTER_NEAREST`) is pre-set so pixels are razor-sharp without changing project settings.
  - `offset = Vector2(...)` aligns `(0, 0)` directly under the character's feet so floor collision and Y-sorting work immediately.
  - `autoplay = "idle_s"` (or `"idle_e"` in `side` mode) plays out of the box when you press Run in Godot.
  - Dropping any Godot `PointLight2D` nearby automatically illuminates the sprite via the pre-wired `CanvasTexture` (`diffuse_texture` + `normal_texture` + `specular_texture`).

---

## 5. CLI & Web Workbench UX Design

### CLI Commands
```bash
# 1. One-shot: concept PNG -> rigged 3D .glb + 64x64 8-direction Dead Cells spritesheet + Godot .tres!
3dize ./art/prisoner.png -o ./res/chars/prisoner.glb \
  --rig humanoid \
  --pixel --pixel-size 64 --pixel-view side \
  --pixel-anims idle,run,slash \
  --pixel-palette dead-cells-32

# 2. Run Stage 6 anytime on an existing 3D run (~2 seconds locally on Mac mini, $0 GPU cost):
3dize pixel 20261229-paladin \
  --size 64 \
  --view iso \
  --dirs 8 \
  --anims idle,walk,run,slash \
  --palette endesga-32 \
  --outline selective \
  --dither bayer2 \
  --out-dir ./res/sprites/paladin/
```

### Web Workbench Additions (Svelte + Canvas2D Torch Preview)
1. **Right Inspector — "2D pixel sheet" Card:**
   - Controls: Resolution (`32` / `48` / `64` / `96` / `128 px`), Camera view preset (`Side 0°`, `Iso 26.6°`, `Top-down 35°`, `Tactics 50°`) + **custom Camera tilt slider (`0°–75°`)**, Directions (`1` / `2` / `4` / `8`), Palette (`Dead Cells 32`, `Endesga 32`, `Sweetie 16`, `Auto 24`), Outline (`Selective`, `Black`, `None`), Dither (`None`, `Bayer 2×2`), pre-checked starter Animations (`idle`, `walk`, `run`, `jump`, `slash`, `hurt`), and button **`Render pixel sheet (~2s)`** (`POST /api/jobs/<run_id>/pixel`).
2. **Center Viewport — Interactive `2D Pixel` Mode (`PixelPreview2D.svelte`):**
   - Crisp `image-rendering: pixelated` zoom (`2×` to `12×`) with optional pixel grid & floor-pivot crosshair.
   - **8-way compass selector** (`S, SE, E, NE, N, NW, W, SW`) + animation clip pills + FPS scrubber.
   - **Interactive 2D Torch Cursor:** Moving your pointer around the sprite runs the **exact Godot 4 2D normal+specular lighting equation in a tiny WebGL/Canvas shader** against `diffuse.png` + `normal.png` + `specular.png` so you can test dynamic torch lighting live in the browser before exporting to Godot!
   - **One-click Export:** `Download .zip` (all PNGs + `.tres` + `.json`) or `Send to Godot res://` folder.

---

## 6. Implementation Slices (When Ready to Build)

1. **Slice 1 — Palettes & NumPy Pixel Stylizer (`assets/palettes/*.hex` + `lib/pixel_post.py`):** OKLab conversion, stepped cel ramp + cool shadow shift, Bayer `2×2`/`4×4` edge dither, interior depth/normal crease detector, 4-neighbor `sel-out` 1px outline, Godot `+Y`-down normal & specular packer, and pure-Python PNG atlas writer + unit tests.
2. **Slice 2 — Headless Blender Ortho G-Buffer & Procedural Action Clips (`scripts/06_pixel_sprites.py` + `scripts/blender/b_pixel_render.py` + `b_pixel_anims.py`):** Silhouette normal-inflation, union-frustum locked `ortho_scale`, `filter_size=0.01` albedo/shade/normal/depth/MR pass rendering, external `.glb`/`.fbx` clip retargeting, Godot 4 `SpriteFrames` `.tres` + Aseprite `.json` emitters, and `3dize pixel` CLI subcommand.
3. **Slice 3 — LAN Server Endpoint & Svelte Interactive Torch Preview (`POST /api/jobs/<id>/pixel` + `PixelPreview2D.svelte`):** Inspector pixel card, 8-way compass sprite player, live 2D normal-map torch cursor preview, and `.zip` / Godot folder export.
