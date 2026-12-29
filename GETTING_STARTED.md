# Getting Started with 3dizer

This guide walks you step-by-step from a fresh clone to generating **3D game models** and ***Dead Cells*-style 2D pixel-art spritesheets** and dropping them into **Godot 4** — even if you've never touched Blender, shaders, or 3D rigging before.

---

## Step 1 — Clone & Verify Prerequisites (2 Minutes)

On your Mac (or Mac mini host), make sure **Blender**, **Node.js**, and **`uv`** are installed via Homebrew:

```bash
brew install --cask blender
brew install uv node
```

Clone the repo, build the web studio UI once, and put `3dize` on your `PATH`:

```bash
git clone https://github.com/phin-tech/3dizer.git
cd 3dizer

# Install & build the Vite + Svelte + Three.js web studio
npm --prefix ./web install
npm --prefix ./web run build

# Symlink CLI tools onto PATH (ensure ~/.local/bin is in your shell PATH)
mkdir -p ~/.local/bin
ln -sf "$PWD/bin/3dize" ~/.local/bin/3dize
ln -sf "$PWD/bin/3dizer-home" ~/.local/bin/3dizer-home

# Verify Python, uv, and Blender are detected
./bin/3dize doctor
```

> **Where files live:** All generated runs, virtual environments, and model weights are stored outside the git repo in `~/.local/share/3dizer` (print it anytime with `./bin/3dizer-home`). Updating or cleaning the git repo never deletes your models or history.

---

## Step 2 — Instant Offline Test Drive in the Web Studio (No Downloads Needed)

Before downloading 20+ GB of AI weights or setting up cloud GPUs, verify the entire 3D + Rigging + 2D Pixel pipeline right now using the built-in offline `mock` generator:

1. **Start the web server:**
   ```bash
   ./bin/3dize serve --host 0.0.0.0 --port 8432
   ```
2. **Open `http://localhost:8432`** in your browser (or `http://<your-mac>.local:8432` from another device on your Wi-Fi/LAN).
3. **Generate a test rigged character (~10 seconds):**
   - Drag any `.png` / `.jpg` image onto the left dropzone (or press `Cmd+V` to paste an image from your clipboard).
   - Expand **Fine controls** in the left panel:
     - Set **Backend** to **`Mock (offline test)`**
     - Set **Rigging** to **`Humanoid (Godot)`** (leave **Test loop anim** checked)
   - Click **Generate asset**.
4. **Explore the 3D Viewport:**
   - Orbit (left-drag), pan (right-drag), zoom (scroll).
   - Press `W` for wireframe, `B` to see the 23 Godot humanoid bones, and `Space` to play the `rig_test-loop` deformation check.
   - Switch between `PBR`, `Base color`, `Normal`, `AO`, `Roughness`, and `Metallic` at the top of the viewport.
5. **Try the *Dead Cells* 2D Pixel Sheet Generator (~2 seconds):**
   - In the right-hand Inspector, scroll to **2D pixel sheet**.
   - Pick an angle preset (`Side 0°`, `Iso 26.6°`, `Top-down 35°`, or `Tactics 50°`) or drag the **Camera tilt (`0°–75°`)** slider.
   - Leave the starter animations (`idle`, `walk`, `run`, `jump`, `slash`, `hurt`) checked and click **Render pixel sheet**.
   - When it finishes (~2s), move your mouse around the sprite in the **2D pixel** viewport to move a virtual 2D torch and see live normal-map + metallic specular lighting, and click directions (`N, NE, E, SE, S...`) on the compass dial.

---

## Step 3 — Enable Real AI 3D Generation (Pick One Path)

Once the test drive works, choose where you want heavy AI 3D generation (`Hunyuan3D-2.1` / `TRELLIS` + `UniRig`) to run. *(Stage 1 cutout, Stage 3 Blender retopology & ORM texture baking, local humanoid rigging, and Stage 6 pixel sheets always run locally on your Mac for free.)*

### Option A (Easiest & Fastest): Modal Serverless Cloud ($30/mo Free Tier)
No 25 GB local model downloads, no Dockerfiles, ~5-second wake-up on 48 GB **L40S** GPUs, scales to `$0.00/hr` immediately after each asset (~1,500–3,000 free models/month on Modal's $0 Starter plan):

```bash
uv tool install modal
modal setup                  # Opens browser once to link your Modal account
./bin/3dize modal deploy     # Builds CUDA image + persistent weight volume in Modal's cloud
```
Refresh the web app: **`Modal · L40S`** in the top bar turns green. Set **Compute** to **`Modal serverless`** and **Backend** to **`Hunyuan3D-2.1`**.

### Option B: 100% Local & Offline on Your Apple Silicon Mac (24 GB+ Unified Memory)
Runs `Hunyuan3D-2.1` (MPS shape $\rightarrow$ Apple MLX PBR painter), `trellis-mac`, and `TripoSG` completely offline (~3–6 min per full PBR asset, ~15s for `Draft` preset):

```bash
./bin/3dize bootstrap --target mac
```

### Option C: Google Colab with Google AI Ultra
Uses your monthly AI Ultra Colab compute units on **L4 (24 GB)** or **A100 (80 GB)** GPUs while caching weights on your Google Drive:

```bash
uv tool install google-colab-cli
colab auth
```
Refresh the web app: in the top bar, pick `L4` (best value) or `A100`, click **Start warm VM** before generating a batch, select **Compute: `Colab CLI`**, and click **Stop VM** when done. *(Alternatively, open `notebooks/3dizer_colab.ipynb` in Colab and use **Compute: `Colab Drive queue`**.)*

### Option D: Your Local RTX 4070 PC over LAN SSH
Great for 0-second cold starts and 4-second **`Auto (UniRig)`** rigging on monsters/creatures:

1. On the Linux / WSL2 4070 machine, clone `3dizer` and run:
   ```bash
   ./bin/3dize bootstrap --target cuda-12gb
   ```
2. On your Mac, edit `~/.config/3dizer/config.toml`:
   ```toml
   [cuda_host]
   ssh = "youruser@4070-pc.local"
   remote_bin = "~/.local/bin/3dize"
   vram_gb = 12
   ```

---

## Step 4 — Using Your Assets in Godot 4

### Importing a 3D Model (`.glb`) into a 3D Godot 4 Project

1. In the `3dizer` right-hand Inspector, click **Download `.glb`** (or enter your Godot folder path like `~/Games/MyGame/res/models/knight.glb` under **Send to Godot project** and click **Export**).
2. Switch to **Godot 4** — Godot automatically imports the `.glb` with its single packed PBR material (`BaseColor`, OpenGL `+Y` `Normal`, and shared `ORM` Ambient Occlusion/Roughness/Metallic).
3. **For static props generated with `Convex (-convcolonly)` or `Trimesh (-colonly)`:**
   - Nothing else to click — Godot reads the `-convcolonly` / `-colonly` suffix and automatically builds the `StaticBody3D` + `ConvexPolygonShape3D` collider on import.
4. **For rigged humanoid characters (`Humanoid (Godot)`):**
   - Double-click `knight.glb` in Godot's **FileSystem** dock to open **Advanced Import Settings**.
   - Click `Skeleton3D` in the scene tree on the left $\rightarrow$ under **Retarget -> Bone Map**, create a new `BoneMap` and set **Profile** to **`SkeletonProfileHumanoid`**.
   - All 23 core bones (`Hips`, `Spine`, `Chest`, `LeftUpperArm`, etc.) turn **green automatically** because `3dizer` uses Godot's exact bone names. Click **Reimport** — you can now share any humanoid animation library across all your characters.

---

### Importing a 2D Pixel Art Pack (*Dead Cells* Style) into a 2D Godot 4 Project

1. In the right-hand Inspector under **2D pixel sheet**, click **Download Godot pixel `.zip`** and unzip it into a folder inside your Godot project (e.g. `res://sprites/knight/`), **or** use **Send pixel pack to Godot dir** (`~/Games/My2DGame/sprites/knight`).
   - Keep all files together in that folder (`knight_diffuse.png`, `knight_normal.png`, `knight_specular.png`, `knight_frames.tres`, `knight_sprite.tscn`).
2. **Zero-setup placement:**
   - Drag **`knight_sprite.tscn`** from Godot's **FileSystem** dock directly onto your 2D level scene!
   - Nearest-neighbor crisp pixel filtering, foot-aligned `(0, 0)` pivot offset, and `idle` autoplay are already configured on that node.
3. **Add dynamic *Dead Cells* 2D torch lighting (10 seconds):**
   - Add a **`PointLight2D`** node to your 2D level near the character.
   - In the `PointLight2D` inspector, assign a `GradientTexture2D` (Fill: **Radial**, white center fading to black outer ring) to its **Texture** slot, tint **Color** warm orange, and move the `PointLight2D` around your sprite — the normal and specular maps react immediately in real time!
4. **Switching animations & directions in GDScript:**
   ```gdscript
   @onready var anim: AnimatedSprite2D = $KnightSprite

   func play_move(action: String, dir: String) -> void:
       # Examples: "idle_s", "run_ne", "slash_e" (or "idle_e" / "idle_w" in Side 0° mode)
       anim.play("%s_%s" % [action, dir])
   ```

---

## Step 5 — Host Always-On on Your Mac mini

To keep the web studio running automatically in the background whenever your Mac mini boots:

```bash
# Install and start the macOS launchd service on port 8432
./bin/3dize service install --host 0.0.0.0 --port 8432

# Check service status or logs anytime
./bin/3dize service status
tail -f "$(./bin/3dizer-home)/logs/server.err.log"
```

Now any laptop or desktop on your home network can open **`http://<mac-mini-name>.local:8432`** anytime and generate 3D or 2D pixel assets straight from a browser.

---

## Tips for Getting the Best 3D & Pixel Results from Concept Images

- **One clean subject per image:** Full-body object or character centered with nothing overlapping in front of it (no cropping off feet, ears, or sword tips).
- **Use an A-pose or T-pose for characters you plan to rig:** Arms held slightly away from the sides (~30°–45° A-pose) and legs uncrossed prevent the 3D AI from fusing hands into hips or welding knees together.
- **Even, neutral lighting in your 2D concept art:** Avoid heavy pitch-black cast shadows on one half of the character so the baked `BaseColor` texture stays clean and lets Godot's real 3D/2D lights do the shading.
- **Draft cheap, promote winners:** Run quick silhouette experiments first (`Draft` preset locally in ~15s), then click **Promote to Modal Hero (L40S)** only on the designs you want to keep for your game.
