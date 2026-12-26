# NBA 2K14 Blender Auto-Sculpt

A standalone **Blender 4.2+ / 5.1+ Add-on** powered by a local **RTX GPU AI Worker** that automatically sculpts **any** NBA 2K14 `*_hihead.obj` cyberface from **1 front photo**, auto-aligns `Face_Skin` UVs, tucks 3D hair cards inside the skull, and exports a 2K14-safe `.OBJ` preserving exact vertex count.

Designed to stay **100% separate** from NBA 2K14 Cyberface & Roster Studio (works seamlessly with `.ZIP` Blender packs exported from the Studio).

---

## Features

- **1-Photo AI 3D Auto-Sculpt (Works on ANY Base Player):**
  - Uses **MediaPipe Face Landmarker (478 3D landmarks)** + **Depth Anything V2 (CUDA on RTX GPUs)** to match your front photo against any base player's `hihead.obj` (Marc Gasol, Kobe, Boris Diaw, etc.) regardless of vertex count.
  - Automatically **locks the bottom neck seam** so it stays flush with the body in-game.
  - Moves **`Eyes`** (left & right separately) and **`Mouth_Teeth`** rigidly so eyeballs stay round and never clip through eyelids.
  - Carries **`Headband`** and **3D Hair cards** smoothly with the skull.
- **Non-Destructive Blender Shape Keys:**
  - Creates live sliders right in Blender's `N`-panel (`2K14 Sculpt` tab):
    - `Overall AI Likeness` (`0.0` → `1.6`)
    - `Cheeks & Jaw`, `Nose Bridge & Tip`, `Eyes & Eyebrows`, `Lips & Mouth`, `Chin`, `Forehead & Temples`
  - Dial each region up/down in real time, then polish freely in Sculpt Mode!
- **1-Click Auto-Align `Face_Skin` UVs:**
  - Pick your custom cyberface texture (e.g., Gemini-generated face sheet), and the add-on automatically maps it to `Face_Skin` and smoothly warps **only `Face_Skin` UVs** so eyes, nose, lips, and jaw snap into place (with `UVMap_Original` backup + 1-click Reset + 1-click *Isolate Face_Skin* for manual fine-tuning).
- **3D Hair & Headband Helpers:**
  - 1-click **Hide / Show Headband** & **Hide / Show 3D Hair Cards** toggles (deletes zero vertices).
  - 1-click **Tuck 3D Hair Inside Skull** Shape Key (`0% → 100%`) so hairy base heads like Marc Gasol can become clean bald/short-hair heads without deleting a single vertex.
- **1-Click Safe 2K14 Export:**
  - Verifies the exact original vertex count is untouched, bakes active Shape Keys cleanly, and exports `.OBJ` with exact NBA 2K14 settings (`Selected Only`, `-Z` Forward, `Y` Up, `UV Coordinates`, `Normals`, `Apply Transform`).

---

## Quick Setup (Windows + RTX 4070 + Blender 5.1)

### Step 1: Clone the Repo
```powershell
git clone -b initial-release https://github.com/johnnyboxdev/nba2k14-blender-autosculpt.git
cd nba2k14-blender-autosculpt
```

### Step 2: Run the 1-Click RTX AI Worker Setup
Double-click **`Setup_AI_Worker.bat`**.
- Creates an isolated `.venv` (never touches Blender's embedded Python 3.13!).
- Automatically detects your NVIDIA RTX GPU and installs PyTorch CUDA + MediaPipe + Depth Anything V2.
- Pre-downloads the 3.7 MB MediaPipe Face Landmarker model.
- *(The ~99 MB Depth Anything V2 model downloads automatically the first time you click Auto-Sculpt with Depth enabled.)*

### Step 3: Install the Add-on in Blender 5.1
1. Open **Blender 5.1**.
2. Go to **Edit → Preferences → Get Extensions** → click the **`∨`** menu at the top-right → **Install from Disk…**
   *(Tip: In Blender 5.1 you can also simply **drag-and-drop `nba2k14_autosculpt_addon.zip`** directly onto the Blender window!)*
3. Select **`nba2k14_autosculpt_addon.zip`** from this folder and make sure **NBA 2K14 Auto-Sculpt** is enabled.
4. Press **`N`** in the 3D Viewport and open the **`2K14 Sculpt`** tab on the right!
5. Click **Check** under **AI Worker (RTX GPU)** — if you cloned into a custom folder, point **Folder** to your `nba2k14-blender-autosculpt` directory.

---

## Typical Workflow (Under 60 Seconds per Cyberface!)

1. **Import Base Head:** Click **Import `*_hihead.obj`** (from your NBA 2K14 Studio Blender `.ZIP` pack).
2. **Auto-Sculpt:** Pick **1 Front Photo** → click **Auto-Sculpt 3D Head**.
3. **Dial Likeness:** Tune `Overall AI Likeness` and regional Shape Key sliders (`Cheeks & Jaw`, `Nose`, `Chin`, etc.) in real time.
4. **Align Texture UVs:** Pick your custom face texture → click **Auto-Align UVs** (optional: click **Isolate Face_Skin** to tweak any detail in Blender's UV Editor).
5. **Tuck Hair (Optional):** Click **Tuck / Untuck 3D Hair Inside Skull** if your base player has 3D hair cards you don't want sticking out.
6. **Safe Export:** Click **Export 2K14-Ready `.OBJ`** → upload it into **NBA 2K14 Cyberface & Roster Studio** with a new Custom CF ID (e.g. `9001+`)!

---

## Architecture

```text
nba2k14-blender-autosculpt/
├── Setup_AI_Worker.bat               # 1-click isolated .venv + RTX CUDA installer
├── Build_Blender_Addon_Zip.bat       # Rebuilds nba2k14_autosculpt_addon.zip
├── build_addon_zip.py                # Blender 4.2+/5.1+ extension ZIP packer
├── nba2k14_autosculpt_addon.zip      # Pre-built ready-to-install Blender add-on ZIP
├── ai_worker/
│   ├── requirements.txt
│   └── analyze_face.py               # MediaPipe 478 3D landmarks + RTX Depth Anything V2 CLI
└── blender_addon/nba2k14_autosculpt/
    ├── blender_manifest.toml         # Blender 4.2+/5.1+ extension manifest
    ├── __init__.py                   # Registration, preferences & scene properties
    ├── tps_math.py                   # Pure-NumPy 3D/2D Thin-Plate Spline, rigid eye/mouth & hair tuck
    ├── mesh_utils.py                 # 2K14 part classifier, barycentric UV->3D, Shape Keys, UV backup
    ├── worker_bridge.py              # Clean subprocess bridge to isolated .venv worker
    ├── operators.py                  # All Blender 5.1 operators (Import, Sculpt, UV Align, Hair, Export)
    └── ui_panel.py                   # 3D Viewport N-panel ("2K14 Sculpt")
```
