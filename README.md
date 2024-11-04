### ARH2 Grasp Simulation (Isaac Sim + Isaac Lab)

Build and iterate a grasp simulation environment for the Anthropomorphic Robot Hand (ARH2) using Isaac Sim 4.5.0 and Isaac Lab 2.0.2. This repo will accumulate Python scripts that progressively add features (robot import, scene setup, teleoperation, grasp tasks, logging, evaluation).

### Requirements
- NVIDIA Isaac Sim 4.5.0
- NVIDIA Isaac Lab 2.0.2
- Python 3.10 (CONDA env optional)
- Git LFS (for USD and large assets)

### Setup
1) Enable LFS in the repo
```bash
git lfs install --local
```
2) Add assets (LFS‑tracked)
```
assets/
  ARH2_complete.usd
  ...
```
3) Ensure Isaac Lab 2.0.2 is installed with Isaac Sim 4.5.0.

- Follow the installation instructions from the NVIDIA Isaac Lab documentation.

- Verify Isaac Sim and Isaac Lab are installed:
```bash
# check Isaac sim launcher
isaacsim

# check Isaac Lab simulation launcher
# Linux/macOS
isaaclab.sh -s

# Windows
isaaclab.bat -s
```

### Launching simulation scripts
- Scripts (in `scripts/` or repo root) can be launched via Isaac Lab or python:
```bash
# Linux/macOS
isaaclab.sh -p path/to/script.py

# Windows
isaaclab.bat -p path\to\script.py

# Or with the packaged Python
<isaac-sim-python> path/to/script.py --assets ./assets
```
Replace `<isaac-sim-python>` with the launcher provided by Isaac Sim (e.g., `./python.sh` or `./python.bat`). Script‑specific arguments will be documented in each script.

### Repository layout
- `assets/` — USD scene/robot assets (LFS tracked)
- `scripts/` — staged Python scripts as features are added (WIP)
- `.gitattributes` — text normalization + LFS rules for USD/3D assets
- `.gitignore` — Python, editor, build caches
- `LICENSE` — Apache‑2.0

### Repository structure
```
Isaac-lab-ARH2-grasp/
├─ assets/
│  └─ ARH2_complete.usd
├─ scripts/
│  ├─ Spawn_ARH2_rigid_objects.py
│  └─ run_rigid_object.py
├─ LICENSE
├─ LICENSES/
│  └─ BSD-3-Clause.txt
├─ THIRD_PARTY_NOTICES.md
├─ .gitattributes
├─ .gitignore
└─ README.md
```

### Notes on assets (LFS)
- USD and related large/binary assets are tracked via Git LFS (`*.usd, *.usda, *.usdc, *.usdz, *.fbx, *.obj, *.stl, ...`). After cloning, run `git lfs install` once.

### Version targets
- Isaac Sim: 4.5.0
- Isaac Lab: 2.0.2

### License
Apache‑2.0 for this repository. See [LICENSE](LICENSE).

Includes third‑party code from Isaac Lab under BSD‑3‑Clause. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and `LICENSES/BSD-3-Clause.txt`.


