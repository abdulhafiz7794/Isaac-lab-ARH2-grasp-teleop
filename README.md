### ARH2 Grasp Simulation (Isaac Sim + Isaac Lab)

Build and iterate a grasp simulation environment for the Anthropomorphic Robot Hand (ARH2) using Isaac Sim 4.5.0 and Isaac Lab 2.0.2. Scripts progressively add features: robot import, scene setup, teleoperation hooks, grasp tasks, logging, and evaluation.

<p align="center">
  <img src="Isim_labVIEW_interface.png" alt="Isaac Sim teleoperation scene with LabVIEW GUI" width="100%" />
  <br><em>Isaac Sim teleoperation scene (left) controlled from a LabVIEW GUI (right) over ZeroMQ.</em>
</p>

### Teleoperation (LabVIEW GUI + ZMQ)
- Script: `scripts/ARH2-grasp_teleop-zmq.py`
  - Loads ARH2 from USD assets (relative path), adds ground and lighting, and spawns graspable objects.
  - Starts a ZMQ bridge to receive joint position targets/commands from a LabVIEW GUI and applies them to ARH2.
  - Runs a simulation loop with periodic resets and prints useful telemetry (stress/forces, joint targets/state, object pose) for analysis.
  - For quick testing without LabVIEW, a simple REQ client is provided in `scripts/zmq_client-req_test.py`.
- LabVIEW requirements
  - LabVIEW 2019 or newer to open `scripts/zmq_Isaac-sim_com.vi`.
  - LabVIEW ZeroMQ library/toolkit installed (required for ZMQ messaging).

- Future extensions: the LabVIEW GUI can be replaced by a hand‑tracking interface (vision‑based or a wearable glove) to reduce teleoperation effort and help synthesize higher‑quality grasps.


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

### Repository structure
```
Isaac-lab-ARH2-grasp/
├─ assets/                    — USD scene/robot assets (LFS)
│  ├─ARH2_complete.usd
│  ├─ARH2_simplified.usd
│  └─ ...
├─ scripts/                   — simulation scripts (WIP)
│  ├─ Spawn_ARH2_rigid_objects.py      — spawn ARH2 + rigid objects
│  ├─ spawn_ARH2_rigid_def_obj.py      — ARH2 + rigid + deformable + random actions
│  ├─ ARH2_interactive_scene.py        — InteractiveScene version (multi‑env, per‑step IO)
│  ├─ ARH2_scene_zmq-server.py         — InteractiveScene + ZeroMQ REP server
│  ├─ ARH2-grasp_teleop-zmq.py         — teleoperate ARH2 via ZMQ from LabVIEW GUI
│  ├─ zmq_client-req_test.py           — simple ZMQ REQ client (requests data from server)
│  └─  zmq_Isaac-sim_com.vi             — LabVIEW GUI for ZMQ joint control
│  
├─ LICENSE                    — Apache‑2.0 (project)
├─ LICENSES/
│  └─ BSD-3-Clause.txt        — Isaac Lab license text
├─ THIRD_PARTY_NOTICES.md     — third‑party attributions
├─ .gitattributes             — text/LFS rules
├─ .gitignore                 — Python/editor caches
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


