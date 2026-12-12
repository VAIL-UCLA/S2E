# From Seeing to Experiencing: Scaling Navigation Foundation Models with Reinforcement Learning

[![Static Badge](https://img.shields.io/badge/S2E-arxiv-blue)](https://arxiv.org/abs/2507.22028)
[![Static Badge](https://img.shields.io/badge/ICLR-2026-orange)](https://arxiv.org/abs/2507.22028)
[![GitHub license](https://img.shields.io/github/license/metadriverse/urban-sim)](https://github.com/metadriverse/urban-sim/blob/main/LICENSE.txt)
[![VisNavKit](https://img.shields.io/badge/VisNavKit-training%20recipe-green)](https://github.com/DhlinV/visnavkit)

`S2E` is a robot learning framework for building visual navigation models — pretrain on web videos with imitation learning, then finetune with reinforcement learning in `URBAN-SIM`. We provide a 3DGS-based navigation benchmark, a pretraining pipeline, an RL finetuning pipeline, and a model zoo with unified inference interfaces.

<p align="center">
  <img src="_assets/montage.gif" alt="S2E Teaser" width="800">
</p>

## 🎮 NavBench-GS: 3D-GS Benchmark for Visual Navigation


<p align="center">
  <img src="_assets/gs.gif" alt="NavBench-GS" width="700">
</p>

### Hardware Recommendations

To ensure the best experience with **URBAN-SIM**, please review the following hardware guidelines:

- **Recommended Hardware**:  
  - **OS**: Ubuntu 22.04; 24.04.
  - **GPU**: Nvidia GPU with at least **16GB RAM** and **12GB VRAM**.
    - Tested GPUs: **Nvidia RTX-4080, RTX-5080, RTX-5090, L40S**.   
  - **Storage**: Minimum of **50GB free space**.  

### Installation
#### 1. Install IsaacSim 5
```bash
# Clone the repository (includes third_party submodules)
git clone -b main --recurse-submodules https://github.com/VAIL-UCLA/S2E.git ~/S2E
cd ~/S2E
# If you already cloned without --recurse-submodules:
# git submodule update --init --recursive

# Install Isaacsim 5.x from github repo: https://github.com/isaac-sim/IsaacSim
suppose that you install it in:
# ${HOME}/IsaacSim/
and the builded software in:
# _build/linux-x86_64/release
Then try:
cd ~/S2E
ln -s ${HOME}/IsaacSim/_build/linux-x86_64/release ./_isaac_sim
# Isaac Sim root directory
export ISAACSIM_PATH="${HOME}/IsaacSim/_build/linux-x86_64/release"
# Isaac Sim python executable
export ISAACSIM_PYTHON_EXE="${ISAACSIM_PATH}/python.sh"
# note: you can pass the argument "--help" to see all arguments possible.
${ISAACSIM_PATH}/isaac-sim.sh
```

#### 2. Install IsaacLab with extended features to support 3D-GS camera
```bash
# Bundled at third_party/isaaclab-extension
cd third_party/isaaclab-extension
# install the isaaclab following the doc
```

#### 3. Install gsplat to support 3D-GS rendering
```bash
# Bundled at third_party/gsplat
pip install ninja numpy jaxtyping rich
cd third_party/gsplat
pip install -e . --no-build-isolation -v
# For the Vid2Sim rasterizer, use third_party/vid2sim-rasterizer-gsplat instead
```

#### 4. Download 3D-GS scenarios from [UCLA-VAIL/NavBenchGS](https://huggingface.co/datasets/UCLA-VAIL/NavBenchGS)
```bash
pip install -e NavbenchGS
python NavbenchGS/scripts/download_scenarios.py --output-dir data/NavBenchGS
```

After download, `data/NavBenchGS/` is laid out as:
```
data/NavBenchGS/
├── vid2sim_raw/                              # Raw per-scene captures
│   ├── 0000/, 0001/, 0003/, ..., 0044/       # 4-digit scene IDs (non-contiguous)
│   ├── old-ped/                              # Legacy pedestrian captures
│   ├── invalid_list.txt                      # Scene IDs to skip
│   └── upload.sh
├── vid2sim_torch/                            # PyTorch-formatted per-scene data
│   └── 0000/, 0001/, 0003/, ...              # same scene IDs as vid2sim_raw
├── vid2sim_starting_ending_position.json     # Start/goal positions per scene
├── gs.gif                                    # Preview animation
└── README.md
```

Note: the dataset is gated — accept the terms on HuggingFace and log in (`huggingface-cli login` or pass `--token`) before downloading.

**Coordinate frames.** Scene files (`point_cloud.ply`, `tsdf_fusion*.ply`, `tsdf_fusion_post.usd`, `vid2sim_torch/*/position.pt`) are in the OpenCV frame of the first capture camera (x right, y down, z forward, metres). The start/goal positions in `vid2sim_starting_ending_position.json` are in the Isaac Sim world frame (z up) used by the benchmark:

```
world = (x_scene, z_scene, -y_scene)     # rotate -90° about x; quaternion (w, x, y, z) = (0.7071, -0.7071, 0, 0)
```

The transform is the same for every scene, with no offset or scale. Use `start_x/start_y` and `target_x/target_y` as world x/y without changing them. The robot starts facing the goal (+y in most scenes). The JSON has no z, and `tsdf_fusion_post` has almost no road surface (only walls, cars and vegetation), so take the spawn height from the Gaussians instead: `navbench_gs.scenarios.vid2sim.load_scenario()` returns start/goal with z set to the road height (about 0 to −6.5 m below the capture camera, depending on the scene). The road is not level in this frame: it slopes by up to about 10° along start→goal (`load_scenario().slope`), so a horizontal ground plane at the start height drifts away from the visible road; use a plane through start and goal instead. `navbench_gs.scenarios.usd.add_scene_mesh()` references the TSDF mesh with this transform. To check a scene without Isaac Sim:

```bash
python NavbenchGS/scripts/inspect_scenario.py --data-root data/NavBenchGS 0 3 --preview out/
```

#### 5. Debug the robots (empty scene, coming soon)
> The script and robot files used in this step (`run_waypoint_to_action.py`, `navbench_gs/robots/`, `robots/`) are not released yet.

Unified waypoint-to-action debug for both robots — pure-pursuit drives COCO (Ackermann) or Go2 (JIT locomotion policy):
```bash
# COCO — Ackermann car on a circle
${ISAACSIM_PYTHON_EXE} NavbenchGS/scripts/run_waypoint_to_action.py --enable_cameras \
    --robot coco --trajectory circle --num_steps 3000

# Go2 — JIT policy; defaults to robots/go2/unitree_go2_actor.pt
${ISAACSIM_PYTHON_EXE} NavbenchGS/scripts/run_waypoint_to_action.py --enable_cameras \
    --robot unitree_go2 --trajectory circle --forward_speed 0.6
```
Robot articulation configs and action terms will live in `NavbenchGS/navbench_gs/robots/` (`coco.py`, `unitree_go2.py`). USDs + Go2 policy will ship under `robots/`.

#### 6. Simulation with Isaac-Sim and Isaac-Lab (Please stay tuned!)


## 🧠 Model Zoo: Run the Pretrained Model

The web-pretrained S2E navigation model is released in the **[UCLA-VAIL/Navigation-Model-Zoo-Public](https://huggingface.co/UCLA-VAIL/Navigation-Model-Zoo-Public)** model zoo — exported to ONNX behind a unified inference interface (shared with GNM, ViNT, NoMaD, CityWalker, MBRA, and MIMIC).

> ⚠️ **Pretrained (BC) weights only.** The released checkpoint is the **behavior-cloning, web-pretrained** model (the IL pretraining output), **not** the RL-finetuned policy from the paper. Use it as a navigation prior / BC baseline; RL-finetuned weights will be released separately.

**1. Download the pretrained model**
```bash
pip install -U "huggingface_hub[cli]"
hf download UCLA-VAIL/Navigation-Model-Zoo-Public --include "S2E/*" --local-dir ./nav_model_zoo
```

**2. Run inference** — requires `onnxruntime-gpu` (or `onnxruntime`), `numpy`, `torch`, `opencv-python`, `pyyaml`:
```python
import numpy as np
from S2E.inference import S2ENavigator        # run from ./nav_model_zoo

nav = S2ENavigator(device="cuda")             # device="cpu" if no GPU
# obs: the robot's last 11 RGB frames, (1, 11, 3, H, W) float32 in [0, 1]
obs = np.random.rand(1, 11, 3, 256, 256).astype(np.float32)

# point-goal in the standard frame (x = forward, y = left, meters)
traj, scores = nav.inference_trajectory(obs, goal_xy=np.array([5.0, 0.0]))  # (1, 1, 10, 2) m
vw, best     = nav.inference_vw(obs,        goal_xy=np.array([5.0, 0.0]))   # (1, 2) = [v, ω]
nav.reset()                                   # clear PD smoothing between episodes
```

**3. Drive a robot on NavBench-GS.** `S2ENavigator` outputs local waypoints / `(v, ω)` in the same standard frame that NavBench-GS's waypoint→action layer consumes (pure-pursuit → Ackermann for COCO, or the Go2 locomotion policy), so the pretrained model plugs straight into the benchmark's control stack. Closed-loop, model-driven NavBench-GS rollouts are being released — see the Release Timeline below.

## 📚 Pretraining with IL on Web Videos

The IL pretraining architecture is available as the `model=s2e` recipe in **[VisNavKit](https://github.com/DhlinV/visnavkit)** — the ICLR 2026 camera-ready model (DINOv3 encoder, 6-layer stack, 64 k-means anchors) composed from swappable Hydra groups, with ONNX export behind the same inference interface as the model zoo and an open-loop benchmark:

```bash
uv run visnavkit-train dataset=torch model=s2e
```

## 🚀 Finetuning with RL in Simulator

## 📌 TODOs

- [ ] NavBench-GS
  - [x] 3D-GS Scenarios
  - [x] Benchmark engine
  - [ ] Benchmark detail settings
- [x] Pretraining framework and model zoo
- [ ] Finetuning framework and trained weights

## 💘 Acknowledgement

The project can not be built without the following open-sourced projects:                                                     
- Omniverse: https://www.nvidia.com/en-us/omniverse/                                                                                          
- IsaacSim: https://developer.nvidia.com/isaac/sim                                                                                            
- IsaacLab: https://github.com/isaac-sim/IsaacLab

- gsplat: https://github.com/nerfstudio-project/gsplat.git

- URBAN-SIM: https://github.com/metadriverse/urban-sim

- Vid2Sim: https://github.com/Vid2Sim/Vid2Sim

- CityWalker: https://github.com/ai4ce/CityWalker

- VisualNav-Transformer: https://github.com/robodhruv/visualnav-transformer

## 📎 Citation

If you find S2E helpful for your research, please cite the following BibTeX entry.

```bibtex
@inproceedings{he2025seeing,
  title={From Seeing to Experiencing: Scaling Navigation Foundation Models with Reinforcement Learning},
  author={Honglin He and Yukai Ma and Brad Squicciarini and Wayne Wu and Bolei Zhou},
  booktitle={International Conference on Learning Representations},
  year={2026}
}
```
