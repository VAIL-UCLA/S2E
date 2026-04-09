# From Seeing to Experiencing: Scaling Navigation Foundation Models with Reinforcement Learning

[![Static Badge](https://img.shields.io/badge/S2E-arxiv-blue)](https://arxiv.org/abs/2507.22028)
[![Static Badge](https://img.shields.io/badge/ICLR-2026-orange)](https://arxiv.org/abs/2507.22028)
[![GitHub license](https://img.shields.io/github/license/metadriverse/urban-sim)](https://github.com/metadriverse/urban-sim/blob/main/LICENSE.txt)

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
# Clone the repository
git clone -b main --depth 1 hhttps://github.com/VAIL-UCLA/S2E.git ~/S2E
cd S2E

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

#### 2. Install IsaacLab with extended features to support 3D-GS camera from
```bash
git clone https://github.com/VAIL-UCLA/isaaclab-extension.git
# install the isaaclab following the doc
```

#### 3. Install gsplat to support 3D-GS rendering from
```bash
git clone https://github.com/nerfstudio-project/gsplat.git
pip install ninja numpy jaxtyping rich
cd gsplat
pip install -e . --no-build-isolation -v
# for Vid2Sim rasterizer, use: https://github.com/DhlinV/vid2sim-rasterizer-gsplat.git instead of official gsplat
```

#### 4. Download 3D-GS scenarios from [UCLA-VAIL/NavBenchGS](https://huggingface.co/datasets/UCLA-VAIL/NavBenchGS)

#### 5. Simulation with Isaac-Sim and Isaac-Lab (Please stay tuned!)


## 📚 Pretraining with IL on Web Videos

## 🚀 Finetuning with RL in Simulator

## 📌 Release Timeline

- [ ] NavBench-GS
  - [x] 3D-GS Scenarios
  - [x] Benchmark engine
  - [ ] Benchmark detail settings — by Apr. 13, 2025
- [ ] Pretraining framework and model zoo — by Apr. 20, 2025
- [ ] Finetuning framework and trained weights — by end of Apr. 2025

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
