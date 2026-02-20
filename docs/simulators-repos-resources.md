# Anduril AI Grand Prix: Simulators, Repositories, and Resources

**Date:** 2026-02-20
**Purpose:** Comprehensive research for preparing for the Anduril AI Grand Prix autonomous drone racing competition.

---

## Competition Overview

The [AI Grand Prix](https://theaigrandprix.com/) is a global autonomous drone racing competition by Anduril, DCL, Neros Technologies, and JobsOhio. Teams submit **Python-based AI algorithms** to pilot identical Neros drones through gates at maximum speed with **zero human control**.

**Timeline:**
- **April-June 2026:** Virtual qualification via DCL-built simulator platform
- **September 2026:** In-person training/qualification in Southern California (top teams)
- **November 2026:** Championship race in Columbus, Ohio

**Prizes:** $500K prize pool, top 10 teams guaranteed at least $5K, winner gets fast-tracked Anduril job interview.

**Key constraint:** The DCL simulator platform and API documentation have NOT been publicly released yet. Monitor [theaigrandprix.com](https://theaigrandprix.com/) for technical releases as April 2026 approaches. In the meantime, training on general drone racing simulators builds directly transferable skills.

---

## Part 1: Drone Racing Simulators

### 1. Flightmare (UZH RPG)

| Attribute | Details |
|---|---|
| **GitHub** | [uzh-rpg/flightmare](https://github.com/uzh-rpg/flightmare) |
| **Language/Framework** | C++ (flightlib) + Unity (renderer) + Python bindings |
| **Physics Fidelity** | High - used by the Swift team that beat human world champions |
| **RL Integration** | Yes - OpenAI Gym compatible, can simulate hundreds of quadrotors in parallel |
| **Ease of Setup** | Moderate - requires Ubuntu, ROS, Unity standalone binary |
| **Maintenance** | Active issues through 2025, but core codebase from 2020-2021 |
| **Racing Suitability** | **Excellent** - purpose-built for the UZH drone racing competition |
| **macOS/Apple Silicon** | **No** - Linux only (Ubuntu 18.04/20.04). Unity binary could theoretically be built for macOS but the flightlib + ROS stack requires Linux |
| **GPU Requirements** | NVIDIA GPU with CUDA for RL training; any OpenGL 4.5+ GPU for rendering |
| **Training Speed** | Can simulate hundreds of drones in parallel. Swift trained in "less than an hour on a desktop PC" for a month of simulated flight time |
| **Camera Rendering** | Yes - Unity-based renderer supports RGB, depth, segmentation, optical flow, 3D point clouds |

**Why it matters:** This is the simulator behind Swift, the system published in Nature that beat human world champions. The sim2real transfer pipeline is proven. The drone racing competition hosted by UZH uses this exact simulator.

**Related repos:**
- [uzh-rpg/sim2real_drone_racing](https://github.com/uzh-rpg/sim2real_drone_racing) - Zero-shot sim2real transfer framework
- [uzh-rpg/agilicious](https://github.com/uzh-rpg/agilicious) - Hardware/software framework for agile quadrotor flight

---

### 2. AirSim / Drone Racing Lab (Microsoft)

| Attribute | Details |
|---|---|
| **GitHub** | [microsoft/AirSim-Drone-Racing-Lab](https://github.com/microsoft/AirSim-Drone-Racing-Lab) |
| **Language/Framework** | C++ + Unreal Engine 4 + Python API |
| **Physics Fidelity** | Good - Unreal Engine physics with customizable drone models |
| **RL Integration** | Python API, compatible with OpenAI Gym wrappers |
| **Ease of Setup** | Moderate - requires Unreal Engine, large download |
| **Maintenance** | **DEPRECATED** - AirSim archived by Microsoft. Community fork at [iamaisim/ProjectAirSim](https://github.com/iamaisim/ProjectAirSim) uses UE5 |
| **Racing Suitability** | **Good** - purpose-built Drone Racing Lab with gate assets, multiple tracks, and the NeurIPS 2019 "Game of Drones" competition infrastructure |
| **macOS/Apple Silicon** | **Limited** - original AirSim had experimental macOS support (Catalina). Community fork supports Windows 11 and Ubuntu 22 only |
| **GPU Requirements** | Moderate - Unreal Engine requires decent GPU. NVIDIA recommended for training |
| **Training Speed** | Moderate - single environment, not massively parallel |
| **Camera Rendering** | Yes - monocular, depth, neuromorphic events, optical flow |

**Why it matters:** The NeurIPS 2019 "Game of Drones" competition used this exact platform. It has gate assets, race track generation, and opponent drone racing built in. However, it is deprecated.

**Competition repos:**
- [microsoft/AirSim-NeurIPS2019-Drone-Racing](https://github.com/microsoft/AirSim-NeurIPS2019-Drone-Racing) - Full competition code

---

### 3. NVIDIA Aerial Gym Simulator

| Attribute | Details |
|---|---|
| **GitHub** | [ntnu-arl/aerial_gym_simulator](https://github.com/ntnu-arl/aerial_gym_simulator) (~645 stars) |
| **Language/Framework** | Python + NVIDIA Isaac Gym (PhysX) + PyTorch |
| **Physics Fidelity** | High - PhysX GPU-accelerated rigid body dynamics |
| **RL Integration** | Native - designed for RL, outputs PyTorch tensors directly on GPU |
| **Ease of Setup** | Moderate - requires NVIDIA GPU, Isaac Gym installation |
| **Maintenance** | Active - v2.0 released, paper published in IEEE RA-L 2025 |
| **Racing Suitability** | **Very Good** - supports arbitrary multirotor configurations, geometric controllers, ray-casting for depth sensing |
| **macOS/Apple Silicon** | **No** - requires NVIDIA GPU with CUDA. Linux only |
| **GPU Requirements** | NVIDIA GPU required (RTX 3090+ recommended). Runs thousands of parallel environments on single GPU |
| **Training Speed** | **Fastest** - state-based policies in under a minute, vision-based navigation in under an hour |
| **Camera Rendering** | Yes - custom GPU-accelerated ray-casting framework, can modify environments at runtime |

**Why it matters:** Massively parallel simulation is the fastest path to training RL policies. Thousands of parallel environments on a single GPU means training that would take days elsewhere takes minutes here. The custom ray-casting allows environment randomization per-instance at runtime (unlike OmniDrones/Isaac Lab).

---

### 4. OmniDrones

| Attribute | Details |
|---|---|
| **GitHub** | [btx0424/OmniDrones](https://github.com/btx0424/OmniDrones) |
| **Language/Framework** | Python + NVIDIA Isaac Sim 4.1.0 |
| **Physics Fidelity** | High - built on Isaac Sim's PhysX engine |
| **RL Integration** | Native - designed for RL with >10^5 steps/sec throughput |
| **Ease of Setup** | Moderate - requires NVIDIA GPU, Isaac Sim installation |
| **Maintenance** | Active - published in IEEE RA-L 2024 |
| **Racing Suitability** | Good - 4 drone models, 5 sensor modalities, 4 control modes, 10+ benchmark tasks |
| **macOS/Apple Silicon** | **No** - does not support Windows either. Linux with NVIDIA GPU only |
| **GPU Requirements** | NVIDIA GPU required |
| **Training Speed** | Fast - over 10^5 steps/sec in data collection |
| **Camera Rendering** | Yes - multiple sensor modalities via Isaac Sim |

**Why it matters:** Purpose-built RL platform with domain randomization support, making it ideal for sim2real research. A TU Delft thesis fork ([ErinTUDelft/OmniDrones-DroneRacing](https://github.com/ErinTUDelft/OmniDrones-DroneRacing)) exists specifically for drone racing.

**Limitation vs Aerial Gym:** OmniDrones/Isaac Lab ray-casting can only work with a single static mesh shared across environments and does not allow modifying the mesh once initialized.

---

### 5. gym-pybullet-drones

| Attribute | Details |
|---|---|
| **GitHub** | [utiasDSL/gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones) (~1.1K stars) |
| **Language/Framework** | Python + PyBullet + Gymnasium + Stable-Baselines3 |
| **Physics Fidelity** | Moderate - based on Crazyflie 2.x dynamics, PyBullet physics |
| **RL Integration** | **Excellent** - native Gymnasium interface, works with SB3 and RLlib out of the box |
| **Ease of Setup** | **Easiest** - pip install, works on macOS and Linux |
| **Maintenance** | Active - updated October 2025, Betaflight SITL integration |
| **Racing Suitability** | Moderate - hovering and trajectory following, not specifically racing gates |
| **macOS/Apple Silicon** | **Yes** - tested on Apple Silicon/macOS 14.1 |
| **GPU Requirements** | **None required** - CPU-based physics. GPU helps for RL training with PyTorch |
| **Training Speed** | Moderate - ~20kHz physics updates with 80 drones in 4 parallel environments. Not massively parallel like GPU sims |
| **Camera Rendering** | Limited - PyBullet's basic rendering |

**Why it matters:** This is the **best starting point for macOS/Apple Silicon users**. It runs natively on M-series Macs, has the simplest setup, and provides a Gymnasium-compatible interface for training with PPO/SAC. The Crazyflie dynamics model is well-validated for sim2real.

**Installation:**
```bash
git clone https://github.com/utiasDSL/gym-pybullet-drones.git
cd gym-pybullet-drones/
conda create -n drones python=3.10
conda activate drones
pip3 install -e .
```

---

### 6. Webots

| Attribute | Details |
|---|---|
| **Website** | [cyberbotics.com](https://cyberbotics.com/) |
| **GitHub** | [cyberbotics/webots](https://github.com/cyberbotics/webots) |
| **Language/Framework** | C/C++/Python/Java/MATLAB + custom physics engine |
| **Physics Fidelity** | Moderate - reasonable fluid dynamics for UAVs |
| **RL Integration** | Via [gym-webots-drone](https://github.com/angel-ayala/gym-webots-drone) Gym wrapper |
| **Ease of Setup** | Easy - DMG installer for macOS |
| **Maintenance** | Active - R2023b is latest stable release |
| **Racing Suitability** | Low-Moderate - general robotics simulator, not drone-racing-specific |
| **macOS/Apple Silicon** | **Yes** - native Apple Silicon support since R2022b, M1/M2/M3 confirmed |
| **GPU Requirements** | None required (uses OpenGL) |
| **Training Speed** | Slow compared to GPU-parallel simulators |
| **Camera Rendering** | Yes - built-in camera sensors, DJI Mavic 2 Pro model available |

**Why it matters:** Another macOS-compatible option. Good for prototyping ROS 2 pipelines, but not competitive for RL training throughput. Best used for testing perception/control pipelines before moving to a faster simulator.

---

### 7. Gazebo + PX4 SITL

| Attribute | Details |
|---|---|
| **Docs** | [PX4 Gazebo Sim Guide](https://docs.px4.io/main/en/sim_gazebo_gz/) |
| **GitHub** | [PX4/PX4-SITL_gazebo-classic](https://github.com/PX4/PX4-SITL_gazebo-classic) |
| **Language/Framework** | C++/Python + ROS 2 + PX4 Autopilot |
| **Physics Fidelity** | Good - ODE/Bullet/DART physics engines |
| **RL Integration** | Indirect - requires custom ROS/MAVROS bridge to Gym |
| **Ease of Setup** | Complex - multiple components (PX4, Gazebo, ROS 2, MAVLink) |
| **Maintenance** | Active - Gazebo Harmonic is the current standard for Ubuntu 22.04+ |
| **Racing Suitability** | Moderate - no built-in racing gates, requires custom SDF world files |
| **macOS/Apple Silicon** | **Partial** - Gazebo runs on macOS but PX4 SITL is Linux-primary. Multi-vehicle only on Linux |
| **GPU Requirements** | None required, but GPU helps for rendering. HEADLESS mode available |
| **Training Speed** | Slow - real-time or ~6-10x faster on powerful machines. Not parallelizable |
| **Camera Rendering** | Yes - full sensor suite via Gazebo plugins |

**Why it matters:** The "industrial standard" for drone simulation with the most realistic flight controller stack (actual PX4 firmware). However, for RL training it is too slow. Best used for integration testing and sim2real validation.

---

### 8. Newer Simulators (2024-2026)

#### aerial-autonomy-stack (2025)
- **Paper:** [arXiv 2602.07264](https://arxiv.org/abs/2602.07264) - "A Faster-than-real-time, Autopilot-agnostic, ROS2 Framework to Simulate and Deploy Perception-based Drones"
- ROS 2 framework bridging simulation and real deployment

#### FPVSIM
- **Website:** [fpvsim.com](https://fpvsim.com/)
- "Research-level quadrotor dynamics simulation engine" with photorealistic graphics
- Online drone simulator with professional race lap timer

#### Unity ML-Agents Drone Racing (2025)
- Unity-based quadrotor simulation for AI training with ML-Agents integration and Python support
- Found on GitHub `drone-racing` topic, updated March 2025

---

### Simulator Comparison Matrix

| Simulator | macOS Apple Silicon | GPU Required | Parallel Envs | RL Integration | Racing Ready | Setup Difficulty |
|---|---|---|---|---|---|---|
| **gym-pybullet-drones** | Yes | No | ~80 drones | Gymnasium native | Medium | Easy |
| **Webots** | Yes | No | Single | Via wrapper | Low | Easy |
| **Flightmare** | No (Linux) | NVIDIA for RL | Hundreds | Gym API | Excellent | Medium |
| **AirSim DRL** | No | Recommended | Single | Python API | Good | Medium |
| **Aerial Gym** | No (Linux) | NVIDIA required | Thousands | PyTorch native | Very Good | Medium |
| **OmniDrones** | No (Linux) | NVIDIA required | Thousands | PyTorch native | Good | Medium |
| **Gazebo+PX4** | Partial | No | Limited | Custom bridge | Medium | Hard |

**Recommended Strategy:**
1. **Start on macOS** with gym-pybullet-drones to prototype algorithms and learn the RL pipeline
2. **Scale up on Linux/NVIDIA** with Aerial Gym or Flightmare for serious training
3. **Adapt to the DCL platform** once it is released (April 2026)

---

## Part 2: Top Open Source GitHub Repositories

### Autonomous Drone Racing Implementations

| Repository | Stars | Language | Last Updated | Description |
|---|---|---|---|---|
| [uzh-rpg/sim2real_drone_racing](https://github.com/uzh-rpg/sim2real_drone_racing) | ~200+ | Python/C++ | 2024 | Zero-shot sim2real drone racing framework (TRO 2019). The closest open-source code to Swift's pipeline |
| [uzh-rpg/agile_autonomy](https://github.com/uzh-rpg/agile_autonomy) | ~500+ | Python/C++ | 2023 | "Learning High-Speed Flight in the Wild" - end-to-end agile flight |
| [uzh-rpg/agilicious](https://github.com/uzh-rpg/agilicious) | ~400+ | C++/Python | 2024 | Open hardware+software platform for agile quadrotor flight (Science Robotics 2022) |
| [ZJU-FAST-Lab/Fast-Racing](https://github.com/ZJU-FAST-Lab/Fast-Racing) | ~200+ | C++ | 2023 | Strong baseline for SE(3) trajectory generation in drone racing, powered by GCOPTER/MINCO |
| [microsoft/AirSim-NeurIPS2019-Drone-Racing](https://github.com/microsoft/AirSim-NeurIPS2019-Drone-Racing) | ~200+ | Python | 2020 | Full NeurIPS 2019 Game of Drones competition framework |
| [muralikarteek7/DroneRacer-MPC-Vision](https://github.com/muralikarteek7/DroneRacer-MPC-Vision) | Recent | Python | 2024 | MPC + NanoSAM vision for gate detection and trajectory following |

### RL for Drone Control

| Repository | Stars | Language | Description |
|---|---|---|---|
| [utiasDSL/gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones) | ~1.1K | Python | Gymnasium environments for RL quadcopter control (IROS 2021) |
| [ntnu-arl/aerial_gym_simulator](https://github.com/ntnu-arl/aerial_gym_simulator) | ~645 | Python | GPU-parallel aerial robot RL (IEEE RA-L 2025) |
| [btx0424/OmniDrones](https://github.com/btx0424/OmniDrones) | ~300+ | Python | Isaac Sim-based parallel RL for drone control (IEEE RA-L 2024) |
| [Zhehui-Huang/quad-swarm-rl](https://github.com/Zhehui-Huang/quad-swarm-rl) | ~200+ | Python | Quadrotor swarm RL with Sample Factory. "Only 4 neurons to control a quadrotor!" (ICRA 2024) |
| [SvenGronauer/phoenix-drone-simulation](https://github.com/SvenGronauer/phoenix-drone-simulation) | ~100+ | Python | CrazyFlie RL with sim2real transfer, PPO training |
| [danijar/dreamerv3](https://github.com/danijar/dreamerv3) | ~1K+ | Python/JAX | DreamerV3 world model RL - used by "Dream to Fly" for vision-based drone flight |
| [GongXudong/awesome-RL-for-UAVs](https://github.com/GongXudong/awesome-RL-for-UAVs) | ~100+ | Markdown | Curated list of RL for UAV control papers and code |

### Gate Detection Networks

| Repository | Stars | Language | Description |
|---|---|---|---|
| [open-airlab/GateNet](https://github.com/open-airlab/GateNet) | ~50+ | Python | Shallow CNN for gate perception: center, distance, orientation estimation. 60Hz on Jetson TX2 |
| [chengliu-LR/gate-detection-FCN](https://github.com/chengliu-LR/gate-detection-FCN) | ~30+ | Python | Semantic segmentation via FCN for gate recognition in drone racing |
| [DubiousCactus/GatePoseEstimator](https://github.com/DubiousCactus/GatePoseEstimator) | ~20+ | Python | 2-branch NN for gate distance + rotation estimation from bounding boxes |
| [42-AI/42ai_alphapilot_challenge](https://github.com/42-AI/42ai_alphapilot_challenge) | ~30+ | Python | Gate detection algorithm for AlphaPilot competition |
| [danielnbarbosa/alphapilot](https://github.com/danielnbarbosa/alphapilot) | ~50+ | Python | AlphaPilot gate polygon detection, 86.43% mAP. Uses TF Object Detection API |
| [tii-racing/drone-racing-dataset](https://github.com/tii-racing/drone-racing-dataset) | ~100+ | N/A | Fully-annotated dataset of autonomous and piloted racing flights with gate bounding boxes (IEEE RA-L 2024) |

### Trajectory Optimization

| Repository | Stars | Language | Description |
|---|---|---|---|
| [uzh-rpg/rpg_time_optimal](https://github.com/uzh-rpg/rpg_time_optimal) | ~200+ | Python | Time-optimal quadrotor waypoint flight using CasADi (Science Robotics 2021) |
| [FSC-Lab/TOGT-Planner](https://github.com/FSC-Lab/TOGT-Planner) | ~100+ | Python/C++ | Time-Optimal Gate-Traversing planner - accounts for gate shapes/sizes (ICRA 2024) |
| [uzh-rpg/sb_min_time_quadrotor_planning](https://github.com/uzh-rpg/sb_min_time_quadrotor_planning) | ~50+ | C++ | Minimum-time quadrotor waypoint flight in cluttered environments (IEEE RA-L 2022) |
| [HKUST-Aerial-Robotics/TimeOptimizer](https://github.com/HKUST-Aerial-Robotics/TimeOptimizer) | ~300+ | C++ | Optimal time allocation for quadrotor trajectory generation (IROS 2018) |
| [HKUST-Aerial-Robotics/Fast-Planner](https://github.com/HKUST-Aerial-Robotics/Fast-Planner) | ~2K+ | C++ | Kinodynamic path search for fast quadrotor flight in unknown environments |
| [Bharath2/Quadrotor-Simulation](https://github.com/Bharath2/Quadrotor-Simulation) | ~200+ | Python | RRT* + minimum-snap trajectory + nonlinear geometric controller |

### Drone Dynamics Models

| Repository | Stars | Language | Description |
|---|---|---|---|
| [uzh-rpg/agilicious](https://github.com/uzh-rpg/agilicious) | ~400+ | C++ | Full quadrotor dynamics with motor models, used in all UZH racing research |
| [utiasDSL/gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones) | ~1.1K | Python | Crazyflie 2.x dynamics model validated for sim2real |
| [QuadCtrl/quad-ctrl](https://github.com/QuadCtrl/quad-ctrl) | ~50+ | Python | Model-free quadcopter control with PyBullet + Stable Baselines |
| [utiasDSL/safe-control-gym](https://github.com/utiasDSL/safe-control-gym) | ~787 | Python | Quadrotor environments with CasADi symbolic dynamics for learning-based control |

---

## Part 3: Key Learning Resources

### Essential Papers (Top 10 Reading List)

1. **"Champion-level drone racing using deep reinforcement learning"** - Kaufmann et al., Nature 2023
   - [DOI: 10.1038/s41586-023-06419-4](https://www.nature.com/articles/s41586-023-06419-4)
   - THE paper. Swift beats human world champions. Must-read for understanding the state of the art.

2. **"Autonomous Drone Racing: A Survey"** - Hanover et al., IEEE T-RO 2024
   - [arXiv: 2301.01755](https://arxiv.org/abs/2301.01755)
   - Comprehensive survey of the entire field. Start here for breadth.

3. **"Reaching the Limit in Autonomous Racing: Optimal Control versus Reinforcement Learning"** - Song et al., Science Robotics 2023
   - Shows why RL beats optimal control: it optimizes a better objective, not the same objective better.

4. **"Dream to Fly: Model-Based Reinforcement Learning for Vision-Based Drone Flight"** - Romero et al., 2025
   - [arXiv: 2501.14377](https://arxiv.org/abs/2501.14377)
   - DreamerV3 for drone racing from raw pixels. First to learn racing directly from pixels without explicit state estimation.

5. **"SkyDreamer: Interpretable End-to-End Vision-Based Drone Racing with Model-Based RL"** - Verraest et al., 2025
   - [arXiv: 2510.14783](https://arxiv.org/abs/2510.14783)
   - Extends DreamerV3 for drone-specific state decoding, improving interpretability and debugging.

6. **"On Your Own: Pro-level Autonomous Drone Racing in Uninstrumented Arenas"** - UZH RPG, 2025
   - [arXiv: 2510.13644](https://arxiv.org/abs/2510.13644)
   - Demonstrated at IROS 2024 and Abu Dhabi F1 Grand Prix. Beat professional FPV pilot in uninstrumented arena.

7. **"Time-Optimal Planning for Quadrotor Waypoint Flight"** - Foehn et al., Science Robotics 2021
   - [DOI: 10.1126/scirobotics.abh1221](https://www.science.org/doi/10.1126/scirobotics.abh1221)
   - The foundational paper on truly time-optimal trajectory generation for quadrotors.

8. **"Autonomous Drone Racing with Deep Reinforcement Learning"** - Song et al., IROS 2021
   - [arXiv: 2103.08624](https://arxiv.org/abs/2103.08624)
   - RL-based near-time-optimal trajectory generation using relative gate observations. Foundational work.

9. **"Bootstrapping Reinforcement Learning with Imitation for Vision-Based Agile Flight"** - Xing et al., CoRL 2024
   - [arXiv: 2403.12203](https://arxiv.org/abs/2403.12203)
   - Three-stage framework: teacher (privileged state) -> student (IL) -> fine-tune (RL). Practical pipeline.

10. **"AlphaPilot: Autonomous Drone Racing"** - Kaufmann et al., Autonomous Robots 2021
    - [Springer Link](https://link.springer.com/article/10.1007/s10514-021-10011-y)
    - The winning AlphaPilot system: learned data abstraction + nonlinear filtering + time-optimal trajectory planning.

### Bonus Papers

- **"MPCC++: Model Predictive Contouring Control for Time-Optimal Flight with Safety Constraints"** - RSS 2024. Matches RL lap times with 100% success rate and safety guarantees.
- **"Curriculum-Based Iterative Self-Play for Scalable Multi-Drone Racing"** - [arXiv: 2510.22570](https://arxiv.org/abs/2510.22570). Multi-agent RL for drone racing.
- **"Learning Generalizable Policy for Obstacle-Aware Autonomous Drone Racing"** - [arXiv: 2411.04246](https://arxiv.org/abs/2411.04246). Generalizable RL policies that handle obstacles.
- **"Flightmare: A Flexible Quadrotor Simulator"** - Song et al., CoRL 2020. The simulator paper itself.
- **"Aerial Gym Simulator"** - IEEE RA-L 2025. [arXiv: 2503.01471](https://arxiv.org/abs/2503.01471). Massively parallel aerial robot simulation.

---

### YouTube Channels and Videos

- **UZH Robotics and Perception Group** - search "UZH RPG Swift drone racing" on YouTube. The Nature paper has supplementary videos showing Swift vs. human champions.
- **Davide Scaramuzza's talks** - multiple conference keynotes and presentations available. Search his name + "drone racing" or "agile flight."
- **Two Minute Papers** - has covered the Swift Nature paper and autonomous drone racing breakthroughs.
- **Yannic Kilcher** - has covered RL papers relevant to robotics and drone control.

---

### Technical Blog Posts

- **[UZH RPG Drone Racing Research Page](https://rpg.ifi.uzh.ch/research_drone_racing.html)** - central hub for all their drone racing papers, code, and videos
- **[Microsoft Research - Game of Drones Blog Post](https://www.microsoft.com/en-us/research/blog/game-of-drones-at-neurips-2019-simulation-based-drone-racing-competition-built-on-airsim/)** - detailed writeup of the NeurIPS 2019 competition
- **[NVIDIA Isaac Lab Documentation](https://github.com/isaac-sim/IsaacLab)** - for understanding GPU-accelerated robot learning

---

### Hacker News Discussions

- **"The AI Grand Prix"** - [news.ycombinator.com/item?id=46850932](https://news.ycombinator.com/item?id=46850932) - Discussion about the competition, team formation, logistics
- **"Autonomous drone defeats human champions in racing first"** - [news.ycombinator.com/item?id=44184900](https://news.ycombinator.com/item?id=44184900) - Discussion of the autonomous drone racing field, DCL platform details
- **"Anduril announces AI Grand Prix"** - [news.ycombinator.com/item?id=46920310](https://news.ycombinator.com/item?id=46920310)

---

### Twitter/X Accounts to Follow

| Account | Who | Why |
|---|---|---|
| [@davsca1](https://x.com/davsca1) | Davide Scaramuzza | Director of UZH RPG, leader of Swift team. Posts all drone racing breakthroughs |
| [@PalmerLuckey](https://x.com/PalmerLuckey) | Palmer Luckey | Anduril founder, announced AI Grand Prix. Over 1,000 teams signed up in 24 hours |
| [@anduriltech](https://x.com/anduriltech) | Anduril Industries | Official competition announcements |
| Search for: Elia Kaufmann | First author of Swift/Nature paper | Key researcher in the field |
| Search for: Leonard Bauersfeld | Swift co-author | Key researcher |
| Search for: Angel Romero | "Dream to Fly" first author | DreamerV3 for drones |

---

### Online Courses

| Course | Platform | Focus |
|---|---|---|
| **[CS 224R: Deep Reinforcement Learning](https://cs224r.stanford.edu/)** | Stanford | Deep RL algorithms, policy gradients, model-based RL. Essential foundations |
| **[CS 6758: Deep Learning for Robotics](https://www.cs.cornell.edu/courses/cs6758/2024fa/)** | Cornell (Fall 2024) | DL for perception and decision-making in robotics |
| **[AI for Autonomous Vehicles and Robotics](https://www.coursera.org/learn/ai-for-autonomous-vehicles-and-robotics)** | Coursera / U of Michigan | Supervised/unsupervised/RL for perception and control |
| **[Robotics, Autonomous Vehicles, Drones, and AI](https://coursebrowser.dce.harvard.edu/course/robotics-autonomous-vehicles-drones-and-artificial-intelligence-2/)** | Harvard Extension | Broad coverage of AI for drones, sensor tech, ML algorithms |
| **Spinning Up in Deep RL** | OpenAI | Free. Essential RL fundamentals (PPO, SAC, TRPO). Best starting point for RL beginners |
| **David Silver's RL Course** | UCL / YouTube | Classic RL foundations (MDPs, value functions, policy gradients) |
| **[Autonomous Navigation Courses](https://www.classcentral.com/subject/autonomous-navigation)** | Class Central (aggregator) | 20+ courses on autonomous drone navigation, SLAM, path planning |

---

### Recommended Learning Path

1. **Week 1-2:** Learn RL fundamentals (Spinning Up, David Silver's course). Implement PPO from scratch.
2. **Week 2-3:** Read the "Autonomous Drone Racing: A Survey" paper cover to cover.
3. **Week 3-4:** Set up gym-pybullet-drones on your Mac. Train a PPO hovering agent. Understand observation/action spaces.
4. **Week 4-6:** Read the Swift Nature paper. Set up Flightmare on a Linux machine with NVIDIA GPU.
5. **Week 6-8:** Implement time-optimal trajectory planning (study rpg_time_optimal and TOGT-Planner).
6. **Week 8-10:** Train vision-based policies. Study "Dream to Fly" (DreamerV3) and "Bootstrapping RL with Imitation."
7. **Week 10-12:** Study gate detection (GateNet, gate-detection-FCN). Implement a perception pipeline.
8. **Week 12+:** Scale training with Aerial Gym for massive parallelism. Focus on sim2real transfer.
9. **April 2026:** Adapt everything to the DCL platform once it is released.

---

## Sources

### Competition
- [The AI Grand Prix](https://theaigrandprix.com/)
- [Anduril AI Grand Prix Announcement](https://www.anduril.com/news/anduril-launches-the-ai-grand-prix-a-global-autonomous-drone-race)
- [Official Rules](https://www.dcl-project.com/official-rules/)
- [TechCrunch Coverage](https://techcrunch.com/2026/01/27/anduril-has-invented-a-wild-new-drone-flying-contest-where-jobs-are-the-prize/)
- [Palmer Luckey on X](https://x.com/PalmerLuckey/status/2016609844737057245)

### Simulators
- [Flightmare GitHub](https://github.com/uzh-rpg/flightmare)
- [AirSim Drone Racing Lab](https://github.com/microsoft/AirSim-Drone-Racing-Lab)
- [Aerial Gym Simulator](https://github.com/ntnu-arl/aerial_gym_simulator)
- [OmniDrones](https://github.com/btx0424/OmniDrones)
- [gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones)
- [Webots](https://cyberbotics.com/)
- [PX4 Gazebo Sim Guide](https://docs.px4.io/main/en/sim_gazebo_gz/)
- [Isaac Lab](https://github.com/isaac-sim/IsaacLab)

### Research
- [UZH RPG Drone Racing](https://rpg.ifi.uzh.ch/research_drone_racing.html)
- [Swift Nature Paper](https://www.nature.com/articles/s41586-023-06419-4)
- [Dream to Fly](https://arxiv.org/abs/2501.14377)
- [Autonomous Drone Racing Survey](https://arxiv.org/abs/2301.01755)
- [TOGT Planner](https://github.com/FSC-Lab/TOGT-Planner)
- [Awesome RL for UAVs](https://github.com/GongXudong/awesome-RL-for-UAVs)
- [Game of Drones Blog](https://www.microsoft.com/en-us/research/blog/game-of-drones-at-neurips-2019-simulation-based-drone-racing-competition-built-on-airsim/)
