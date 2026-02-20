# Autonomous Drone Racing AI - State of the Art Research

*Compiled: 2026-02-20 for the Anduril AI Grand Prix Competition*

---

## Table of Contents

1. [The Anduril AI Grand Prix Competition](#1-the-anduril-ai-grand-prix-competition)
2. [The Swift Paper - Landmark Achievement](#2-the-swift-paper---landmark-achievement)
3. [MonoRace - A2RL 2025 Winner](#3-monorace---a2rl-2025-winner)
4. [End-to-End vs Modular Approaches](#4-end-to-end-vs-modular-approaches)
5. [Reinforcement Learning for Drone Racing](#5-reinforcement-learning-for-drone-racing)
6. [Model-Based RL: Dream to Fly and SkyDreamer](#6-model-based-rl-dream-to-fly-and-skydreamer)
7. [Gate Detection and Perception](#7-gate-detection-and-perception)
8. [Sim-to-Real Transfer Techniques](#8-sim-to-real-transfer-techniques)
9. [Trajectory Optimization](#9-trajectory-optimization)
10. [Simulation Environments](#10-simulation-environments)
11. [Key Techniques Summary and Recommendations](#11-key-techniques-summary-and-recommendations)

---

## 1. The Anduril AI Grand Prix Competition

**Website:** https://theaigrandprix.com/

### Overview
- Founded by Anduril (Palmer Luckey) in partnership with Drone Champions League (DCL), Neros Technologies, and JobsOhio
- $500,000 prize pool + job at Anduril for winner
- Teams of up to 8 people; open globally (except Russia)

### Format
- **Phase 1 - Virtual Qualification (April-June 2026):** Submit Python-based AI algorithms to a DCL-built simulation platform. Race a challenging virtual racecourse.
- **Phase 2 - In-Person Training (September 2026):** Top teams advance to 2-week in-person training in Southern California. Transition from sim to real drones.
- **Phase 3 - Championship (November 2026):** Head-to-head autonomous drone race in Columbus, Ohio.

### Technical Details (Known So Far)
- **Language:** Python
- **Platform:** DCL-built simulation with their AI vector module
- **Hardware:** Identical Neros Technologies drones for all teams
- **Rules:** No human pilots, no hardware modifications. Competitive edge is purely software/AI
- **Detailed SDK/API:** Not yet publicly released (expected before April 2026)

### What This Means for Strategy
Since Phase 1 is entirely virtual/simulated and Python-based, the initial focus should be on:
1. Building a robust RL-based or hybrid control policy
2. Optimizing for the specific simulation environment DCL provides
3. Sim-to-real transfer will matter for Phases 2-3

---

## 2. The Swift Paper - Landmark Achievement

**Paper:** "Champion-level drone racing using deep reinforcement learning"
**Authors:** Elia Kaufmann, Leonard Bauersfeld, Antonio Loquercio, Matthias Muller, Vladlen Koltun, Davide Scaramuzza
**Published:** Nature, August 2023 (Vol 620, pp 982-987)
**DOI:** https://doi.org/10.1038/s41586-023-06419-4
**Lab:** Robotics and Perception Group (RPG), University of Zurich

### Why It Matters
First autonomous system to beat human world champion drone racers in a physical sport. Won 15/25 races against three world champions (Alex Vanover, Thomas Bitmatta, Marvin Schaepper). Fastest single lap was 0.5 seconds faster than the best human time.

### System Architecture

#### Two-Module Design:
1. **Perception Module:** Translates visual + inertial data into low-dimensional state
2. **Control Policy:** Maps state observation to control commands

#### Perception Pipeline:
- Visual-Inertial Odometry (VIO) via Intel RealSense T265 at 100 Hz
- Gate corner detection neural network (U-Net architecture)
- Kalman filter fusion of VIO + gate detections
- Gate detection network: 6-level U-Net with (8,16,16,16,16,16) filters, kernel sizes (3,3,3,5,7,7), 12 output filters, LeakyReLU(0.01)
- Inference: 40ms on NVIDIA Jetson TX2 in FP16

#### Control Policy Network:
- **Architecture:** 2-layer MLP, 128 nodes per layer, LeakyReLU(0.2) activations
- **Input:** 31-dimensional observation vector:
  - Robot state (15D): position, velocity, attitude (rotation matrix)
  - Gate info (12D): relative positions of 4 gate corners
  - Previous action (4D): thrust + body rates
- **Output:** 4D action vector: mass-normalized collective thrust + body rates (roll, pitch, yaw)
- **Inference:** 8ms on CPU

### Reward Function
Dense shaped reward: `r_t = r_prog + r_perc + r_cmd - r_crash`
- `r_prog`: Progress toward center of next gate
- `r_perc`: Perception-aware term `exp(lambda_3 * delta_cam)` - keeps next gate in camera FOV
- `r_cmd`: Action smoothness penalties on body rates
- `r_crash`: Binary penalty (-5.0) for collision or boundary violation (episode terminates)

### PPO Training Details
- **Algorithm:** Proximal Policy Optimization (on-policy, model-free)
- **Optimizer:** Adam, learning rate 3e-4
- **Total interactions:** 1e8 environment steps (fine-tuning: 2e7)
- **Training time:** ~50 minutes on i9-12900K + RTX 3090
- **Parallelism:** 100 parallel agents
- **Episode length:** 1,500 steps
- **Initialization:** Random at gates with bounded perturbation

### Sim-to-Real Transfer (Key Innovation)
**NOT domain randomization.** Instead uses data-driven residual models:

1. **Perception residuals:** 9 independent 1D Gaussian Processes for position/velocity/attitude drift. RBF kernel. Trained on only 3 real-world rollouts (~50 seconds).
2. **Dynamics residuals:** k-NN regression (k=5), 800-1000 samples per track. Predicts residual accelerations given state and thrust.
3. **Process:** Fly real drone -> collect data -> fit residual models -> augment simulator -> retrain/fine-tune policy

### Hardware
- 870g quadrotor, thrust-to-weight ratio 4.1
- Armattan Chameleon 6" frame
- T-Motor Velox 2306 motors, 5" 3-blade props
- NVIDIA Jetson TX2 (6-core CPU, 256 CUDA GPU)
- Betaflight flight controller (STM32, 216 MHz)

### Key Insights
- Swift optimizes on longer timescales than humans (via value function)
- Finds tighter maneuvers in sharp turns (e.g., Split-S)
- Human latency: 220ms vs Swift: 40ms
- Humans had 120Hz cameras vs Swift 30Hz -- different tradeoffs
- **Limitation:** Poor adaptability to conditions different from training

---

## 3. MonoRace - A2RL 2025 Winner

**Paper:** "MonoRace: Winning Champion-Level Drone Racing with Robust Monocular AI"
**Authors:** Anton Lang, Quentin Missine, Aderik Verraest, et al. (TU Delft MAVLab)
**Published:** arXiv:2601.15222 (January 2026)
**Competition:** Won the April 2025 A2RL x DCL Autonomous Drone Championship in Abu Dhabi

### Why It Matters
Most recent real-world competition winner. Beat 13 AI teams + 3 human world champions. Uses only a monocular rolling-shutter camera (no motion capture). Fastest onboard autonomous flight: 28.23 m/s (101.6 km/h).

### Technical Architecture

#### Perception:
- **Camera:** IMX219, 155x115 deg FOV, 820x616 at 90 Hz
- **Adaptive cropping:** 384x384 regions around predicted gate locations
- **GateNet:** U-Net style architecture for gate segmentation (Dice loss + BCE, AdamW, 100 epochs)
- **QuAdGate:** Corner extraction from segmentation masks using LSD line detection -> intersection -> RANSAC matching
- **PnP:** Multi-gate PnP when multiple gates visible simultaneously

#### State Estimation:
- Extended Kalman Filter, 16D state vector (position, velocity, quaternion, IMU biases)
- IMU at 1000 Hz (accel) / 2000 Hz (gyro)
- Vision measurements at lower rate
- **IMU saturation handling:** Detects saturation (>16g accelerometer at 7g flight), switches to model-based predictions

#### Guidance & Control Network (G&CNet):
- **Architecture:** 3 fully-connected layers, 64 neurons each, ReLU
- **Input:** 24D observation (drone state, gate positions, relative gate info)
- **Output:** 4 motor commands directly (no inner-loop controller!)
- **Runs at 500 Hz** on STM32H743 flight controller (480 MHz)
- Trained with **PPO** in custom Gym environment

#### Domain Randomization:
- Mass, inertia, motor constants, aerodynamic coefficients randomized 15-55%
- Parameters identified via linear regression on flight data
- Multiple network variants trained (M16-M23) with speed/robustness tradeoffs

#### Reward Function:
- Progress toward gates
- Gate-passing bonuses
- Penalties for: high angular rates, off-center crossings, perception loss (gate outside FOV), motor command changes, low throttle, collisions

### Results
- Peak speed: 28.23 m/s
- Fastest lap: 16.56 seconds
- Conservative variant (M23): 88.4% success rate
- Competition winner (M17): 71.4% success rate

---

## 4. End-to-End vs Modular Approaches

**Key Survey:** "Autonomous Drone Racing: A Survey" - Hanover, Loquercio, Bauersfeld, Romero, et al.
**Published:** IEEE Transactions on Robotics (T-RO), 2024
**arXiv:** https://arxiv.org/abs/2301.01755

### Modular (Classical) Architecture
Traditional sense-plan-control pipeline:
1. **Perception:** State estimation (VIO) + gate detection
2. **Planning:** Trajectory optimization (e.g., CPC, TOGT)
3. **Control:** MPC or PID tracking

**Pros:** Interpretable, debuggable, can leverage known dynamics
**Cons:** Error propagation between modules, suboptimal due to module boundaries, requires accurate dynamics models

### End-to-End Learning
Direct sensor-to-actuator mapping via neural network.

**Pros:** Can discover strategies impossible with modular design, no information bottleneck between modules
**Cons:** Less interpretable, harder to debug, sample inefficient, sim-to-real gap

### Hybrid Approaches (Current Best Practice)
Most winning systems use **hybrid** designs:
- **Swift:** Learned perception (gate detector NN) + learned control (RL policy), but with structured VIO and Kalman filter
- **MonoRace:** Learned perception (GateNet) + learned control (G&CNet), but with structured EKF state estimation
- **RSS 2024 (UZH):** Learned end-to-end from pixels to commands, but using gate edge segmentation as intermediate representation

### Key Finding from Survey
> "Abstractions of either input or output data typically outperform networks operating directly on raw image data."

Sensor and output abstractions seem advantageous for both performance and generalization.

---

## 5. Reinforcement Learning for Drone Racing

### PPO (Proximal Policy Optimization)
**Status:** The dominant algorithm in drone racing RL.

- Used in Swift (Nature 2023), MonoRace (A2RL 2025), SimpleFlight (RA-L 2025)
- On-policy, model-free
- Reliable but sample-inefficient for high-dimensional inputs
- **Struggles** to learn directly from pixels (works well from state vectors)

**Key Paper - SimpleFlight (RA-L, May 2025):**
PPO-based zero-shot sim-to-real framework. Reduces trajectory tracking error by 50% over baselines. Key finding: system identification is crucial for measurable parameters; domain randomization helps for hard-to-measure parameters (thrust coefficient).

### RL vs Optimal Control (Science Robotics, 2024)
**Key Finding:** RL doesn't outperform optimal control because it optimizes better -- it outperforms because it optimizes a BETTER OBJECTIVE. RL can directly optimize task-level objectives and leverage domain randomization for model uncertainty.

### Asymmetric Actor-Critic with Privileged Information (RSS 2024)
- **Paper:** "Demonstrating Agile Flight from Pixels" - Geles, Bauersfeld, Romero, Xing, Scaramuzza
- Actor sees only camera images + past actions
- Critic (training only) sees privileged ground truth state
- Gate inner edges used as efficient sensor abstraction during training
- SwinTransformerV2 gate detector used during deployment
- Speeds up to 40 km/h, 2g accelerations

### Teacher-Student Distillation (T-RO, 2024)
Three-stage framework:
1. Train teacher policy with privileged state information (RL)
2. Distill into student policy (Imitation Learning)
3. Performance-constrained adaptive RL fine-tuning

### Multi-Task RL (2024)
Novel MTRL framework using shared physical dynamics. Multi-critic architecture + shared task encoders. Single policy executes diverse maneuvers: stabilization, velocity tracking, racing.

### Obstacle-Aware Racing (November 2024)
- arXiv: 2411.04246
- Domain randomization on tracks + obstacle configurations
- Speeds up to 70 km/h in unseen cluttered environments
- Challenge: performance drops in highly complex/cluttered environments

### MPCC++ (RSS 2024)
MPC-based alternative that matches RL lap times while providing safety guarantees. Uses Trust Region Bayesian Optimization for hyperparameter tuning. 100% success rate in sim and real.

---

## 6. Model-Based RL: Dream to Fly and SkyDreamer

### Dream to Fly (January 2025)
**Paper:** "Dream to Fly: Model-Based Reinforcement Learning for Vision-Based Drone Flight"
**Authors:** Angel Romero, Ashwin Shenai, Ismail Geles, Elie Aljalbout, Davide Scaramuzza
**arXiv:** https://arxiv.org/abs/2501.14377

**Key Innovation:** First approach to learn drone racing directly from raw pixels without intermediate representation or explicit state estimation.

**Technical Details:**
- **Algorithm:** DreamerV3 (off-policy, model-based)
- **World Model:** RSSM (Recurrent State Space Model) with encoder, decoder, dynamics/reward/continue predictors
- **Network:** 4-layer MLPs, 768 units; 2048 recurrent units; Large config
- **Observations:** RGB images 64x64 normalized to [0,1]
- **Actions:** 4D (collective thrust + body rates), [-1,1]^4
- **Reward:** Gate passage +10, collision -4.0, progress toward gates, body rate penalty
- **Training:** 20M steps, ~240 hours on Quadro RTX 8000

**Why DreamerV3 > PPO for pixel inputs:**
- PPO cannot achieve considerable training from pixels within 10M interactions
- DreamerV3 efficiently learns complex visuomotor behaviors
- Higher sample efficiency

**Emergent Behavior:** Trained agents naturally orient cameras toward gates without explicit perception-aware reward shaping.

### SkyDreamer (October 2025)
**arXiv:** https://arxiv.org/abs/2510.14783

Extends Dream to Fly:
- First end-to-end vision-based ADR policy: pixels -> motor commands
- Built on "Informed Dreamer" -- world model decodes privileged information (only during training)
- World model functions as implicit state AND parameter estimator
- Real-world: speeds up to 21 m/s, 6g accelerations
- Executes inverted loop, split-S, ladder maneuvers

### Accelerating MBRL (ICLR 2025 Workshop)
Replaces RSSM with parallelizable State-Space Models (SSMs). Up to 4x training speedup.

---

## 7. Gate Detection and Perception

### Approach 1: U-Net Gate Segmentation (Swift-style)
- 6-level U-Net with progressive filter sizes
- Segments gate corners in image
- Corners mapped to 3D via PnP/IPPE
- Fused with VIO in Kalman filter
- Runs in FP16 on Jetson TX2

### Approach 2: SwinTransformerV2 Gate Detector (RSS 2024)
- High accuracy gate segmentation
- Fast inference on modern GPUs
- Robust to background, lighting, motion blur, rolling shutter
- Trained in supervised fashion on diverse dataset
- Used with RL policy that operates on gate edge abstractions

### Approach 3: PencilNet (Continual Learning, 2024)
- arXiv: 2405.01054
- Lightweight backbone on pencil filter
- Predicts 2D position, distance, orientation as unified pose tuple
- **Continual learning** with DER++ for robustness to dynamic lighting
- Fish-eye lens (140 deg FOV) for gate visibility
- Zero-shot sim-to-real transfer capable

### Approach 4: Learned from Pixels (Dream to Fly)
- No explicit gate detector
- DreamerV3 world model implicitly learns to attend to gates
- Emergent perception-aware behavior
- Simplest pipeline but highest training cost

### Approach 5: GateNet + QuAdGate (MonoRace)
- U-Net segmentation -> LSD line detection -> corner extraction -> PnP
- Adaptive cropping reduces computation
- Multi-gate PnP when multiple gates visible
- Synthetic training data with HSV augmentation

---

## 8. Sim-to-Real Transfer Techniques

### Method 1: Data-Driven Residual Models (Swift)
- Collect real flight data (few minutes)
- Fit perception residuals (Gaussian Processes) and dynamics residuals (k-NN)
- Augment simulator with residual models
- Re-train/fine-tune policy
- **Pros:** Very accurate transfer, minimal real data needed
- **Cons:** Requires some real-world access, iterative process

### Method 2: Domain Randomization
- Randomize physical parameters (mass, inertia, motor constants, drag)
- Randomize visual appearance (lighting, textures, backgrounds)
- **Key Finding (SimpleFlight, 2025):**
  - SysID is crucial for measurable parameters (mass, inertia) -- DR is counterproductive for these
  - DR helps for hard-to-measure parameters (thrust coefficient)
  - Optimal: combine SysID + selective DR
- **Key Finding (One Net to Rule Them All, April 2025):**
  - 0% randomization: fails sim-to-real completely
  - 10% randomization: best performance/robustness tradeoff
  - 30% randomization: most robust but slower
  - A single network can generalize across different quadcopter platforms

### Method 3: DreamerV3 World Model (Dream to Fly)
- World model learns a representation that naturally handles some sim-to-real gap
- Hardware-in-the-loop validation showed minimal gap
- Less engineering effort than residual models

### Method 4: G&CNet with Offline Calibration (MonoRace)
- Extensive domain randomization (15-55% parameter ranges)
- System identification via linear regression on flight data
- Offline optimization to refine camera calibration from flight data
- IMU saturation detection and model-based fallback

### Key Papers:
- "Deep Drone Racing: From Simulation to Reality with Domain Randomization" - Loquercio et al. (IEEE T-RO, 2020). Foundational paper on DR for drone racing.
- "One Net to Rule Them All" (April 2025) - Single controller generalizes across physically distinct drones.
- "SimpleFlight" (RA-L, May 2025) - Best practices for SysID + DR combination.

---

## 9. Trajectory Optimization

### CPC: Complementary Progress Constraints (Foehn et al., 2020)
- arXiv: 2007.06255
- Truly time-optimal trajectories through waypoints
- Full quadrotor dynamics model
- **Problem:** Very slow (minutes to hours), not real-time capable
- Still used as baseline/reference for optimal lap times

### TOGT: Time-Optimal Gate-Traversing Planner (2024)
- GitHub: https://github.com/FSC-Lab/TOGT-Planner
- Models gate constraints with various configurations
- Polynomial trajectory + differential-flat property
- Solves in seconds (vs minutes/hours for CPC)
- Proves that modeling gate geometry reduces lap time

### MPCC++: Model Predictive Contouring Control (RSS 2024)
- Real-time capable
- Matches RL lap times
- Safety guarantees via constraints
- Trust Region Bayesian Optimization for tuning
- 100% success rate

### AOS: Automatic Optimal Synthesis (July 2024)
- Handles long-range flights efficiently
- 6 seconds solve time (vs 50 minutes for prior methods)
- Only 1-2% suboptimal vs true optimum

### Key Insight
For a virtual competition (Phase 1), pre-computing time-optimal reference trajectories can serve as:
1. Expert demonstrations for imitation learning
2. Reward shaping (progress along optimal path)
3. Baseline to beat

---

## 10. Simulation Environments

### Flightmare (UZH RPG)
- GitHub: https://github.com/uzh-rpg/flightmare
- Unity rendering (up to 230 Hz) + configurable physics (up to 200,000 Hz)
- OpenAI Gym Python wrapper
- Supports hundreds of parallel quadrotors
- Used in most UZH drone racing papers (Swift, Dream to Fly, etc.)
- Stable-baselines RL integration

### AirSim (Microsoft)
- Unreal Engine rendering + NVIDIA PhysX
- AirSim Drone Racing Lab (NeurIPS 2019)
- PX4-Autopilot integration
- Gym wrapper
- **Limitation:** Physics tightly coupled with rendering = limited simulation speed

### Isaac Sim / Pegasus Simulator
- NVIDIA Isaac Sim based
- Emerging alternative
- Good for massively parallel training

### OmniDrones (RA-L, 2024)
- Efficient parallel RL platform for drone control
- Suitable for multi-drone scenarios

### Aerial Gym Simulator (RA-L, 2025)
- Highly parallelized aerial robot simulation
- Designed for RL training

### DCL Platform (AI Grand Prix)
- The specific platform for the competition
- Python-based
- Details pending release

---

## 11. Key Techniques Summary and Recommendations

### For the Anduril AI Grand Prix Virtual Phase

Given that Phase 1 is a virtual Python-based simulation:

#### Recommended Architecture (Hybrid)
1. **Perception:** Depends on what sensors the DCL platform provides. If camera images: lightweight gate segmentation network (U-Net style). If state vectors provided: skip this.
2. **Planning/Control:** RL-based policy (PPO or DreamerV3 depending on observation space)
3. **Optimization:** Pre-compute reference trajectories for reward shaping

#### If State-Based Observations:
- **PPO** with dense shaped reward (Swift-style)
- Perception-aware reward if camera FOV matters
- 2-layer MLP, 128 neurons, LeakyReLU
- Domain randomization on dynamics parameters
- Very fast training (~50 min on good GPU)

#### If Pixel-Based Observations:
- **DreamerV3** (Dream to Fly approach)
- Or asymmetric actor-critic with gate segmentation abstraction (RSS 2024)
- Longer training but handles visual input natively

#### Reward Design Best Practices:
- Progress toward next gate center (dense, continuous)
- Gate passage bonus (sparse, large)
- Perception-aware term (keep gates in FOV)
- Action smoothness penalty
- Collision penalty (terminate episode)
- Body rate penalty (prevent excessive spinning)

#### Key Techniques to Implement:
1. **Curriculum learning:** Start with easy tracks, progressively harder
2. **Domain randomization:** On dynamics parameters (10-30% range)
3. **Asymmetric actor-critic:** Privileged info for critic during training
4. **Reference trajectory:** Pre-compute optimal trajectory for reward shaping
5. **Action space:** Collective thrust + body rates (same as human pilots)

### Competition-Winning Insights
1. **Swift:** Dense perception-aware rewards + residual sim-to-real + PPO from state
2. **MonoRace:** G&CNet at 500Hz + domain randomization + multiple network variants
3. **Dream to Fly:** DreamerV3 from pixels + emergent perception awareness
4. **Key trend:** Winners use RL for control, structured methods for state estimation

---

## References

1. Kaufmann et al., "Champion-level drone racing using deep reinforcement learning," Nature 620, 982-987 (2023). https://www.nature.com/articles/s41586-023-06419-4
2. Lang et al., "MonoRace: Winning Champion-Level Drone Racing with Robust Monocular AI," arXiv:2601.15222 (2026). https://arxiv.org/abs/2601.15222
3. Romero et al., "Dream to Fly: Model-Based Reinforcement Learning for Vision-Based Drone Flight," arXiv:2501.14377 (2025). https://arxiv.org/abs/2501.14377
4. Verraest et al., "SkyDreamer: Interpretable End-to-End Vision-Based Drone Racing with Model-Based Reinforcement Learning," arXiv:2510.14783 (2025). https://arxiv.org/abs/2510.14783
5. Hanover et al., "Autonomous Drone Racing: A Survey," IEEE T-RO (2024). https://arxiv.org/abs/2301.01755
6. Geles et al., "Demonstrating Agile Flight from Pixels without State Estimation," RSS 2024. https://www.roboticsproceedings.org/rss20/p082.pdf
7. Loquercio et al., "Deep Drone Racing: From Simulation to Reality with Domain Randomization," IEEE T-RO (2020). https://arxiv.org/abs/1905.09727
8. Foehn et al., "Time-Optimal Planning for Quadrotor Waypoint Flight," Science Robotics (2021). https://www.science.org/doi/10.1126/scirobotics.abh1221
9. "One Net to Rule Them All: Domain Randomization in Quadcopter Racing Across Different Platforms," arXiv:2504.21586 (2025). https://arxiv.org/abs/2504.21586
10. SimpleFlight, "What Matters in Learning A Zero-Shot Sim-to-Real RL Policy," RA-L (2025).
11. Qiao & Pham, "Continual Learning for Robust Gate Detection under Dynamic Lighting," arXiv:2405.01054 (2024). https://arxiv.org/abs/2405.01054
12. "Learning Generalizable Policy for Obstacle-Aware Autonomous Drone Racing," arXiv:2411.04246 (2024). https://arxiv.org/abs/2411.04246
13. "Time-Optimal Gate-Traversing Planner for Autonomous Drone Racing," arXiv:2309.06837. https://github.com/FSC-Lab/TOGT-Planner
14. Song et al., "Flightmare: A Flexible Quadrotor Simulator," CoRL 2020. https://github.com/uzh-rpg/flightmare
15. RPG Lab Drone Racing Research Page. https://rpg.ifi.uzh.ch/research_drone_racing.html
16. AI Grand Prix Official Site. https://theaigrandprix.com/
