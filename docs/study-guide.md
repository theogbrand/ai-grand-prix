# Rapid Study Guide — Autonomous Drone Racing AI

**Goal:** Get from zero to competition-ready in the shortest path possible.

---

## Priority 1: Core Papers (Read in This Order)

### Paper 1: Autonomous Drone Racing Survey (2-3 hours)
- **Paper:** [arXiv:2301.01755](https://arxiv.org/abs/2301.01755) — Hanover et al., IEEE T-RO 2024
- **Why first:** Gives you the complete mental model — taxonomy of approaches, tradeoffs, what's been tried
- **Focus on:**
  - Figure 1 (system architecture taxonomy) — memorize this
  - Section III (Perception) — understand VIO, gate detection methods
  - Section IV (Planning) — trajectory optimization approaches
  - Section V (Control) — MPC vs RL vs hybrid
  - Table I (comparison of all approaches) — your competitive landscape
- **Key takeaway:** Hybrid approaches (learned perception + learned control + structured state estimation) dominate

### Paper 2: Swift — Champion-Level Drone Racing (3-4 hours)
- **Paper:** [Nature 2023](https://www.nature.com/articles/s41586-023-06419-4) — Kaufmann et al.
- **Also read:** The Supplementary Information (has all the implementation details)
- **Why second:** THE benchmark system. Everything else is measured against this.
- **Focus on:**
  - Methods section: observation space (31D), action space (4D), MLP architecture
  - Reward function: `r_prog + r_perc + r_cmd - r_crash` — understand every term
  - PPO training details: 100 parallel agents, 1e8 steps, 50 min training
  - Sim-to-real: residual models (NOT domain randomization) — Gaussian Processes for perception, k-NN for dynamics
  - Supplementary: hyperparameters table, network architecture details, curriculum
- **Key takeaway:** Simple MLP + well-shaped reward + PPO = superhuman performance. The reward function matters more than the algorithm.
- **You have the PDF:** `champion-level drone racing using deep rl.pdf`

### Paper 3: MonoRace — A2RL 2025 Winner (2-3 hours)
- **Paper:** [arXiv:2601.15222](https://arxiv.org/abs/2601.15222) — Lang et al., TU Delft
- **Why third:** Most recent competition winner. Same DCL partnership as AI Grand Prix.
- **Focus on:**
  - G&CNet: 3 FC layers, 64 neurons, outputs MOTOR COMMANDS directly (not thrust+rates!)
  - Runs at 500 Hz on flight controller — no inner loop controller needed
  - Domain randomization ranges (15-55%) — which params matter most
  - Multiple network variants (M16-M23): speed vs robustness tradeoff
  - Reward function: compare with Swift's — what's added/changed
- **Key takeaway:** Direct motor commands at high frequency > thrust+bodyrates. Multiple policy variants for reliability. The competition DCL connection is directly relevant.

### Paper 4: Dream to Fly — DreamerV3 for Drones (2 hours)
- **Paper:** [arXiv:2501.14377](https://arxiv.org/abs/2501.14377) — Romero et al.
- **Why fourth:** Backup approach if DCL platform uses camera/pixel observations
- **Focus on:**
  - Why PPO fails from pixels but DreamerV3 succeeds
  - World model architecture (RSSM)
  - Reward function (simpler than Swift — no perception-aware term needed!)
  - Training cost: 240 hours on Quadro RTX 8000 — significant
  - Emergent camera-pointing behavior
- **Key takeaway:** If you need vision, DreamerV3 is the way. But it's 100x slower to train.

### Paper 5: Agile Flight from Pixels (1-2 hours)
- **Paper:** [RSS 2024](https://www.roboticsproceedings.org/rss20/p082.pdf) — Geles et al.
- **Why fifth:** Middle ground — uses pixels but with structured abstractions
- **Focus on:**
  - Asymmetric actor-critic: actor sees images, critic sees privileged state
  - Gate edge segmentation as intermediate representation
  - Teacher-student approach for deployment
- **Key takeaway:** If pixel-based, you can use gate segmentation as a bridge rather than going fully end-to-end
- **You have the PDF:** `agile-flight-pixels-only-rss.pdf`

---

## Priority 2: Code Repositories to Study

### Repo 1: gym-pybullet-drones (Day 1)
- **URL:** https://github.com/utiasDSL/gym-pybullet-drones
- **What to study:**
  - `gym_pybullet_drones/envs/BaseAviary.py` — how the quadrotor dynamics are modeled
  - `gym_pybullet_drones/envs/CtrlAviary.py` — observation/action spaces
  - `examples/learn.py` — how SB3 PPO is set up for training
  - `gym_pybullet_drones/utils/enums.py` — ActionType, ObservationType definitions
- **Goal:** Understand how a Gymnasium drone env works so you can build your own

### Repo 2: sim2real_drone_racing (Day 2-3)
- **URL:** https://github.com/uzh-rpg/sim2real_drone_racing
- **What to study:**
  - Training scripts — how the RL loop is structured
  - Reward function implementation
  - Domain randomization implementation
  - Gate/track definition format
- **Goal:** Understand the closest open-source implementation to Swift

### Repo 3: TOGT-Planner (Day 3-4)
- **URL:** https://github.com/FSC-Lab/TOGT-Planner
- **What to study:**
  - How gates are defined (position, orientation, size)
  - Trajectory optimization formulation
  - Output format (reference trajectory)
- **Goal:** Use time-optimal trajectories for reward shaping

### Repo 4: ETH Zurich Drone Racing Code (Day 2)
- **Already downloaded:** `eth-zurich-deep-rl-drone-racing.zip`
- **What to study:** Unzip and examine the training pipeline, reward functions, environment setup

---

## Priority 3: Key Concepts to Understand

Before reading papers, make sure you understand these foundations:

### Reinforcement Learning (if not already solid)
1. **OpenAI Spinning Up** — https://spinningup.openai.com/ — Read Part 1 (Key Concepts) + PPO page
2. PPO specifically: clipped surrogate objective, GAE (Generalized Advantage Estimation), value function baseline
3. On-policy vs off-policy (PPO is on-policy → needs lots of samples → needs fast simulator)

### Quadrotor Dynamics (1-2 hours)
1. 12D state: position (3), velocity (3), attitude/rotation (3), angular velocity (3)
2. 4 control inputs: individual motor thrusts → can be abstracted as collective thrust + 3 body rates
3. Differential flatness: any feasible trajectory can be expressed as a smooth function of flat outputs (x, y, z, yaw)
4. Thrust-to-weight ratio: >1 needed for flight, >3 for racing (Swift: 4.1)

### Stable-Baselines3 PPO
1. Read: https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html
2. Key params: `learning_rate`, `n_steps`, `batch_size`, `n_epochs`, `clip_range`, `ent_coef`
3. Custom policy networks via `policy_kwargs`

---

## Week-by-Week Curriculum

### Week 1: Foundations
- [ ] Read Survey paper (Paper 1)
- [ ] Read Swift paper + supplementary (Paper 2)
- [ ] Work through OpenAI Spinning Up (if needed)
- [ ] Install gym-pybullet-drones (see setup-guide.md)
- [ ] Run the default PPO example in gym-pybullet-drones
- [ ] Unzip and explore eth-zurich-deep-rl-drone-racing.zip

### Week 2: Implementation
- [ ] Read MonoRace paper (Paper 3)
- [ ] Study sim2real_drone_racing repo code
- [ ] Modify gym-pybullet-drones to add gate waypoints
- [ ] Implement Swift-style reward function
- [ ] Train first gate-passing PPO agent
- [ ] Study TOGT-Planner for reference trajectories

### Week 3: Optimization
- [ ] Read Dream to Fly paper (Paper 4)
- [ ] Read Agile Flight from Pixels (Paper 5)
- [ ] Add curriculum learning (easy → hard)
- [ ] Add domain randomization on dynamics params
- [ ] Tune reward weights (the #1 differentiator)
- [ ] Train multiple seeds, compare lap times

### Week 4: Advanced
- [ ] Implement asymmetric actor-critic (privileged critic)
- [ ] Test direct motor commands vs thrust+bodyrates
- [ ] Compute time-optimal reference trajectory with TOGT
- [ ] Use reference trajectory for reward shaping
- [ ] Set up cloud GPU for faster training (if needed)
- [ ] Start monitoring theaigrandprix.com for SDK release

### Ongoing Until SDK Release
- [ ] Iterate on reward engineering
- [ ] Scale training with more parallel envs
- [ ] Test DreamerV3 approach (if you expect pixel-based obs)
- [ ] Build a robust evaluation pipeline (automated lap timing)

---

## Speed-Run: If You Have Only 1 Weekend

1. **Saturday morning:** Read Swift paper Methods section + Supplementary (2 hrs)
2. **Saturday afternoon:** Install gym-pybullet-drones, run default example (1 hr)
3. **Saturday evening:** Scaffold gate racing env with Swift reward (2 hrs)
4. **Sunday morning:** Train PPO agent on waypoint navigation (2 hrs, training runs while you read)
5. **Sunday afternoon:** Read MonoRace paper while evaluating trained agent (2 hrs)
6. **Sunday evening:** Iterate on reward function, try curriculum learning (2 hrs)

**You'll have:** A working PPO agent navigating through waypoints, understanding of SOTA architectures, and a clear path forward.
