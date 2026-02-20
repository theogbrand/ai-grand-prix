# Key Concepts Cheat Sheet — Drone Racing AI

---

## 1. Quadrotor Dynamics

### State Space (12D or 13D)
```
Position:         p = [x, y, z]           (3D, meters)
Velocity:         v = [vx, vy, vz]        (3D, m/s)
Attitude:         q = [qw, qx, qy, qz]   (quaternion, 4D) or R (rotation matrix, 9D)
Angular velocity: ω = [ωx, ωy, ωz]       (3D, rad/s, body frame)
```

### Control Modes (Action Spaces)
| Mode | Dimensions | Description | Used By |
|------|-----------|-------------|---------|
| **Motor commands** | 4D | Individual motor thrusts/RPMs | MonoRace (winner) |
| **Thrust + body rates** | 4D | Collective thrust + [roll_rate, pitch_rate, yaw_rate] | Swift (Nature) |
| **Attitude + thrust** | 4D | Desired [roll, pitch, yaw_rate] + thrust | Common in PX4 |
| **Velocity** | 3D-4D | Desired [vx, vy, vz, yaw_rate] | High-level planners |
| **Position** | 3D-4D | Desired [x, y, z, yaw] | Waypoint following |

**Key insight:** Lower-level control (motor commands) = more authority but harder to learn. MonoRace won by going all the way to motor commands at 500Hz.

### Physics Equations (Simplified)
```
ṗ = v                                    # position derivative = velocity
v̇ = g + (1/m) * R * [0, 0, T]ᵀ - D*v   # Newton's second law + drag
Ṙ = R * [ω]×                            # rotation derivative
ω̇ = J⁻¹ * (τ - ω × J*ω)               # Euler's equation

where:
  T = total thrust (sum of motor forces)
  τ = torques from differential motor forces
  J = inertia matrix
  D = drag coefficient
  m = mass
  g = [0, 0, -9.81]ᵀ
```

### Differential Flatness
A quadrotor is a differentially flat system with flat outputs `[x, y, z, ψ]` (position + yaw). This means:
- Any smooth trajectory in (x, y, z, ψ) automatically defines the required thrust and body rates
- Used by trajectory optimization methods (TOGT, CPC)
- Why it matters: you can plan in position space and derive controls analytically

---

## 2. PPO (Proximal Policy Optimization)

### The Algorithm in 30 Seconds
1. Collect trajectories using current policy π_θ
2. Compute advantages A_t (how much better was action a_t vs average?)
3. Update policy to increase probability of good actions, decrease bad ones
4. **Clip** the update so policy doesn't change too much in one step

### Loss Function
```
L_CLIP = E[min(r_t * A_t, clip(r_t, 1-ε, 1+ε) * A_t)]

where r_t = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)   # probability ratio
      ε = 0.2 (typical)                           # clip range
      A_t = advantage estimate (GAE)
```

### Key Hyperparameters (Swift's Values)
| Param | Swift Value | Description |
|-------|------------|-------------|
| Learning rate | 3e-4 | Adam optimizer |
| Clip range ε | 0.2 | Policy update clipping |
| n_steps | 1500 | Steps per rollout (= episode length) |
| Batch size | varies | Mini-batch size for updates |
| n_epochs | 10 | PPO epochs per rollout |
| γ (gamma) | 0.99 | Discount factor |
| λ (GAE lambda) | 0.95 | GAE smoothing |
| Entropy coef | 0.01 | Exploration bonus |
| Parallel envs | 100 | Simultaneous rollouts |
| Total steps | 1e8 | Total environment interactions |

### SB3 Implementation
```python
from stable_baselines3 import PPO

model = PPO(
    "MlpPolicy",
    env,
    learning_rate=3e-4,
    n_steps=1500,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,
    policy_kwargs=dict(
        net_arch=[128, 128],                    # 2-layer MLP
        activation_fn=torch.nn.LeakyReLU,       # LeakyReLU like Swift
    ),
    verbose=1,
    tensorboard_log="./logs/",
)
model.learn(total_timesteps=10_000_000)
```

---

## 3. Reward Engineering (The #1 Differentiator)

### Swift Reward Function
```
r_t = b1 * r_prog + b2 * r_perc + b3 * r_cmd - b4 * r_crash
```

| Term | Formula | Purpose |
|------|---------|---------|
| `r_prog` | `(d_{t-1} - d_t) / d_max` | Progress toward next gate center. Dense, guides agent. |
| `r_perc` | `exp(λ * Δ_cam)` | Keep next gate in camera FOV. Prevents losing track of gate. |
| `r_cmd` | `‖ω‖² + ‖Δa‖²` | Penalize high body rates and action changes. Smoothness. |
| `r_crash` | `-5.0 + terminate` | Binary crash penalty. Episode ends. |
| `r_gate` | `+10.0` | Bonus for passing through gate. Sparse but critical. |

### Reward Design Principles
1. **Dense > Sparse:** Agent needs continuous signal. Distance-to-gate gives gradient.
2. **Progress reward is primary:** Must reward getting closer to next gate.
3. **Gate bonus is large:** Clear signal that passing gates is the objective.
4. **Smoothness penalty prevents oscillation:** Without it, agent learns jerky, crashy behavior.
5. **Crash penalty terminates:** Forces agent to learn survival before speed.
6. **Perception term is optional for sim:** Only needed if camera FOV matters.

### Common Reward Mistakes
- Too much crash penalty → agent learns to hover safely, never races
- No smoothness penalty → agent oscillates, clips gates, crashes
- Reward for speed instead of progress → agent flies fast into walls
- Gate bonus too small → agent ignores gates, just flies forward

### MonoRace Additions
- **Off-center crossing penalty:** Encourages precise gate traversal
- **Low throttle penalty:** Prevents the agent from "coasting"
- **Motor command change penalty:** Smoother direct motor outputs

---

## 4. Observation Space Design

### Swift (31D State Vector)
```python
observation = np.concatenate([
    position,           # [x, y, z]         (3)
    velocity,           # [vx, vy, vz]      (3)
    rotation_matrix,    # flattened 3x3      (9)  — or quaternion (4)
    gate_corners,       # 4 corners × 3D    (12) — relative to drone
    previous_action,    # [T, ωx, ωy, ωz]   (4)
])  # Total: 31D
```

### Why Rotation Matrix Instead of Euler Angles?
- Euler angles have gimbal lock (singularity at ±90° pitch)
- Quaternions are compact (4D) but have sign ambiguity (q and -q represent same rotation)
- Rotation matrix (9D) is redundant but smooth, no singularities
- Swift uses rotation matrix. MonoRace uses quaternion.

### Key Design Choices
1. **Gate info should be relative to drone, not world frame** — invariant to drone position
2. **Include previous action** — helps policy learn smooth transitions
3. **Next 1-2 gates, not all gates** — keeps observation compact
4. **Normalize everything** — position, velocity, rotation all in reasonable ranges

---

## 5. Sim-to-Real Transfer

### Method Comparison
| Method | Data Needed | Accuracy | Engineering | For Phase 1? |
|--------|------------|----------|-------------|--------------|
| **Domain Randomization** | None | Medium | Low | Yes (sim-to-sim) |
| **Residual Models (Swift)** | ~50s real flight | High | Medium | No (no real drone) |
| **System ID + Selective DR** | Calibration data | High | Medium | Partially |
| **World Model (DreamerV3)** | None | Medium-High | Low | Yes |

### Domain Randomization Best Practices (for competition sim-to-sim)
```python
# Randomize these (10-20% range for robustness):
mass_range = [0.9 * m, 1.1 * m]
inertia_range = [0.85 * J, 1.15 * J]
motor_constant_range = [0.85 * k, 1.15 * k]
drag_coeff_range = [0.8 * D, 1.2 * D]

# DON'T randomize too aggressively:
# 30%+ randomization = robust but slow policies
# 10% = sweet spot for speed + robustness
```

### Key Finding (SimpleFlight, 2025)
> SysID for what you CAN measure (mass, inertia). Domain randomization for what you CAN'T (thrust coefficient, aerodynamic effects).

---

## 6. Curriculum Learning

### Why It Matters
- Cold-start RL on a hard racing track → agent crashes immediately → no learning signal
- Start easy, gradually increase difficulty → agent bootstraps from easy wins

### Curriculum Dimensions
```python
curriculum = {
    "gate_size":     [2.0, 1.5, 1.0, 0.75],  # meters, wide → tight
    "max_speed":     [3.0, 5.0, 8.0, 12.0],   # m/s, slow → fast
    "gate_count":    [2, 4, 6, 8],             # few → many
    "track_complexity": ["straight", "L-turn", "hairpin", "full_circuit"],
    "init_noise":    [0.1, 0.3, 0.5, 1.0],    # initial position randomization
}

# Advance to next level when success_rate > 0.8
```

### Implementation Pattern
```python
class CurriculumCallback(BaseCallback):
    def _on_step(self):
        if self.num_timesteps % eval_freq == 0:
            success_rate = evaluate_policy(self.model, eval_env)
            if success_rate > 0.8:
                self.training_env.increase_difficulty()
```

---

## 7. Architecture Comparison

### Swift vs MonoRace vs Dream to Fly

| Aspect | Swift | MonoRace | Dream to Fly |
|--------|-------|----------|-------------|
| **Observation** | 31D state | 24D state | 64×64 RGB |
| **Action** | Thrust + body rates | Motor commands | Thrust + body rates |
| **Algorithm** | PPO | PPO | DreamerV3 |
| **Policy** | MLP 128-128 | MLP 64-64-64 | MLP 768-768-768-768 |
| **Control freq** | ~100 Hz | 500 Hz | ~50 Hz |
| **Training time** | 50 min | ~hours | 240 hours |
| **Peak speed** | ~22 m/s | 28 m/s | ~15 m/s |
| **Sim-to-real** | Residual models | Domain randomization | World model |
| **Winner of** | Nature 2023 | A2RL 2025 | N/A (research) |

### Recommendation for AI Grand Prix Phase 1 (Virtual)
1. **If state-based:** PPO + MLP (Swift-like). Fast to train, proven.
2. **If pixel-based:** DreamerV3. Slower but handles vision natively.
3. **Hedge:** Build state-based pipeline first. Add vision branch later if needed.

---

## 8. Competition Strategy

### What Separates Winners from Participants
1. **Reward engineering** — Iterate on reward weights 100x. This matters more than algorithm choice.
2. **Multiple policy variants** — Train fast/aggressive and slow/reliable versions. Pick per track.
3. **Time-optimal reference** — Pre-compute with TOGT. Use for reward shaping.
4. **Action space choice** — Test motor commands vs thrust+rates. MonoRace won with motor commands.
5. **Training scale** — More parallel envs = faster iteration = more experiments = better policy.
6. **Evaluation rigor** — Lap time mean AND variance. Consistent > occasionally fast.
