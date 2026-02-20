# Swift Implementation Notes (from Official Pseudocode)

The ETH Zurich team released pseudocode alongside the Nature paper. Here are the key implementation details extracted from it.

**Source:** `docs/swift-pseudocode/` (extracted from `eth-zurich-deep-rl-drone-racing.zip`)

---

## Architecture Overview

Three modules:
1. **Gate Detector** (`gate_detector/`) — U-Net CNN, detects gate corners in camera images
2. **Drift Estimator** (`drift_estimator/`) — Kalman filter fusing VIO + gate detections
3. **Swift Policy** (`swift_policy/`) — PPO-trained MLP control policy

---

## Gate Representation

From `swift_policy/utils/types/gate.py`:

```python
class Gate:
    def __init__(self, pos, att, size=1.45):  # 1.45m gate size!
        # pos: 3D position of gate center
        # att: quaternion orientation
        # size: gate width/height in meters

    def getCorners(self):
        # Returns 4 corners: top-left, top-right, bottom-right, bottom-left
        # Each corner is a 3D point

    def is_passed(self, pos):
        # Gate passage check: transform drone pos to gate frame
        # Passed when x-component (forward through gate) > 0.05m
        return self.att.inverse.rotate(pos - self.pos)[0] > 0.05
```

**Key insight:** Gate passage is checked by transforming the drone position into the gate's local frame. If the forward component (x) exceeds 0.05m, the drone has passed through. This is more robust than distance-based checking.

---

## Track Layout

From `swift_policy/utils/types/track.py`:

- Tracks are defined in YAML with gate positions and rotations
- Gate size: **1.45m** (default)
- Each gate has position (3D) + rotation (quaternion)
- Loaded from YAML format:
```yaml
gates:
  N: 7  # number of gates
  Gate1:
    position: [x, y, z]
    rotation: [qw, qx, qy, qz]
  Gate2: ...
```

---

## Environment

From `swift_policy/environments/Quad3dEnvCPPVec.py`:

- Uses Agilicious quadrotor simulator (C++ with OpenMP parallelization)
- **N=100 quadrotors simulated simultaneously** using OpenMP
- Based on the agilicious stack: https://github.com/uzh-rpg/agilicious
- Batched environment (all 100 agents step together)
- Reset: initializes at start podium OR random gate on track

---

## Training Pipeline

From `swift_policy/core/quad_learner.py`:

```
1. Create collect_env (100 parallel agents) + eval_env
2. Create PPO agent
3. Main training loop:
   a. Collect N steps from all 100 agents
   b. Run K PPO update steps on collected data
   c. Every M iterations: evaluate greedy policy
   d. Clear replay buffer (on-policy)
```

Uses TF-Agents library (not SB3). But the algorithm is standard PPO.

---

## Residual Sim-to-Real Transfer

### Dynamics Residuals (from `adaptation_utils.py`)

- **k-NN regression** with k=5, uniform weights
- Features: drone state + commanded actions
- Labels: residual forces (observed - simulated)
- Saved as pickle files, loaded by training env during fine-tuning

### Observation Residuals

- **9 independent Gaussian Process regressors** (one per state dimension):
  - 3 for position (px, py, pz)
  - 3 for velocity (vx, vy, vz)
  - 3 for attitude (attx, atty, attz)
- Kernel: sum of 3 RBF kernels at different lengthscales
  ```
  kernel = ConstantKernel(1.0) * RBF(1.0)
         + ConstantKernel(0.2) * RBF(0.5)
         + ConstantKernel(0.1) * RBF(0.01)
  ```
- GP alpha (noise): 0.05 for position, 0.1 for velocity, 0.001 for attitude
- n_restarts_optimizer: 3
- After fitting: sample realizations from posterior to augment training data

---

## Utility Functions

From `swift_policy/utils/utils.py`:

- `transform_to_world_frame(att, vec)` — quaternion rotation of body-frame vector to world
- `transform_to_body_frame(att, vec)` — inverse quaternion rotation
- `quat_multiply(q, r)` — quaternion multiplication
- `quat_transpose(quat_in)` — quaternion conjugate (for inverse rotation)
- Gate passage detection uses transform to gate's body frame, checking forward axis

---

## Key Takeaways for Our Implementation

1. **Gate passage = transform to gate frame, check forward axis > 0.05m** (not distance-based)
2. **100 parallel environments** accelerate PPO training dramatically
3. **Gate size is 1.45m** in the real competition — our curriculum should target this
4. **TF-Agents used originally** — we're using SB3 which is equivalent
5. **Residual models are NOT needed for Phase 1** (virtual only) — but domain randomization is
6. **The GP kernel structure** (3 RBF lengthscales) is important to save for Phase 2/3
