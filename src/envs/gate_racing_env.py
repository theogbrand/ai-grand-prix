"""
Gate Racing Environment — wraps gym-pybullet-drones with racing gates and Swift-style rewards.

Observation (31D):
  - position (3), velocity (3), rotation matrix (9), angular velocity (3)
  - next gate relative position (3), next gate relative corners (8 or 12)
  - previous action (4)

Action (4D):
  - collective thrust (normalized) + body rates [roll_rate, pitch_rate, yaw_rate]

Reward (Swift-style dense):
  - progress toward gate + gate passage bonus + smoothness penalty - crash penalty
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces


# Default gate layout: a simple oval track with 4 gates
DEFAULT_GATES = np.array([
    [2.0, 0.0, 1.0],    # Gate 0: forward
    [2.0, 2.0, 1.0],    # Gate 1: right turn
    [0.0, 2.0, 1.0],    # Gate 2: back
    [0.0, 0.0, 1.0],    # Gate 3: left turn (back to start)
])

DEFAULT_GATE_YAWS = np.array([0.0, np.pi / 2, np.pi, -np.pi / 2])  # facing directions

# Reward weights (Swift-inspired, tunable)
REWARD_DEFAULTS = {
    "progress_weight": 1.0,       # b1: reward for getting closer to gate
    "gate_bonus": 10.0,           # b2: bonus for passing through gate
    "perception_weight": 0.1,     # b3: keep gate in FOV (optional in sim)
    "smoothness_weight": 0.01,    # b4: penalize high body rates
    "action_change_weight": 0.01, # b5: penalize action changes
    "crash_penalty": 5.0,         # b6: penalty for crash (episode terminates)
    "time_penalty": 0.001,        # b7: small per-step penalty to encourage speed
}

# Curriculum levels
CURRICULUM_LEVELS = [
    {"gate_size": 1.5, "max_speed": 5.0,  "init_noise": 0.1},   # Easy
    {"gate_size": 1.2, "max_speed": 8.0,  "init_noise": 0.3},   # Medium
    {"gate_size": 1.0, "max_speed": 12.0, "init_noise": 0.5},   # Hard
    {"gate_size": 0.75, "max_speed": 15.0, "init_noise": 0.8},  # Expert
]


class GateRacingEnv(gym.Env):
    """Drone gate racing environment with Swift-style observation/reward.

    This environment wraps a quadrotor simulator (gym-pybullet-drones)
    and adds gate racing logic, reward shaping, and curriculum learning.

    To use: install gym-pybullet-drones, then:
        env = GateRacingEnv()
        obs, info = env.reset()
        obs, reward, terminated, truncated, info = env.step(action)
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        gate_positions=None,
        gate_yaws=None,
        gate_size=1.0,
        max_steps=1500,
        reward_weights=None,
        curriculum_level=0,
        domain_randomization=False,
        dr_range=0.1,  # 10% randomization
        render_mode=None,
    ):
        super().__init__()

        self.gate_positions = gate_positions if gate_positions is not None else DEFAULT_GATES.copy()
        self.gate_yaws = gate_yaws if gate_yaws is not None else DEFAULT_GATE_YAWS.copy()
        self.gate_size = gate_size
        self.num_gates = len(self.gate_positions)
        self.max_steps = max_steps
        self.render_mode = render_mode

        # Reward
        self.reward_weights = {**REWARD_DEFAULTS, **(reward_weights or {})}

        # Curriculum
        self.curriculum_level = curriculum_level
        self._apply_curriculum(curriculum_level)

        # Domain randomization
        self.domain_randomization = domain_randomization
        self.dr_range = dr_range

        # Observation space: 31D (Swift-like)
        #   position(3) + velocity(3) + rotation_matrix(9) + angular_vel(3)
        #   + relative_gate_pos(3) + relative_gate_corners(6) + prev_action(4)
        self.obs_dim = 31
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )

        # Action space: 4D [thrust, roll_rate, pitch_rate, yaw_rate] normalized to [-1, 1]
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(4,), dtype=np.float32
        )

        # Internal state (will be set by _init_sim or reset)
        self._sim = None
        self._step_count = 0
        self._current_gate = 0
        self._gates_passed = 0
        self._prev_action = np.zeros(4)
        self._prev_dist_to_gate = None
        self._laps_completed = 0

        # Drone physical params (nominal, randomized if DR enabled)
        self._mass = 0.027        # kg (Crazyflie default)
        self._arm_length = 0.0397 # m
        self._max_thrust = 0.6    # N (total)

    def _apply_curriculum(self, level):
        """Apply curriculum difficulty level."""
        level = min(level, len(CURRICULUM_LEVELS) - 1)
        cfg = CURRICULUM_LEVELS[level]
        self.gate_size = cfg["gate_size"]
        self._max_speed = cfg["max_speed"]
        self._init_noise = cfg["init_noise"]

    def _init_sim(self):
        """Initialize the PyBullet drone simulator.

        Replace this method body with actual gym-pybullet-drones initialization
        once the package is installed.
        """
        try:
            from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
            from gym_pybullet_drones.utils.enums import DroneModel, Physics, ActionType, ObservationType

            self._sim = CtrlAviary(
                drone_model=DroneModel.CF2X,
                num_drones=1,
                physics=Physics.PYB,
                pyb_freq=240,
                ctrl_freq=48,
                gui=(self.render_mode == "human"),
                obs=ObservationType.KIN,
                act=ActionType.RPM,
            )
        except ImportError:
            # Fallback: simple dynamics model for development without gym-pybullet-drones
            self._sim = None
            self._state = {
                "pos": np.array([0.0, 0.0, 1.0]),
                "vel": np.zeros(3),
                "rot": np.eye(3),
                "ang_vel": np.zeros(3),
            }

    def _randomize_dynamics(self):
        """Apply domain randomization to physics params."""
        if not self.domain_randomization:
            return
        r = self.dr_range
        self._mass *= np.random.uniform(1 - r, 1 + r)
        self._max_thrust *= np.random.uniform(1 - r, 1 + r)

    def _get_drone_state(self):
        """Get current drone state from simulator.

        Returns: dict with pos(3), vel(3), rot(3x3), ang_vel(3)
        """
        if self._sim is not None:
            obs = self._sim._getDroneStateVector(0)
            return {
                "pos": obs[0:3],
                "vel": obs[10:13],
                "rot": np.array(self._sim._p.getMatrixFromQuaternion(obs[3:7])).reshape(3, 3),
                "ang_vel": obs[13:16],
            }
        return self._state

    def _compute_observation(self):
        """Build the 31D observation vector (Swift-style)."""
        state = self._get_drone_state()
        pos = state["pos"]
        vel = state["vel"]
        rot = state["rot"].flatten()  # 9D
        ang_vel = state["ang_vel"]

        # Relative gate info
        gate_pos = self.gate_positions[self._current_gate]
        rel_gate = gate_pos - pos  # 3D relative position

        # Gate corner offsets (simplified: 2 corners defining the gate plane)
        yaw = self.gate_yaws[self._current_gate]
        half = self.gate_size / 2
        corner_offsets = np.array([
            [np.cos(yaw) * half, np.sin(yaw) * half, half],
            [-np.cos(yaw) * half, -np.sin(yaw) * half, -half],
        ]).flatten()  # 6D

        obs = np.concatenate([
            pos,                   # 3
            vel,                   # 3
            rot,                   # 9
            ang_vel,               # 3
            rel_gate,              # 3
            corner_offsets,        # 6
            self._prev_action,     # 4
        ]).astype(np.float32)      # Total: 31D

        return obs

    def _check_gate_passage(self, pos):
        """Check if drone passed through the current gate (Swift method).

        Transforms drone position to gate's local frame.
        Gate is passed when the forward component exceeds threshold.
        """
        gate_pos = self.gate_positions[self._current_gate]
        yaw = self.gate_yaws[self._current_gate]

        # Transform position to gate frame
        rel = pos - gate_pos
        # Rotate by negative gate yaw to get gate-local coordinates
        cos_y, sin_y = np.cos(-yaw), np.sin(-yaw)
        local_x = rel[0] * cos_y - rel[1] * sin_y  # forward through gate
        local_y = rel[0] * sin_y + rel[1] * cos_y  # lateral
        local_z = rel[2]                             # vertical

        # Passed: forward > threshold AND within gate aperture
        half = self.gate_size / 2
        return (local_x > 0.05
                and abs(local_y) < half
                and abs(local_z) < half)

    def _check_crash(self, pos):
        """Check for crash (ground, out of bounds, etc.)."""
        if pos[2] < 0.05:  # ground
            return True
        if np.any(np.abs(pos) > 10.0):  # out of arena
            return True
        return False

    def _compute_reward(self, pos, vel, ang_vel, action):
        """Compute Swift-style dense reward."""
        w = self.reward_weights
        reward = 0.0

        # 1. Progress toward gate (dense)
        dist_to_gate = np.linalg.norm(pos - self.gate_positions[self._current_gate])
        if self._prev_dist_to_gate is not None:
            progress = self._prev_dist_to_gate - dist_to_gate
            reward += w["progress_weight"] * progress
        self._prev_dist_to_gate = dist_to_gate

        # 2. Gate passage bonus (sparse)
        if self._check_gate_passage(pos):
            reward += w["gate_bonus"]
            self._current_gate = (self._current_gate + 1) % self.num_gates
            self._gates_passed += 1
            self._prev_dist_to_gate = np.linalg.norm(
                pos - self.gate_positions[self._current_gate]
            )
            if self._current_gate == 0:
                self._laps_completed += 1

        # 3. Smoothness penalty (body rates)
        reward -= w["smoothness_weight"] * np.linalg.norm(ang_vel) ** 2

        # 4. Action change penalty
        reward -= w["action_change_weight"] * np.linalg.norm(action - self._prev_action) ** 2

        # 5. Time penalty (encourage speed)
        reward -= w["time_penalty"]

        # 6. Crash penalty
        if self._check_crash(pos):
            reward -= w["crash_penalty"]

        return reward

    def _step_sim(self, action):
        """Step the physics simulation with the given action.

        Action: [thrust, roll_rate, pitch_rate, yaw_rate] in [-1, 1]
        """
        if self._sim is not None:
            # Convert normalized action to RPMs for gym-pybullet-drones
            # Thrust [-1,1] → [0, max_thrust], body rates [-1,1] → [-max_rate, max_rate]
            thrust = (action[0] + 1) / 2 * self._max_thrust
            # Simplified: convert thrust+rates to per-motor RPMs
            # This is a placeholder — proper mixing requires the motor model
            base_rpm = np.sqrt(thrust / (4 * 3.16e-10))  # KF constant
            rpms = np.full(4, base_rpm)
            self._sim.step(rpms.reshape(1, 4))
        else:
            # Simple Euler integration for development without simulator
            dt = 1 / 48  # 48 Hz control
            thrust = (action[0] + 1) / 2 * self._max_thrust / self._mass
            body_rates = action[1:4] * 10.0  # scale to rad/s

            acc = np.array([0, 0, thrust - 9.81])  # simplified: no rotation
            self._state["vel"] += acc * dt
            self._state["pos"] += self._state["vel"] * dt
            self._state["ang_vel"] = body_rates

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self._step_count = 0
        self._current_gate = 0
        self._gates_passed = 0
        self._prev_action = np.zeros(4)
        self._prev_dist_to_gate = None
        self._laps_completed = 0

        # Randomize dynamics
        self._randomize_dynamics()

        # Initialize simulator
        if self._sim is None:
            self._init_sim()

        # Reset drone to near first gate with some noise
        start_pos = self.gate_positions[0].copy()
        start_pos[2] = 1.0  # hover height
        start_pos[:2] -= 0.5  # slightly behind first gate
        if hasattr(self, "_init_noise"):
            start_pos += self.np_random.uniform(-self._init_noise, self._init_noise, 3)

        if self._sim is None:
            self._state = {
                "pos": start_pos,
                "vel": np.zeros(3),
                "rot": np.eye(3),
                "ang_vel": np.zeros(3),
            }

        self._prev_dist_to_gate = np.linalg.norm(
            start_pos - self.gate_positions[0]
        )

        obs = self._compute_observation()
        info = {"gates_passed": 0, "laps": 0, "current_gate": 0}
        return obs, info

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        self._step_count += 1

        # Step physics
        self._step_sim(action)

        # Get state
        state = self._get_drone_state()
        pos, vel, ang_vel = state["pos"], state["vel"], state["ang_vel"]

        # Compute reward
        reward = self._compute_reward(pos, vel, ang_vel, action)

        # Check termination
        terminated = self._check_crash(pos)
        truncated = self._step_count >= self.max_steps

        # Store previous action
        self._prev_action = action.copy()

        obs = self._compute_observation()
        info = {
            "gates_passed": self._gates_passed,
            "laps": self._laps_completed,
            "current_gate": self._current_gate,
            "dist_to_gate": self._prev_dist_to_gate,
            "speed": np.linalg.norm(vel),
        }

        return obs, reward, terminated, truncated, info

    def increase_difficulty(self):
        """Advance curriculum to next level."""
        self.curriculum_level = min(
            self.curriculum_level + 1, len(CURRICULUM_LEVELS) - 1
        )
        self._apply_curriculum(self.curriculum_level)

    def render(self):
        if self.render_mode == "human" and self._sim is not None:
            pass  # PyBullet GUI handles rendering
        return None

    def close(self):
        if self._sim is not None:
            self._sim.close()
