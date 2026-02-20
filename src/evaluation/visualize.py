"""
Visualize a trained agent's trajectory through the gate course.

Usage:
    python src/evaluation/visualize.py --model checkpoints/best_model.zip
    python src/evaluation/visualize.py --model checkpoints/best_model.zip --save trajectory.png
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.envs.gate_racing_env import GateRacingEnv, DEFAULT_GATES


def collect_trajectory(model, env):
    """Run one episode and collect the trajectory."""
    obs, _ = env.reset()
    positions, velocities, actions = [], [], []
    done = False

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        state = env._get_drone_state()
        positions.append(state["pos"].copy())
        velocities.append(state["vel"].copy())
        actions.append(action.copy())
        done = terminated or truncated

    return {
        "positions": np.array(positions),
        "velocities": np.array(velocities),
        "actions": np.array(actions),
        "info": info,
    }


def plot_trajectory(traj, gates=None, save_path=None):
    """Plot 3D trajectory with gates."""
    pos = traj["positions"]
    vel = np.linalg.norm(traj["velocities"], axis=1)
    gates = gates if gates is not None else DEFAULT_GATES

    fig = plt.figure(figsize=(14, 5))

    # 3D trajectory
    ax1 = fig.add_subplot(131, projection="3d")
    sc = ax1.scatter(pos[:, 0], pos[:, 1], pos[:, 2], c=vel, cmap="coolwarm", s=2)
    for i, g in enumerate(gates):
        ax1.scatter(*g, c="red", s=100, marker="D", zorder=5)
        ax1.text(g[0], g[1], g[2] + 0.2, f"G{i}", fontsize=8, ha="center")
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_zlabel("Z")
    ax1.set_title("3D Trajectory")
    plt.colorbar(sc, ax=ax1, label="Speed (m/s)", shrink=0.6)

    # Top-down view
    ax2 = fig.add_subplot(132)
    ax2.scatter(pos[:, 0], pos[:, 1], c=vel, cmap="coolwarm", s=2)
    for i, g in enumerate(gates):
        ax2.scatter(g[0], g[1], c="red", s=100, marker="D", zorder=5)
        ax2.annotate(f"G{i}", (g[0], g[1]), textcoords="offset points", xytext=(5, 5))
    ax2.set_xlabel("X")
    ax2.set_ylabel("Y")
    ax2.set_title("Top-Down View")
    ax2.set_aspect("equal")
    ax2.grid(True, alpha=0.3)

    # Speed and actions over time
    ax3 = fig.add_subplot(133)
    t = np.arange(len(vel)) / 48  # assume 48Hz
    ax3.plot(t, vel, label="Speed", linewidth=1.5)
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Speed (m/s)")
    ax3.set_title("Speed Profile")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved to {save_path}")
    else:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--save", default=None, help="Save figure to path")
    args = parser.parse_args()

    model = PPO.load(args.model)
    env = GateRacingEnv()
    traj = collect_trajectory(model, env)

    print(f"Gates passed: {traj['info'].get('gates_passed', 0)}")
    print(f"Laps: {traj['info'].get('laps', 0)}")
    print(f"Max speed: {np.max(np.linalg.norm(traj['velocities'], axis=1)):.1f} m/s")
    print(f"Steps: {len(traj['positions'])}")

    plot_trajectory(traj, save_path=args.save)
    env.close()
