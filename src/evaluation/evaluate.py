"""
Evaluate a trained PPO agent on gate racing.

Usage:
    python src/evaluation/evaluate.py --model checkpoints/best_model.zip
    python src/evaluation/evaluate.py --model checkpoints/best_model.zip --episodes 50 --render
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.envs.gate_racing_env import GateRacingEnv


def evaluate(model_path, episodes=20, render=False):
    """Evaluate a trained model and report metrics."""
    model = PPO.load(model_path)

    env = GateRacingEnv(render_mode="human" if render else None)

    results = {
        "gates_passed": [],
        "laps": [],
        "episode_reward": [],
        "episode_length": [],
        "max_speed": [],
        "crashed": [],
    }

    for ep in range(episodes):
        obs, info = env.reset()
        total_reward = 0
        steps = 0
        max_speed = 0
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            max_speed = max(max_speed, info.get("speed", 0))
            done = terminated or truncated

        results["gates_passed"].append(info.get("gates_passed", 0))
        results["laps"].append(info.get("laps", 0))
        results["episode_reward"].append(total_reward)
        results["episode_length"].append(steps)
        results["max_speed"].append(max_speed)
        results["crashed"].append(terminated)

    env.close()

    # Print results
    print(f"\n{'='*50}")
    print(f"Evaluation Results ({episodes} episodes)")
    print(f"{'='*50}")
    print(f"  Gates passed:    {np.mean(results['gates_passed']):.1f} +/- {np.std(results['gates_passed']):.1f}")
    print(f"  Laps completed:  {np.mean(results['laps']):.1f} +/- {np.std(results['laps']):.1f}")
    print(f"  Episode reward:  {np.mean(results['episode_reward']):.1f} +/- {np.std(results['episode_reward']):.1f}")
    print(f"  Episode length:  {np.mean(results['episode_length']):.0f} +/- {np.std(results['episode_length']):.0f}")
    print(f"  Max speed:       {np.mean(results['max_speed']):.1f} +/- {np.std(results['max_speed']):.1f} m/s")
    print(f"  Crash rate:      {np.mean(results['crashed']):.1%}")
    print(f"  Completion rate: {np.mean([g >= 4 for g in results['gates_passed']]):.1%}")
    print(f"{'='*50}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to trained model .zip")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    evaluate(args.model, args.episodes, args.render)
