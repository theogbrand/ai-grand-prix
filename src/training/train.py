"""
PPO Training Script — Swift-style drone gate racing.

Usage:
    python src/training/train.py
    python src/training/train.py --config configs/default.yaml
    python src/training/train.py --config configs/default.yaml --seed 123
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import yaml
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.utils import set_random_seed

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.envs.gate_racing_env import GateRacingEnv


def load_config(path="configs/default.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def make_env(config, rank, seed=0):
    """Factory function for creating vectorized environments."""
    def _init():
        env = GateRacingEnv(
            gate_positions=np.array(config["gates"]["positions"]),
            gate_yaws=np.array(config["gates"]["yaws"]),
            gate_size=config["env"]["gate_size"],
            max_steps=config["env"]["max_steps"],
            reward_weights=config["reward"],
            curriculum_level=config["env"]["curriculum_start"],
            domain_randomization=config["env"]["domain_randomization"],
            dr_range=config["env"]["dr_range"],
        )
        env.reset(seed=seed + rank)
        return env
    set_random_seed(seed)
    return _init


class CurriculumCallback(BaseCallback):
    """Advances curriculum difficulty when success rate exceeds threshold."""

    def __init__(self, eval_env, threshold=0.8, eval_episodes=20, check_freq=50_000):
        super().__init__()
        self.eval_env = eval_env
        self.threshold = threshold
        self.eval_episodes = eval_episodes
        self.check_freq = check_freq
        self.current_level = 0

    def _on_step(self):
        if self.num_timesteps % self.check_freq != 0:
            return True

        # Evaluate success rate
        successes = 0
        for _ in range(self.eval_episodes):
            obs, _ = self.eval_env.reset()
            done = False
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, info = self.eval_env.step(action)
                done = terminated or truncated
            if info.get("gates_passed", 0) >= self.eval_env.num_gates:
                successes += 1

        success_rate = successes / self.eval_episodes
        self.logger.record("curriculum/success_rate", success_rate)
        self.logger.record("curriculum/level", self.current_level)

        if success_rate >= self.threshold:
            self.current_level += 1
            print(f"[Curriculum] Advancing to level {self.current_level} (success: {success_rate:.1%})")
            # Update all training environments
            for env in self.training_env.envs:
                env.increase_difficulty()
            self.eval_env.increase_difficulty()

        return True


def train(config):
    """Main training loop."""
    seed = config["training"]["seed"]
    n_envs = config["training"]["n_envs"]

    # Create directories
    os.makedirs(config["training"]["log_dir"], exist_ok=True)
    os.makedirs(config["training"]["checkpoint_dir"], exist_ok=True)

    # Create vectorized training environment
    env = SubprocVecEnv([make_env(config, i, seed) for i in range(n_envs)])
    env = VecMonitor(env)

    # Create evaluation environment
    eval_env = GateRacingEnv(
        gate_positions=np.array(config["gates"]["positions"]),
        gate_yaws=np.array(config["gates"]["yaws"]),
        gate_size=config["env"]["gate_size"],
        max_steps=config["env"]["max_steps"],
        reward_weights=config["reward"],
    )

    # Map activation function name to class
    activation_map = {
        "LeakyReLU": torch.nn.LeakyReLU,
        "ReLU": torch.nn.ReLU,
        "Tanh": torch.nn.Tanh,
    }
    activation_fn = activation_map.get(config["policy"]["activation"], torch.nn.LeakyReLU)

    # Create PPO model (Swift architecture)
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=config["ppo"]["learning_rate"],
        n_steps=config["ppo"]["n_steps"],
        batch_size=config["ppo"]["batch_size"],
        n_epochs=config["ppo"]["n_epochs"],
        gamma=config["ppo"]["gamma"],
        gae_lambda=config["ppo"]["gae_lambda"],
        clip_range=config["ppo"]["clip_range"],
        ent_coef=config["ppo"]["ent_coef"],
        vf_coef=config["ppo"]["vf_coef"],
        max_grad_norm=config["ppo"]["max_grad_norm"],
        policy_kwargs=dict(
            net_arch=config["policy"]["net_arch"],
            activation_fn=activation_fn,
        ),
        verbose=1,
        seed=seed,
        tensorboard_log=config["training"]["log_dir"],
    )

    # Callbacks
    callbacks = [
        CheckpointCallback(
            save_freq=config["training"]["save_freq"] // n_envs,
            save_path=config["training"]["checkpoint_dir"],
            name_prefix="ppo_racing",
        ),
        EvalCallback(
            eval_env,
            best_model_save_path=config["training"]["checkpoint_dir"],
            log_path=config["training"]["log_dir"],
            eval_freq=config["training"]["eval_freq"] // n_envs,
            n_eval_episodes=10,
            deterministic=True,
        ),
    ]

    if config["curriculum"]["enabled"]:
        callbacks.append(
            CurriculumCallback(
                eval_env=eval_env,
                threshold=config["curriculum"]["advance_threshold"],
                eval_episodes=config["curriculum"]["eval_episodes"],
            )
        )

    # Train
    print(f"Starting PPO training: {config['training']['total_timesteps']:,} steps")
    print(f"  Envs: {n_envs} parallel")
    print(f"  Architecture: MLP {config['policy']['net_arch']}")
    print(f"  Seed: {seed}")
    print(f"  Curriculum: {'enabled' if config['curriculum']['enabled'] else 'disabled'}")
    print(f"  Domain Randomization: {config['env']['domain_randomization']} ({config['env']['dr_range']:.0%})")

    model.learn(
        total_timesteps=config["training"]["total_timesteps"],
        callback=callbacks,
        progress_bar=True,
    )

    # Save final model
    final_path = os.path.join(config["training"]["checkpoint_dir"], "final_model")
    model.save(final_path)
    print(f"Training complete. Model saved to {final_path}")

    env.close()
    eval_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PPO drone racing agent")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.seed is not None:
        config["training"]["seed"] = args.seed

    train(config)
