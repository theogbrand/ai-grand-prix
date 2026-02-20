# Drone Racing AI — Anduril AI Grand Prix

## Project Overview
AI agent for autonomous drone racing. Phase 1 target: virtual qualifier on DCL simulation platform (April-June 2026).

## Architecture
- **Algorithm:** PPO (Proximal Policy Optimization) via Stable-Baselines3
- **Policy:** 2-layer MLP, 128 neurons/layer, LeakyReLU (Swift architecture)
- **Observation:** ~31D state vector (drone state + gate positions + previous action)
- **Action:** 4D (collective thrust + body rates)
- **Reward:** Swift-style dense reward (progress + gate bonus + perception + smoothness - crash)

## Project Structure
- `src/envs/` — Custom Gymnasium environments
- `src/training/` — Training scripts and configs
- `src/evaluation/` — Evaluation and visualization
- `src/utils/` — Shared utilities
- `docs/` — Research papers and notes
- `configs/` — Training hyperparameter configs

## Dev Commands
- `source .venv/bin/activate` — Activate venv
- `python src/training/train.py` — Train PPO agent
- `python src/evaluation/evaluate.py` — Evaluate trained agent
- `python src/evaluation/visualize.py` — Visualize with GUI

## Key Dependencies
- gym-pybullet-drones (simulator)
- stable-baselines3 (RL algorithms)
- gymnasium (env interface)
- torch (neural networks)
- numpy

## Package Manager
Uses `uv` for Python package management.

## Learned User Preferences

## Learned Workspace Facts
