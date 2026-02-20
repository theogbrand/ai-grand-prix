# Environment Setup Guide

Run these steps when you're ready to install and train.

---

## Step 1: Python Environment (uv)

```bash
cd ~/projects/drone-anduril

# Create venv with Python 3.10 (gym-pybullet-drones needs <=3.11)
uv venv --python 3.10 .venv
source .venv/bin/activate

# Install dependencies
uv pip install gymnasium stable-baselines3 torch numpy"<2.0" pybullet matplotlib pyyaml tensorboard
```

### If pybullet fails to build on Apple Silicon:
```bash
# Option A: Install via pip (sometimes has pre-built wheels)
pip install pybullet

# Option B: Install build deps first
brew install cmake
pip install pybullet --no-build-isolation

# Option C: Use conda for pybullet specifically
conda install -c conda-forge pybullet
```

---

## Step 2: Install gym-pybullet-drones

```bash
cd ~/projects/drone-anduril

# Clone the repo (used as a library, not modified)
git clone https://github.com/utiasDSL/gym-pybullet-drones.git
cd gym-pybullet-drones
pip install -e .
cd ..
```

### Verify installation:
```bash
python -c "
import gymnasium
import pybullet
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
print('All imports successful!')
env = CtrlAviary()
obs, info = env.reset()
print(f'Observation shape: {obs.shape}')
print(f'Action space: {env.action_space}')
env.close()
print('Environment works!')
"
```

---

## Step 3: Run the Default Example

```bash
# From gym-pybullet-drones directory
cd ~/projects/drone-anduril/gym-pybullet-drones
python examples/learn.py
```

This trains a PPO agent for basic hovering. Watch the tensorboard logs:
```bash
tensorboard --logdir ~/projects/drone-anduril/logs/
```

---

## Step 4: Run Our Gate Racing Environment

```bash
cd ~/projects/drone-anduril
source .venv/bin/activate

# Train the gate racing agent
python src/training/train.py

# Evaluate a trained model
python src/evaluation/evaluate.py --model checkpoints/best_model.zip

# Visualize (with PyBullet GUI)
python src/evaluation/visualize.py --model checkpoints/best_model.zip
```

---

## Step 5: Cloud GPU Setup (For Serious Training)

### Option A: Lambda Cloud
```bash
# SSH into Lambda instance
ssh ubuntu@<ip>

# Install NVIDIA drivers (usually pre-installed)
nvidia-smi

# Clone project
git clone <your-repo> && cd drone-anduril
pip install -e .

# For Flightmare (Linux + NVIDIA):
git clone https://github.com/uzh-rpg/flightmare.git
cd flightmare && pip install -e .
```

### Option B: Vast.ai (cheapest)
```bash
# Rent a RTX 3090/4090 instance
# Upload project via SCP
scp -r drone-anduril/ root@<ip>:~/
```

### GPU Training Tips
- RTX 3090: ~50 min for 1e8 PPO steps (Swift-equivalent)
- RTX 4090: ~30 min
- A100: ~20 min
- Use 100 parallel environments for PPO
- Monitor with tensorboard (remote: `ssh -L 6006:localhost:6006`)

---

## Step 6: Clone Reference Repositories

```bash
cd ~/projects/drone-anduril

# Swift-like sim2real pipeline
git clone https://github.com/uzh-rpg/sim2real_drone_racing.git

# Time-optimal trajectory planner
git clone https://github.com/FSC-Lab/TOGT-Planner.git

# DreamerV3 (if vision-based approach needed)
git clone https://github.com/danijar/dreamerv3.git
```

---

## Verification Checklist

- [ ] `python -c "import gymnasium; import pybullet; import stable_baselines3"` works
- [ ] gym-pybullet-drones default example runs
- [ ] `python src/training/train.py` starts training without errors
- [ ] TensorBoard shows reward curves increasing
- [ ] Agent can hover stably (first milestone)
- [ ] Agent navigates through 3+ waypoints (second milestone)
