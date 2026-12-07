# Anti-Gravity Vertical Trajectory Predictor
 
![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Scientific%20Computing-013243?logo=numpy&logoColor=white)
![IDE](https://img.shields.io/badge/IDE-PyCharm-21D789?logo=pycharm&logoColor=white)
 
A PyTorch-based neural network that predicts an object's vertical position $y(t)$ and velocity $v(t)$ under a custom, non-linear **anti-gravity** acceleration profile. Ground-truth trajectories are generated with a NumPy RK4 integrator and used to train, validate, and test the model.
 
---
 
## Table of Contents
 
- [Overview](#overview)
- [Acceleration Profile](#acceleration-profile)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Running in PyCharm](#running-in-pycharm)
- [Testing](#testing)
 
---
 
## Overview
 
Instead of a single constant gravity, the object moves through four height-dependent zones, each with its own acceleration law. The project:
 
1. **Simulates** trajectories using a NumPy RK4 solver.
2. **Splits** data at the trajectory level, with leakage-free standardization.
3. **Trains** a residual SiLU MLP with sinusoidal time embeddings.
4. **Evaluates and visualizes** predictions against the true physics.
 
## Acceleration Profile
 
| Zone | Height range | Behavior |
|------|--------------|----------|
| **Floor cushion** | $y < 0.5\ \text{m}$ | Smooth upward repulsion near $y = 0$ |
| **Normal gravity** | $0.5\ \text{m} < y < 5\ \text{m}$ | Downward pull of $-9.81\ \text{m/s}^2$ |
| **Anti-gravity lift** | $5\ \text{m} < y < 15\ \text{m}$ | Smooth upward lift of $+16.0\ \text{m/s}^2$, giving a net upward acceleration |
| **Ceiling pull** | $y > 15\ \text{m}$ | Strong downward pull of $-22.0\ \text{m/s}^2$ to prevent ceiling escape, plus mild aerodynamic drag $-0.12\,v$ |
 
## Project Structure
 
```text
anti_gravity_trajectory/
├── main.py                       # End-to-end training, evaluation, and plotting entrypoint
├── requirements.txt              # Python dependencies
├── src/
│   └── anti_gravity/
│       ├── physics.py            # Anti-gravity acceleration profile and NumPy RK4 simulator
│       ├── dataset.py            # Trajectory-level train/val/test split, leakage-free standardization
│       ├── model.py              # TrajectoryNet: residual SiLU MLP with sinusoidal time embeddings
│       ├── train.py              # MSELoss training loop with AdamW and cosine annealing
│       └── visualize.py          # Acceleration, loss, trajectory, phase, and parity plots
└── tests/
    └── test_anti_gravity.py      # Unit tests for physics zones, dataset splits, and model passes
```
 
## Getting Started
 
### Prerequisites
 
- Python 3.x
- `pip` (or another package manager)
 
### Installation
 
```bash
# 1. Navigate to the project directory
cd anti_gravity_trajectory
 
# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
 
# 3. Install dependencies
pip install -r requirements.txt
```
 
## Usage
 
Run the full pipeline (simulate, train, evaluate, plot):
 
```bash
python main.py
```
 
This produces Matplotlib figures for:
 
- The acceleration profile
- Training and validation loss curves
- Predicted vs. actual trajectories
- Phase-space and parity diagnostics
 
## Running in PyCharm
 
1. Open the project folder via **File > Open...**.
2. Set the Python interpreter to `.venv\Scripts\python.exe`, or create/sync one from `requirements.txt`.
3. Use the pre-configured run configurations:
   - **Train and Plot**: executes `main.py`
   - **Unit Tests**: runs `tests/test_anti_gravity.py`
 
## Testing
 
```bash
python -m pytest tests/test_anti_gravity.py
```
 
The test suite covers:
 
- Physics behavior in each acceleration zone
- Trajectory-level dataset splitting
- Model forward and backward passes
 
---
 
## Model at a Glance
 
| Component | Choice |
|-----------|--------|
| Architecture | Residual MLP (`TrajectoryNet`) with SiLU activations |
| Time encoding | Sinusoidal time embeddings |
| Loss | `MSELoss` |
| Optimizer | `AdamW` |
| Scheduler | Cosine annealing |
| Ground-truth solver | NumPy RK4 |
 
