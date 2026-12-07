# Anti-Gravity Vertical Trajectory Predictor (PyTorch + PyCharm)

Predicts an object's vertical position $y(t)$ and velocity $v(t)$ over time under a custom non-linear **anti-gravity** acceleration profile using PyTorch and NumPy.

## Acceleration Profile
- **Floor cushion ($y < 0.5\text{ m}$):** Smooth upward repulsion near $y = 0$.
- **Normal gravity ($0.5\text{ m} < y < 5\text{ m}$):** Downward gravitational pull ($-9.81\text{ m/s}^2$).
- **Anti-gravity lift ($5\text{ m} < y < 15\text{ m}$):** Smooth upward lift ($+16.0\text{ m/s}^2$, yielding net upward acceleration).
- **Ceiling pull ($y > 15\text{ m}$):** Strong downward pull ($-22.0\text{ m/s}^2$) preventing ceiling escape, plus mild aerodynamic drag ($-0.12\,v$).

## Opening in PyCharm
1. Open `C:\Users\ARAV\.gemini\antigravity\scratch\anti_gravity_trajectory` in PyCharm (**File > Open...**).
2. Configure the Python Interpreter to use `.venv\Scripts\python.exe` (or create/sync from `requirements.txt`).
3. Use the pre-configured **Train and Plot** run configuration to execute `main.py`, or **Unit Tests** to run `tests/test_anti_gravity.py`.

## Project Layout
- `main.py`: End-to-end training, evaluation, and Matplotlib plotting entrypoint.
- `src/anti_gravity/physics.py`: Custom anti-gravity acceleration profile and NumPy RK4 simulator.
- `src/anti_gravity/dataset.py`: Trajectory-level train/val/test split and leakage-free standardization.
- `src/anti_gravity/model.py`: Residual SiLU MLP (`TrajectoryNet`) with sinusoidal time embeddings.
- `src/anti_gravity/train.py`: PyTorch `MSELoss` training loop with `AdamW` and cosine annealing.
- `src/anti_gravity/visualize.py`: Plots acceleration profile, loss curves, predicted vs. actual trajectories, and phase/parity diagnostics.
- `tests/test_anti_gravity.py`: Unit tests for physics zones, dataset splits, and model forward/backward pass.
