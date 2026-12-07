"""Custom anti-gravity 1D vertical physics and NumPy RK4 trajectory simulator."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class AntiGravityConfig:
    """Parameters defining the custom 1D vertical anti-gravity acceleration profile.

    Zones (from bottom to ceiling):
    - Floor cushion (y < floor_altitude): smooth upward repulsion near y = 0.
    - Normal gravity (floor_altitude < y < lift_altitude): downward gravity (-g).
    - Anti-gravity lift (lift_altitude < y < ceiling_altitude): upward net lift.
    - Ceiling pull (y > ceiling_altitude): strong downward pull back toward center.
    """

    gravity: float = 9.81
    lift_altitude: float = 5.0
    lift_accel: float = 16.0
    lift_sharpness: float = 2.0
    ceiling_altitude: float = 15.0
    ceiling_pull: float = 22.0
    ceiling_sharpness: float = 2.0
    floor_altitude: float = 0.8
    floor_repulsion: float = 32.0
    floor_sharpness: float = 3.5
    drag_coeff: float = 0.12


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    """Numerically stable logistic sigmoid for NumPy scalars and arrays."""
    x_clipped = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


def acceleration(
    y: np.ndarray | float,
    v: np.ndarray | float,
    config: AntiGravityConfig = AntiGravityConfig(),
) -> np.ndarray | float:
    """Compute vertical acceleration a(y, v) under the custom anti-gravity profile."""
    lift_gate = _sigmoid(config.lift_sharpness * (y - config.lift_altitude))
    ceiling_gate = _sigmoid(config.ceiling_sharpness * (y - config.ceiling_altitude))
    floor_gate = _sigmoid(-config.floor_sharpness * (y - config.floor_altitude))

    return (
        -config.gravity
        + config.lift_accel * lift_gate
        - config.ceiling_pull * ceiling_gate
        + config.floor_repulsion * floor_gate
        - config.drag_coeff * v
    )


def simulate_trajectory(
    y0: float,
    v0: float,
    t_eval: np.ndarray,
    config: AntiGravityConfig = AntiGravityConfig(),
    substeps: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate vertical position y(t) and velocity v(t) with 4th-order Runge-Kutta."""
    if t_eval.ndim != 1 or len(t_eval) < 2:
        raise ValueError("t_eval must be a 1D array with at least two time points.")
    if substeps < 1:
        raise ValueError("substeps must be >= 1.")

    y_out = np.empty_like(t_eval, dtype=np.float64)
    v_out = np.empty_like(t_eval, dtype=np.float64)
    y = float(y0)
    v = float(v0)
    y_out[0] = y
    v_out[0] = v

    for idx in range(len(t_eval) - 1):
        dt_total = float(t_eval[idx + 1] - t_eval[idx])
        h = dt_total / substeps
        for _ in range(substeps):
            k1_y = v
            k1_v = float(acceleration(y, v, config))

            y2 = y + 0.5 * h * k1_y
            v2 = v + 0.5 * h * k1_v
            k2_y = v2
            k2_v = float(acceleration(y2, v2, config))

            y3 = y + 0.5 * h * k2_y
            v3 = v + 0.5 * h * k2_v
            k3_y = v3
            k3_v = float(acceleration(y3, v3, config))

            y4 = y + h * k3_y
            v4 = v + h * k3_v
            k4_y = v4
            k4_v = float(acceleration(y4, v4, config))

            y += (h / 6.0) * (k1_y + 2.0 * k2_y + 2.0 * k3_y + k4_y)
            v += (h / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)

        y_out[idx + 1] = y
        v_out[idx + 1] = v

    return y_out, v_out


def generate_dataset(
    num_trajectories: int = 500,
    t_max: float = 6.0,
    num_steps: int = 101,
    y0_range: tuple[float, float] = (1.0, 17.0),
    v0_range: tuple[float, float] = (-6.0, 8.0),
    config: AntiGravityConfig = AntiGravityConfig(),
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate synthetic anti-gravity trajectories using NumPy."""
    rng = np.random.default_rng(seed)
    t_eval = np.linspace(0.0, t_max, num_steps, dtype=np.float64)
    y0_all = rng.uniform(y0_range[0], y0_range[1], size=num_trajectories)
    v0_all = rng.uniform(v0_range[0], v0_range[1], size=num_trajectories)

    y_traj = np.empty((num_trajectories, num_steps), dtype=np.float64)
    v_traj = np.empty((num_trajectories, num_steps), dtype=np.float64)

    for i in range(num_trajectories):
        y_traj[i], v_traj[i] = simulate_trajectory(
            float(y0_all[i]),
            float(v0_all[i]),
            t_eval,
            config=config,
        )

    return {
        "t_eval": t_eval,
        "y0": y0_all,
        "v0": v0_all,
        "y": y_traj,
        "v": v_traj,
    }
