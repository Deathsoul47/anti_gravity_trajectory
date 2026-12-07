"""Local HTTP server powering the Anti-Gravity Trajectory Predictor web dashboard."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import sys
import urllib.parse
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_DIR = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from anti_gravity.dataset import StandardScaler  # noqa: E402
from anti_gravity.model import TrajectoryNet, predict_trajectory  # noqa: E402
from anti_gravity.physics import AntiGravityConfig, acceleration, simulate_trajectory  # noqa: E402


class ModelEngine:
    """Holds the loaded PyTorch TrajectoryNet model and computes live simulations."""

    def __init__(self, checkpoint_path: Path) -> None:
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Trained checkpoint not found at {checkpoint_path}. Run main.py first."
            )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        cfg = ckpt["train_config"]
        self.train_cfg = cfg
        self.saved_metrics = ckpt.get("metrics", {})

        self.model = TrajectoryNet(
            hidden_dim=cfg.hidden_dim,
            num_blocks=cfg.num_blocks,
            num_time_freqs=cfg.num_time_freqs,
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        self.x_scaler = StandardScaler(mean=ckpt["x_mean"], std=ckpt["x_std"])
        self.y_scaler = StandardScaler(mean=ckpt["y_mean"], std=ckpt["y_std"])
        self.param_count = sum(p.numel() for p in self.model.parameters())

    @staticmethod
    def classify_zone(y: float) -> str:
        if y < 0.5:
            return "Floor Cushion"
        if y < 5.0:
            return "Normal Gravity"
        if y < 15.0:
            return "Anti-Gravity Lift"
        return "Ceiling Pull"

    @staticmethod
    def find_equilibria(config: AntiGravityConfig) -> list[dict[str, float | str]]:
        """Find altitudes where net static acceleration a(y, v=0) crosses zero."""
        ys = np.linspace(0.0, 20.0, 2001)
        acc = acceleration(ys, np.zeros_like(ys), config=config)
        equilibria: list[dict[str, float | str]] = []
        for idx in range(len(ys) - 1):
            if acc[idx] == 0.0 or acc[idx] * acc[idx + 1] < 0.0:
                y_eq = float(0.5 * (ys[idx] + ys[idx + 1]))
                kind = "Stable Attractor" if acc[idx] > acc[idx + 1] else "Unstable Saddle"
                equilibria.append({"y": round(y_eq, 3), "v": 0.0, "type": kind})
        return equilibria

    def simulate(
        self,
        y0: float,
        v0: float,
        mu: float = 0.12,
        t_max: float = 10.0,
        steps: int = 121,
    ) -> dict:
        y0 = float(np.clip(y0, 0.0, 20.0))
        v0 = float(np.clip(v0, -10.0, 20.0))
        mu = float(np.clip(mu, 0.0, 0.5))
        t_max = float(np.clip(t_max, 1.0, 20.0))
        steps = int(np.clip(steps, 21, 301))

        physics_cfg = AntiGravityConfig(drag_coeff=mu)
        t_eval = np.linspace(0.0, t_max, steps, dtype=np.float64)

        y_actual, v_actual = simulate_trajectory(y0, v0, t_eval, config=physics_cfg)
        a_actual = acceleration(y_actual, v_actual, config=physics_cfg)
        y_pred, v_pred = predict_trajectory(
            self.model, y0, v0, t_eval, self.x_scaler, self.y_scaler, self.device
        )

        pos_err = y_pred - y_actual
        vel_err = v_pred - v_actual
        pos_mse = float(np.mean(pos_err**2))
        vel_mse = float(np.mean(vel_err**2))
        joint_mse = float(0.5 * (pos_mse + vel_mse))

        peak_idx = int(np.argmax(np.abs(v_actual)))
        terminal_y = float(y_actual[-1])

        return {
            "inputs": {"y0": y0, "v0": v0, "mu": mu, "t_max": t_max, "steps": steps},
            "t": np.round(t_eval, 4).tolist(),
            "y_actual": np.round(y_actual, 4).tolist(),
            "v_actual": np.round(v_actual, 4).tolist(),
            "a_actual": np.round(a_actual, 4).tolist(),
            "y_pred": np.round(y_pred, 4).tolist(),
            "v_pred": np.round(v_pred, 4).tolist(),
            "metrics": {
                "mse_loss": joint_mse,
                "pos_mse": pos_mse,
                "vel_mse": vel_mse,
                "pos_rmse": float(np.sqrt(pos_mse)),
                "vel_rmse": float(np.sqrt(vel_mse)),
                "max_altitude": float(np.max(y_actual)),
                "min_altitude": float(np.min(y_actual)),
                "peak_velocity": float(v_actual[peak_idx]),
                "terminal_altitude": terminal_y,
                "terminal_velocity": float(v_actual[-1]),
                "terminal_zone": self.classify_zone(terminal_y),
            },
            "equilibria": self.find_equilibria(physics_cfg),
        }

    def health(self) -> dict:
        return {
            "status": "active",
            "device": str(self.device),
            "model_name": "TrajectoryNet",
            "architecture": "Sinusoidal Embedding -> Linear(11, 128) + SiLU -> 3x ResidualBlock(128) -> Linear(128, 2)",
            "parameter_count": self.param_count,
            "hyperparameters": {
                "learning_rate": float(self.train_cfg.lr),
                "optimizer": "AdamW",
                "scheduler": "CosineAnnealingLR",
                "epochs": int(self.train_cfg.epochs),
                "batch_size": int(self.train_cfg.batch_size),
                "hidden_dim": int(self.train_cfg.hidden_dim),
                "num_blocks": int(self.train_cfg.num_blocks),
                "num_time_freqs": int(self.train_cfg.num_time_freqs),
                "trained_drag_coeff": 0.12,
                "trained_t_max": 6.0,
            },
            "checkpoint_metrics": self.saved_metrics,
        }


def make_handler(engine: ModelEngine):
    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _send_json(self, payload: dict, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, file_path: Path) -> None:
            if not file_path.exists() or not file_path.is_file():
                self.send_error(404, "File not found")
                return
            mime, _ = mimetypes.guess_type(str(file_path))
            data = file_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/api/health":
                self._send_json(engine.health())
                return
            if parsed.path == "/api/simulate":
                qs = urllib.parse.parse_qs(parsed.query)
                y0 = float(qs.get("y0", [6.5])[0])
                v0 = float(qs.get("v0", [4.0])[0])
                mu = float(qs.get("mu", [0.12])[0])
                t_max = float(qs.get("t_max", [10.0])[0])
                steps = int(qs.get("steps", [121])[0])
                self._send_json(engine.simulate(y0=y0, v0=v0, mu=mu, t_max=t_max, steps=steps))
                return

            rel = "index.html" if parsed.path == "/" else parsed.path.lstrip("/")
            target = (DASHBOARD_DIR / rel).resolve()
            if DASHBOARD_DIR.resolve() not in target.parents and target != DASHBOARD_DIR.resolve():
                self.send_error(403, "Forbidden")
                return
            self._send_file(target)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/api/simulate":
                self.send_error(404, "Not found")
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            params = json.loads(raw.decode("utf-8"))
            res = engine.simulate(
                y0=float(params.get("y0", 6.5)),
                v0=float(params.get("v0", 4.0)),
                mu=float(params.get("mu", 0.12)),
                t_max=float(params.get("t_max", 10.0)),
                steps=int(params.get("steps", 121)),
            )
            self._send_json(res)

    return DashboardHandler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve the Anti-Gravity Dashboard web app.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8050, help="Port number (default: 8050).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_path = PROJECT_ROOT / "artifacts" / "trajectory_model.pt"
    engine = ModelEngine(ckpt_path)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"Anti-Gravity Trajectory Dashboard active at http://{args.host}:{args.port}")
    print(f"Loaded TrajectoryNet ({engine.param_count:,} params) on device={engine.device}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server...")
        server.server_close()


if __name__ == "__main__":
    main()
