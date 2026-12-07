"""Integration tests for the Anti-Gravity Trajectory Dashboard backend and assets."""

from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import unittest
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from serve import ModelEngine, make_handler  # noqa: E402


class TestDashboardServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ckpt_path = PROJECT_ROOT / "artifacts" / "trajectory_model.pt"
        cls.engine = ModelEngine(ckpt_path)
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cls.engine))
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_index_and_vendor_assets_served(self) -> None:
        with self.opener.open(f"http://127.0.0.1:{self.port}/") as resp:
            self.assertEqual(resp.status, 200)
            html = resp.read().decode("utf-8")
            self.assertIn("ANTI-GRAVITY // TRAJECTORY PREDICTOR v1.0", html)

        for asset in (
            "tailwind.js",
            "react.min.js",
            "react-dom.min.js",
            "babel.min.js",
            "chart.umd.min.js",
            "lucide.min.js",
        ):
            with self.opener.open(f"http://127.0.0.1:{self.port}/vendor/{asset}") as resp:
                self.assertEqual(resp.status, 200)

    def test_health_and_simulate_endpoints(self) -> None:
        with self.opener.open(f"http://127.0.0.1:{self.port}/api/health") as resp:
            self.assertEqual(resp.status, 200)
            health = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(health["status"], "active")
            self.assertEqual(health["model_name"], "TrajectoryNet")
            self.assertGreater(health["parameter_count"], 0)

        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/simulate",
            data=json.dumps({"y0": 6.5, "v0": 4.0, "mu": 0.12, "t_max": 10.0, "steps": 121}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.opener.open(req) as resp:
            self.assertEqual(resp.status, 200)
            sim = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(len(sim["t"]), 121)
            self.assertEqual(len(sim["y_actual"]), 121)
            self.assertEqual(len(sim["y_pred"]), 121)
            self.assertIn("mse_loss", sim["metrics"])
            self.assertIn("max_altitude", sim["metrics"])
            self.assertIn("peak_velocity", sim["metrics"])
            self.assertIn("terminal_zone", sim["metrics"])
            self.assertGreaterEqual(len(sim["equilibria"]), 1)


if __name__ == "__main__":
    unittest.main()
