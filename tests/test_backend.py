"""Unit and API integration tests for biometric enrollment, login, monitoring, and shutdown guard."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.biometrics import BiometricEngine
from backend.shutdown import ShutdownController


def make_genuine_events(offset: float = 0.0):
    """Generate realistic typing + mouse events matching a consistent user rhythm."""
    events = []
    t = offset
    for i in range(1, 10):
        events.append({"time": t, "event": "keydown", "key_id": i})
        events.append({"time": t + 0.09, "event": "keyup", "key_id": i})
        t += 0.22
    x, y = 40.0, 40.0
    for i in range(12):
        events.append({"time": offset + i * 0.04, "event": "mousemove", "x": x, "y": y})
        x += 12.0
        y += 6.0
    return events


def make_suspicious_events():
    """Generate anomalous robotic cadence + erratic jumps."""
    events = []
    t = 0.0
    for i in range(1, 10):
        events.append({"time": t, "event": "keydown", "key_id": i})
        events.append({"time": t + 0.002, "event": "keyup", "key_id": i})
        t += 1.4
    for i in range(12):
        events.append({"time": i * 0.5, "event": "mousemove", "x": float((i % 2) * 650), "y": float((i % 3) * 280)})
    return events


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.profiles_path = Path(self.tmpdir.name) / "profiles.json"
        self.runner = MagicMock()
        self.shutdown = ShutdownController(countdown_seconds=15, safe_mode=True, runner=self.runner)
        self.engine = BiometricEngine(profiles_path=self.profiles_path, model_path=Path(self.tmpdir.name) / "missing.pt")
        self.app = create_app(engine=self.engine, shutdown=self.shutdown)
        self.client = TestClient(self.app)

    def tearDown(self):
        self.shutdown.abort()
        self.tmpdir.cleanup()

    def test_health_and_frontend_served(self):
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        body = health.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["model_mode"], "baseline")
        self.assertTrue(body["shutdown"]["safe_mode"])

        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("BehaviorLab", page.text)

        preflight = self.client.options(
            "/api/health",
            headers={
                "Origin": "https://santhoshiodiganti007-spec.github.io",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Private-Network": "true",
            },
        )
        self.assertEqual(preflight.status_code, 200)
        self.assertEqual(preflight.headers.get("access-control-allow-private-network"), "true")

    def test_enroll_genuine_login_and_continuous_monitor(self):
        enroll = self.client.post(
            "/api/enroll",
            json={"username": "santhosh", "events": make_genuine_events(0.0)},
        )
        self.assertEqual(enroll.status_code, 200, enroll.text)
        self.assertEqual(enroll.json()["status"], "enrolled")

        login = self.client.post(
            "/api/login",
            json={"username": "santhosh", "events": make_genuine_events(1.0)},
        )
        self.assertEqual(login.status_code, 200, login.text)
        data = login.json()
        self.assertEqual(data["status"], "authorized")
        self.assertTrue(data["authorized"])
        self.assertFalse(data["shutdown_triggered"])
        token = data["session_token"]
        self.assertTrue(token)

        # Two consecutive suspicious windows during monitoring should trigger shutdown.
        m1 = self.client.post(
            "/api/monitor",
            json={"username": "santhosh", "session_token": token, "events": make_suspicious_events()},
        )
        self.assertEqual(m1.status_code, 200)
        self.assertEqual(m1.json()["decision"], "continue_monitoring")

        m2 = self.client.post(
            "/api/monitor",
            json={"username": "santhosh", "session_token": token, "events": make_suspicious_events()},
        )
        self.assertEqual(m2.status_code, 200)
        self.assertEqual(m2.json()["decision"], "step_up_authentication")
        self.assertTrue(m2.json()["shutdown_triggered"])
        self.assertTrue(m2.json()["shutdown"]["pending"])

    def test_suspicious_login_triggers_and_aborts_shutdown(self):
        self.client.post("/api/enroll", json={"username": "alice", "events": make_genuine_events()})

        bad_login = self.client.post(
            "/api/login",
            json={"username": "alice", "events": make_suspicious_events()},
        )
        self.assertEqual(bad_login.status_code, 200)
        res = bad_login.json()
        self.assertEqual(res["status"], "suspicious")
        self.assertFalse(res["authorized"])
        self.assertTrue(res["shutdown_triggered"])
        self.assertTrue(res["shutdown"]["pending"])
        self.assertEqual(res["shutdown"]["countdown_seconds"], 15)
        self.runner.assert_not_called()

        aborted = self.client.post("/api/shutdown/abort")
        self.assertEqual(aborted.status_code, 200)
        self.assertFalse(aborted.json()["shutdown"]["pending"])

    def test_armed_windows_shutdown_calls_shutdown_command(self):
        with patch("backend.shutdown.platform.system", return_value="Windows"):
            self.client.post("/api/settings/safe-mode", json={"safe_mode": False})
            self.client.post("/api/enroll", json={"username": "bob", "events": make_genuine_events()})
            res = self.client.post(
                "/api/login",
                json={"username": "bob", "events": make_suspicious_events()},
            ).json()
            self.assertTrue(res["shutdown_triggered"])
            self.runner.assert_called()
            cmd = self.runner.call_args_list[0][0][0]
            self.assertEqual(cmd[:4], ["shutdown", "/s", "/t", "15"])

            self.client.post("/api/shutdown/abort")
            abort_cmd = self.runner.call_args_list[1][0][0]
            self.assertEqual(abort_cmd, ["shutdown", "/a"])

    def test_insufficient_evidence_never_triggers_shutdown(self):
        self.client.post("/api/enroll", json={"username": "carol", "events": make_genuine_events()})
        res = self.client.post(
            "/api/login",
            json={"username": "carol", "events": [{"time": 0.1, "event": "keydown", "key_id": 1}]},
        ).json()
        self.assertEqual(res["status"], "insufficient_evidence")
        self.assertFalse(res["shutdown_triggered"])
        self.assertFalse(res["shutdown"]["pending"])


if __name__ == "__main__":
    unittest.main()
