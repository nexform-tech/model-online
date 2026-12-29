"""CPU tests for the deployable model-service template (no real weights)."""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import server  # noqa: E402

CONFIG_PATH = ROOT / "config.example.json"


def _request(url: str, *, method: str = "GET", body: dict | None = None, headers: dict | None = None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = urllib.request.Request(url, data=data, method=method)
    for key, value in (headers or {}).items():
        request.add_header(key, value)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))


class TemplateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = server.ModelConfig(CONFIG_PATH)
        checks = server.run_self_checks(self.config)
        warmup_ms = server.warmup(self.config)
        self.service = server.ActionService(
            self.config, "secret", auth_enabled=True, checks=checks, warmup_ms=warmup_ms
        )
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(self.service))
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def test_health_is_public_and_reports_self_checks(self) -> None:
        status, body = _request(self.base + "/health")
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        self.assertTrue(body["ready"])
        self.assertEqual(body["state_dim"], 8)
        self.assertEqual(body["action_dim"], 8)
        self.assertIn("checks", body)
        self.assertTrue(body["checks"]["weights"]["ok"])
        self.assertGreaterEqual(body["warmup_ms"], 0)

    def test_info_and_act_require_auth(self) -> None:
        status, body = _request(self.base + "/info")
        self.assertEqual(status, 401)
        self.assertEqual(body["error"]["code"], "unauthorized")

        headers = {"Authorization": "Bearer secret"}
        status, info = _request(self.base + "/info", headers=headers)
        self.assertEqual(status, 200)
        self.assertEqual(info["action_parts"], {"arm_q": 7, "gripper": 1})
        self.assertEqual(info["horizon"], 1)

        act_body = {
            "model": "example-policy",
            "session_id": "s1",
            "reset": False,
            "observation": {"state": {"arm_q": [1, 2, 3, 4, 5, 6, 7], "gripper": [0.5]}},
            "action_schema": {"arm_q": 7, "gripper": 1},
            "horizon": 1,
            "action_hz": 20.0,
        }
        status, result = _request(self.base + "/act", method="POST", body=act_body, headers=headers)
        self.assertEqual(status, 200)
        self.assertEqual(result["actions"]["arm_q"], [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]])
        self.assertEqual(result["actions"]["gripper"], [[0.5]])
        self.assertEqual(result["session_id"], "s1")
        self.assertEqual(result["action_hz"], 20.0)

        status, reset = _request(
            self.base + "/reset", method="POST", body={"seed": 7}, headers=headers
        )
        self.assertEqual(status, 200)
        self.assertEqual(reset, {"ok": True, "model": "example-policy"})

    def test_flat_state_and_validation_errors(self) -> None:
        flat = {
            "observation": {"state": [0.0] * 8},
            "action_schema": {"arm_q": 7, "gripper": 1},
        }
        result = self.service.act(flat)
        self.assertEqual(len(result["actions"]["arm_q"][0]), 7)

        with self.assertRaises(server.RequestError) as missing:
            self.service.act({"observation": {"state": {"arm_q": [0.0] * 7}}})
        self.assertEqual(missing.exception.status, 422)
        with self.assertRaises(server.RequestError) as schema:
            self.service.act(
                {
                    "observation": {"state": [0.0] * 8},
                    "action_schema": {"arm_q": 7},
                }
            )
        self.assertEqual(schema.exception.status, 422)

    def test_weights_checksum_and_memory_self_check(self) -> None:
        with TemporaryDirectory() as directory:
            base = Path(directory)
            weights = base / "weights.bin"
            weights.write_bytes(b"template-test-weights")
            digest = hashlib.sha256(b"template-test-weights").hexdigest()
            config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            config["weights"] = {"path": "weights.bin", "sha256": digest}
            path = base / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            loaded = server.ModelConfig(path)
            self.assertEqual(loaded.backend_checksum, digest)

            config["weights"]["sha256"] = "0" * 64
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaises(server.ConfigError) as mismatch:
                server.ModelConfig(path)
            self.assertIn("checksum mismatch", str(mismatch.exception))

            config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            config["resources"] = {"min_system_memory_mb": 1e12}
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaises(server.ConfigError) as memory:
                server.run_self_checks(server.ModelConfig(path))
            self.assertIn("system memory self-check failed", str(memory.exception))


if __name__ == "__main__":
    unittest.main()
