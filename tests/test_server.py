"""CPU tests for the config-driven action server (no network beyond localhost)."""

from __future__ import annotations

import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import server  # noqa: E402

CONFIG_PATH = ROOT / "config.json"
READY = [
    -2.227655547191449,
    -0.7476399912111458,
    0.1836973026267845,
    -2.5088813626722244,
    -1.5625082901787053,
    0.5347180586766125,
    -0.22989458525010997,
]
READY_CENTER = [0.44, 0.0, 0.36]
# Output of rebot_lab.policy_io.NumpyMLPPolicy on the deterministic obs below.
REFERENCE_OBS = np.random.default_rng(0).normal(0, 0.3, 27).astype(np.float32)
REFERENCE_OUT = [
    -0.09389849007129669,
    -1.0436601638793945,
    -0.5701161026954651,
    -0.2561923861503601,
    -1.5826735496520996,
    1.2041350603103638,
    0.6020623445510864,
]


def observation_from_obs(obs: np.ndarray) -> dict[str, list[float]]:
    """Invert the configured offsets: raw robot-side values that normalize to ``obs``."""
    return {
        "state": {
            "arm_q": (obs[0:7].astype(np.float64) + READY).tolist(),
            "arm_dq": obs[7:14].tolist(),
            "ball_pos": (obs[14:17].astype(np.float64) + READY_CENTER).tolist(),
            "ball_vel": obs[17:20].tolist(),
            "last_action": obs[20:27].tolist(),
        }
    }


def act_body(obs: np.ndarray, **overrides) -> dict:
    body = {
        "model": "litearm-pingpong-v3-7750",
        "session_id": None,
        "reset": False,
        "observation": observation_from_obs(obs),
        "action_schema": {"bounce_action": 7},
        "horizon": 1,
        "action_hz": 50.0,
    }
    body.update(overrides)
    return body


class ServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = server.ModelConfig(CONFIG_PATH)
        self.service = server.ActionService(self.config, "secret", auth_enabled=True)

    def test_config_matches_npz(self) -> None:
        self.assertEqual(self.config.state_parts(), {
            "arm_q": 7, "arm_dq": 7, "ball_pos": 3, "ball_vel": 3, "last_action": 7,
        })
        self.assertEqual(self.config.action_parts(), {"bounce_action": 7})
        self.assertEqual(self.config.horizon, 1)
        self.assertEqual(self.config.action_hz, 50.0)
        self.assertEqual(self.config.backend.metadata["bounce_span"], [0.1, 0.2, 0.16, 0.15, 0.1, 0.1, 0.16])

    def test_output_matches_reference_policy(self) -> None:
        result = self.service.act(act_body(REFERENCE_OBS))
        rows = result["actions"]["bounce_action"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(rows[0]), 7)
        np.testing.assert_allclose(rows[0], REFERENCE_OUT, atol=1e-6)
        self.assertEqual(result["horizon"], 1)
        self.assertEqual(result["action_hz"], 50.0)
        self.assertIsNone(result["session_id"])
        self.assertIn("latency_ms", result["usage"])

    def test_flat_state_and_flat_observation_keys(self) -> None:
        flat = np.concatenate([
            REFERENCE_OBS[0:7].astype(np.float64) + READY,
            REFERENCE_OBS[7:14],
            REFERENCE_OBS[14:17].astype(np.float64) + READY_CENTER,
            REFERENCE_OBS[17:20],
            REFERENCE_OBS[20:27],
        ]).tolist()
        by_list = self.service.act(act_body(REFERENCE_OBS, observation={"state": flat}))
        np.testing.assert_allclose(by_list["actions"]["bounce_action"][0], REFERENCE_OUT, atol=1e-6)
        raw = observation_from_obs(REFERENCE_OBS)["state"]
        flat_obs = {f"state.{name}": value for name, value in raw.items()}
        by_keys = self.service.act(act_body(REFERENCE_OBS, observation=flat_obs))
        np.testing.assert_allclose(by_keys["actions"]["bounce_action"][0], REFERENCE_OUT, atol=1e-6)

    def test_extra_state_parts_and_images_are_ignored(self) -> None:
        body = act_body(REFERENCE_OBS)
        body["observation"]["state"]["right_eef_xyz"] = [0.0, 0.0, 0.0]
        body["observation"]["images"] = {"overhead": "aGVsbG8="}
        body["observation"]["prompt"] = "bounce"
        result = self.service.act(body)
        np.testing.assert_allclose(result["actions"]["bounce_action"][0], REFERENCE_OUT, atol=1e-6)

    def test_different_inputs_give_different_actions(self) -> None:
        other = REFERENCE_OBS.copy()
        other[14] += 0.05  # move the ball
        a = self.service.act(act_body(REFERENCE_OBS))["actions"]["bounce_action"][0]
        b = self.service.act(act_body(other))["actions"]["bounce_action"][0]
        self.assertGreater(float(np.abs(np.asarray(a) - np.asarray(b)).max()), 1e-4)

    def test_invalid_requests(self) -> None:
        cases = []
        body = act_body(REFERENCE_OBS)
        del body["observation"]["state"]["ball_vel"]
        cases.append(body)
        body = act_body(REFERENCE_OBS)
        body["observation"]["state"]["arm_q"] = [0.0] * 6
        cases.append(body)
        body = act_body(REFERENCE_OBS)
        body["observation"]["state"]["arm_dq"][0] = float("nan")
        cases.append(body)
        cases.append(act_body(REFERENCE_OBS, horizon=2))
        cases.append(act_body(REFERENCE_OBS, action_schema={"right_arm": 7}))
        cases.append(act_body(REFERENCE_OBS, model=123))
        cases.append(act_body(REFERENCE_OBS, reset="yes"))
        cases.append(act_body(REFERENCE_OBS, observation="nope"))
        for bad in cases:
            with self.subTest(bad=bad):
                with self.assertRaises(server.RequestError) as context:
                    self.service.act(bad)
                self.assertEqual(context.exception.status, 422)

    def test_reset_is_a_noop(self) -> None:
        before = self.service.act(act_body(REFERENCE_OBS))["actions"]
        self.service.act(act_body(REFERENCE_OBS, reset=True))
        after = self.service.act(act_body(REFERENCE_OBS))["actions"]
        self.assertEqual(before, after)

    def test_auth_headers(self) -> None:
        self.assertTrue(self.service.authorized({"Authorization": "Bearer secret"}))
        self.assertTrue(self.service.authorized({"Authorization": "Api-Key secret"}))
        self.assertTrue(self.service.authorized({"X-API-Key": "secret"}))
        self.assertFalse(self.service.authorized({}))
        self.assertFalse(self.service.authorized({"Authorization": "Bearer wrong"}))
        self.assertFalse(self.service.authorized({"X-API-Key": "wrong"}))

    def test_bad_configs(self) -> None:
        raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        variants = []
        bad = json.loads(json.dumps(raw))
        bad["inputs"][0]["width"] = 6
        variants.append(bad)
        bad = json.loads(json.dumps(raw))
        bad["horizon"] = 10
        variants.append(bad)
        bad = json.loads(json.dumps(raw))
        bad["backend"]["type"] = "unknown"
        variants.append(bad)
        bad = json.loads(json.dumps(raw))
        bad["unexpected"] = True
        variants.append(bad)
        bad = json.loads(json.dumps(raw))
        bad["backend"]["path"] = "./missing.npz"
        variants.append(bad)
        with TemporaryDirectory() as folder:
            for index, variant in enumerate(variants):
                path = Path(folder) / f"bad{index}.json"
                path.write_text(json.dumps(variant), encoding="utf-8")
                with self.subTest(index=index):
                    with self.assertRaises(server.ConfigError):
                        server.ModelConfig(path)


class HTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = server.ModelConfig(CONFIG_PATH)
        cls.service = server.ActionService(cls.config, "secret", auth_enabled=True)
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(cls.service))
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def request(self, method: str, path: str, body: dict | None = None, key: str | None = "secret"):
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if key is not None:
            headers["Authorization"] = f"Bearer {key}"
        request = urllib.request.Request(self.base + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    def test_health_needs_no_auth(self) -> None:
        status, payload = self.request("GET", "/health", key=None)
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"] and payload["ready"])
        self.assertEqual(payload["state_dim"], 27)
        self.assertEqual(payload["action_dim"], 7)

    def test_info_and_act_auth(self) -> None:
        self.assertEqual(self.request("GET", "/info", key=None)[0], 401)
        status, info = self.request("GET", "/info")
        self.assertEqual(status, 200)
        self.assertEqual(info["action_parts"], {"bounce_action": 7})
        self.assertEqual(info["backend_metadata"]["bounce_span"], [0.1, 0.2, 0.16, 0.15, 0.1, 0.1, 0.16])
        status, result = self.request("POST", "/act", act_body(REFERENCE_OBS))
        self.assertEqual(status, 200)
        np.testing.assert_allclose(result["actions"]["bounce_action"][0], REFERENCE_OUT, atol=1e-6)
        self.assertEqual(self.request("POST", "/act", act_body(REFERENCE_OBS), key="wrong")[0], 401)
        self.assertEqual(self.request("POST", "/act", act_body(REFERENCE_OBS), key=None)[0], 401)

    def test_method_and_path_errors(self) -> None:
        self.assertEqual(self.request("GET", "/act")[0], 405)
        self.assertEqual(self.request("POST", "/health", {})[0], 405)
        self.assertEqual(self.request("GET", "/nope")[0], 404)
        self.assertEqual(self.request("POST", "/nope", {})[0], 404)

    def test_bad_json_and_invalid_request(self) -> None:
        request = urllib.request.Request(
            self.base + "/act",
            data=b"{not json",
            headers={"Authorization": "Bearer secret", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(request, timeout=5)
            self.fail("expected 400")
        except urllib.error.HTTPError as error:
            self.assertEqual(error.code, 400)
            self.assertEqual(json.loads(error.read())["error"]["code"], "invalid_request")
        status, payload = self.request("POST", "/act", act_body(REFERENCE_OBS, horizon=2))
        self.assertEqual(status, 422)
        self.assertEqual(payload["error"]["code"], "invalid_request")

    def test_reset_endpoint(self) -> None:
        status, payload = self.request("POST", "/reset", {"seed": 1})
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"])


if __name__ == "__main__":
    unittest.main()
