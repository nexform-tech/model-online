"""CPU tests for the generic config-driven action server (localhost only)."""

from __future__ import annotations

import json
import os
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import server  # noqa: E402

LEVEL_ENV = "TEST_MODEL_LEVEL_OFFSET"


def _write_fixture(folder: Path, *, with_postprocess: bool = True) -> Path:
    rng = np.random.default_rng(7)
    input_width = 4 if with_postprocess else 2
    w0 = rng.normal(0.0, 0.4, (3, input_width)).astype(np.float64)
    b0 = rng.normal(0.0, 0.1, 3).astype(np.float64)
    w1 = rng.normal(0.0, 0.4, (2, 3)).astype(np.float64)
    b1 = rng.normal(0.0, 0.1, 2).astype(np.float64)
    np.savez(folder / "weights.npz", W0=w0, b0=b0, W1=w1, b1=b1)
    inputs = [{"part": "joint_pos", "width": 2, "offset": [0.5, -0.5]}]
    if with_postprocess:
        inputs.append({"part": "last_action", "width": 2, "source": "session"})
    raw: dict = {
        "model": "demo-model",
        "backend": {"type": "mlp_npz", "path": "./weights.npz"},
        "inputs": inputs,
        "outputs": [{"part": "joint", "width": 2}],
        "horizon": 1,
        "action_hz": 10.0,
        "api_key_env": "MODEL_API_KEY",
    }
    if with_postprocess:
        raw["postprocess"] = {
            "type": "ema_window",
            "feedback_part": "last_action",
            "action_scale": 0.5,
            "clip": [-1.0, 1.0],
            "ema_alpha": 0.5,
            "ready": [1.0, -1.0],
            "span": [0.5, 0.25],
            "max_speed": 2.0,
            "control_hz": 10.0,
            "level_offset": [0.1, -0.1],
            "level_offset_env": LEVEL_ENV,
        }
    path = folder / "config.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def _reference_action(config: server.ModelConfig, state: dict, session: dict, history: dict) -> list[float]:
    """Manually execute the documented postprocess sequence for comparison."""
    post = config.postprocess
    obs = np.asarray(state["joint_pos"], dtype=np.float64)
    obs = obs - np.asarray([0.5, -0.5])
    vector = np.concatenate([obs, np.asarray(session["last_action"], dtype=np.float64)])
    raw = config.backend.predict(vector.astype(np.float32)).astype(np.float64)
    scaled = np.clip(raw * post.action_scale, post.clip[0], post.clip[1])
    session["last_action"] = scaled.copy()
    lower, upper = post.ready - post.span, post.ready + post.span
    target = (scaled + 1.0) * 0.5 * (upper - lower) + lower
    prev = history.get("prev", post.ready.copy())
    ema = np.clip(post.ema_alpha * target + (1.0 - post.ema_alpha) * prev, lower, upper)
    history["prev"] = ema
    model = history.get("model", post.ready.copy())
    model = model + np.clip(ema - model, -post.rate, post.rate)
    history["model"] = model
    return (model - post.level_offset).tolist()


class ServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.folder = Path(self._tmp.name)
        env = {k: v for k, v in os.environ.items() if k != LEVEL_ENV}
        self._env = mock.patch.dict(os.environ, env, clear=True)
        self._env.start()
        self.config_path = _write_fixture(self.folder)
        self.config = server.ModelConfig(self.config_path)
        self.service = server.ActionService(self.config, "secret", auth_enabled=True)

    def tearDown(self) -> None:
        self._env.stop()
        self._tmp.cleanup()

    def body(self, pos=(1.0, 2.0), **overrides):
        body = {
            "model": "demo-model",
            "session_id": None,
            "reset": False,
            "observation": {"state": {"joint_pos": list(pos)}},
            "action_schema": {"joint": 2},
            "horizon": 1,
            "action_hz": 10.0,
        }
        body.update(overrides)
        return body

    def test_config_contract(self) -> None:
        self.assertEqual(
            self.config.state_parts(), {"joint_pos": 2, "last_action": 2}
        )
        self.assertEqual(self.config.client_state_parts(), {"joint_pos": 2})
        self.assertEqual(self.config.session_state_parts(), {"last_action": 2})
        self.assertEqual(self.config.action_parts(), {"joint": 2})
        self.assertFalse(self.config.stateless)
        self.assertEqual(self.config.horizon, 1)
        self.assertEqual(self.config.action_hz, 10.0)

    def test_postprocess_matches_reference_sequence(self) -> None:
        session = {"last_action": np.zeros(2, dtype=np.float64)}
        history: dict = {}
        state = {"joint_pos": [1.0, 2.0]}
        outputs = []
        for _step in range(4):
            result = self.service.act(self.body())
            expected = _reference_action(self.config, state, session, history)
            np.testing.assert_allclose(result["actions"]["joint"][0], expected, atol=1e-6)
            outputs.append(result["actions"]["joint"][0])
        # The server-managed last_action feed makes consecutive steps differ.
        self.assertNotEqual(outputs[0], outputs[1])

    def test_reset_clears_session_and_matches_fresh_start(self) -> None:
        first = self.service.act(self.body())["actions"]["joint"][0]
        second = self.service.act(self.body())["actions"]["joint"][0]
        self.assertNotEqual(first, second)
        reset_result = self.service.act(self.body(reset=True))["actions"]["joint"][0]
        np.testing.assert_allclose(reset_result, first, atol=1e-6)
        self.service.reset()
        again = self.service.act(self.body())["actions"]["joint"][0]
        np.testing.assert_allclose(again, first, atol=1e-6)

    def test_sessions_are_isolated(self) -> None:
        a1 = self.service.act(self.body(session_id="a"))["actions"]["joint"][0]
        self.service.act(self.body(session_id="a"))
        b1 = self.service.act(self.body(session_id="b"))["actions"]["joint"][0]
        np.testing.assert_allclose(a1, b1, atol=1e-6)
        a_next = self.service.act(self.body(session_id="a"))["actions"]["joint"][0]
        self.assertNotEqual(a_next, a1)

    def test_flat_state_and_flat_observation_keys(self) -> None:
        by_named = self.service.act(self.body())["actions"]["joint"][0]
        self.service.reset()
        # Client-only flat state (session part omitted).
        by_client_flat = self.service.act(
            self.body(observation={"state": [1.0, 2.0]})
        )["actions"]["joint"][0]
        np.testing.assert_allclose(by_client_flat, by_named, atol=1e-6)
        self.service.reset()
        # Full-width flat state: the session slice is ignored and replaced by session state.
        by_full_flat = self.service.act(
            self.body(observation={"state": [1.0, 2.0, 99.0, 99.0]})
        )["actions"]["joint"][0]
        np.testing.assert_allclose(by_full_flat, by_named, atol=1e-6)
        self.service.reset()
        by_keys = self.service.act(
            self.body(observation={"state.joint_pos": [1.0, 2.0]})
        )["actions"]["joint"][0]
        np.testing.assert_allclose(by_keys, by_named, atol=1e-6)

    def test_extra_state_parts_and_images_are_ignored(self) -> None:
        body = self.body()
        body["observation"]["state"]["extra_part"] = [0.0]
        body["observation"]["images"] = {"overhead": "aGVsbG8="}
        body["observation"]["prompt"] = "demo"
        result = self.service.act(body)
        self.assertEqual(len(result["actions"]["joint"][0]), 2)

    def test_invalid_requests(self) -> None:
        cases = []
        body = self.body()
        del body["observation"]["state"]["joint_pos"]
        cases.append(body)
        body = self.body()
        body["observation"]["state"]["joint_pos"] = [0.0]
        cases.append(body)
        body = self.body()
        body["observation"]["state"]["joint_pos"][0] = float("nan")
        cases.append(body)
        body = self.body()
        body["observation"]["state"]["joint_pos"][0] = True
        cases.append(body)
        cases.append(self.body(horizon=2))
        cases.append(self.body(action_schema={"other": 2}))
        cases.append(self.body(model=123))
        cases.append(self.body(reset="yes"))
        cases.append(self.body(session_id=5))
        cases.append(self.body(observation="nope"))
        cases.append(self.body(observation={"state": [1.0]}))
        for bad in cases:
            with self.subTest(bad=bad):
                with self.assertRaises(server.RequestError) as context:
                    self.service.act(bad)
                self.assertEqual(context.exception.status, 422)

    def test_level_offset_env_override(self) -> None:
        with mock.patch.dict(os.environ, {LEVEL_ENV: "[0.05, 0.0]"}, clear=False):
            config = server.ModelConfig(self.config_path)
        np.testing.assert_allclose(config.postprocess.level_offset, [0.05, 0.0])
        service = server.ActionService(config, "secret", auth_enabled=True)
        result = service.act(self.body())
        self.assertEqual(len(result["actions"]["joint"][0]), 2)

    def test_auth_headers(self) -> None:
        self.assertTrue(self.service.authorized({"Authorization": "Bearer secret"}))
        self.assertTrue(self.service.authorized({"Authorization": "Api-Key secret"}))
        self.assertTrue(self.service.authorized({"X-API-Key": "secret"}))
        self.assertFalse(self.service.authorized({}))
        self.assertFalse(self.service.authorized({"Authorization": "Bearer wrong"}))
        self.assertFalse(self.service.authorized({"X-API-Key": "wrong"}))

    def test_stateless_config_without_postprocess(self) -> None:
        folder = self.folder / "plain"
        folder.mkdir()
        path = _write_fixture(folder, with_postprocess=False)
        config = server.ModelConfig(path)
        self.assertTrue(config.stateless)
        self.assertIsNone(config.postprocess)
        service = server.ActionService(config, "secret", auth_enabled=True)
        first = service.act(self.body())["actions"]["joint"][0]
        second = service.act(self.body())["actions"]["joint"][0]
        self.assertEqual(first, second)

    def test_bad_configs(self) -> None:
        raw = json.loads(self.config_path.read_text(encoding="utf-8"))
        variants = []
        bad = json.loads(json.dumps(raw))
        bad["inputs"][0]["width"] = 1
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
        bad = json.loads(json.dumps(raw))
        bad["postprocess"]["type"] = "unknown"
        variants.append(bad)
        bad = json.loads(json.dumps(raw))
        bad["postprocess"]["feedback_part"] = "missing"
        variants.append(bad)
        bad = json.loads(json.dumps(raw))
        bad["postprocess"]["span"] = [0.1]
        variants.append(bad)
        bad = json.loads(json.dumps(raw))
        bad["postprocess"]["ready"] = None
        variants.append(bad)
        bad = json.loads(json.dumps(raw))
        bad["inputs"][1]["source"] = "other"
        variants.append(bad)
        for index, variant in enumerate(variants):
            path = self.folder / f"bad{index}.json"
            path.write_text(json.dumps(variant), encoding="utf-8")
            with self.subTest(index=index):
                with self.assertRaises(server.ConfigError):
                    server.ModelConfig(path)


class HTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = TemporaryDirectory()
        cls.folder = Path(cls.tmp.name)
        cls._saved_env = {k: os.environ.get(k) for k in (LEVEL_ENV,)}
        os.environ.pop(LEVEL_ENV, None)
        cls.config = server.ModelConfig(_write_fixture(cls.folder))
        cls.service = server.ActionService(cls.config, "secret", auth_enabled=True)
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(cls.service))
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.tmp.cleanup()
        for key, value in cls._saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def request(self, method, path, body=None, key="secret"):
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

    def body(self, **overrides):
        body = {
            "model": "demo-model",
            "session_id": None,
            "reset": False,
            "observation": {"state": {"joint_pos": [1.0, 2.0]}},
            "action_schema": {"joint": 2},
            "horizon": 1,
            "action_hz": 10.0,
        }
        body.update(overrides)
        return body

    def test_health_needs_no_auth(self) -> None:
        status, payload = self.request("GET", "/health", key=None)
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"] and payload["ready"])
        self.assertEqual(payload["state_dim"], 4)
        self.assertEqual(payload["action_dim"], 2)
        self.assertEqual(payload["session_state_parts"], {"last_action": 2})

    def test_info_and_act_auth(self) -> None:
        self.assertEqual(self.request("GET", "/info", key=None)[0], 401)
        status, info = self.request("GET", "/info")
        self.assertEqual(status, 200)
        self.assertEqual(info["action_parts"], {"joint": 2})
        self.assertEqual(info["client_state_parts"], {"joint_pos": 2})
        self.assertEqual(info["postprocess"]["type"], "ema_window")
        status, result = self.request("POST", "/act", self.body(reset=True))
        self.assertEqual(status, 200)
        self.assertEqual(len(result["actions"]["joint"][0]), 2)
        self.assertEqual(self.request("POST", "/act", self.body(), key="wrong")[0], 401)
        self.assertEqual(self.request("POST", "/act", self.body(), key=None)[0], 401)

    def test_method_path_and_bad_json(self) -> None:
        self.assertEqual(self.request("GET", "/act")[0], 405)
        self.assertEqual(self.request("POST", "/health", {})[0], 405)
        self.assertEqual(self.request("GET", "/nope")[0], 404)
        self.assertEqual(self.request("POST", "/nope", {})[0], 404)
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
        status, payload = self.request("POST", "/act", self.body(horizon=2))
        self.assertEqual(status, 422)
        self.assertEqual(payload["error"]["code"], "invalid_request")

    def test_reset_endpoint_clears_sessions(self) -> None:
        status, payload = self.request("POST", "/reset", {"seed": 1})
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"])
        status, first = self.request("POST", "/act", self.body(session_id="x"))
        self.assertEqual(status, 200)
        self.request("POST", "/act", self.body(session_id="x"))
        status, payload = self.request("POST", "/reset", {"session_id": "x"})
        self.assertEqual(status, 200)
        status, again = self.request("POST", "/act", self.body(session_id="x"))
        self.assertEqual(status, 200)
        self.assertEqual(first["actions"], again["actions"])
        self.assertEqual(self.request("POST", "/reset", {"session_id": 1})[0], 422)


if __name__ == "__main__":
    unittest.main()
