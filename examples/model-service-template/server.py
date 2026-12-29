#!/usr/bin/env python3
"""Deployable HTTP action-service template for platform-hosted models.

Implements the same contract as ``model-online/server.py``:
``GET /health``, ``GET /info``, ``POST /act``, ``POST /reset`` and the unified
``{"error": {"code", "message"}}`` error envelope. The service is intentionally generic:
model-specific details live in a JSON config, and real weights are loaded through a
``module:<module>:<Class>`` backend so no business weights are bundled here.

Usage:
    MODEL_API_KEY=<token> python server.py --config config.json --host 0.0.0.0 --port 8200
    python server.py --config config.json --no-auth          # isolated tests only

Startup performs model loading, weight checksum verification (when configured), resource
self-checks (system memory and optional GPU VRAM) and a warmup prediction before listening.
The first stdout line is ``READY {...}`` and ``GET /health`` exposes the self-check results.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import importlib
import json
import math
import os
import re
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

PART_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
SUPPORTED_BACKENDS: dict[str, Any] = {}


class ConfigError(ValueError):
    """The service configuration or startup self-check failed."""


class RequestError(Exception):
    """A client request was rejected; carries the HTTP status and error code."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


# --------------------------------------------------------------------------- backends


class Backend:
    """A stateless (or resettable) model: float vector in, float vector out."""

    type = "base"
    input_width = 0
    output_width = 0
    horizon = 1
    metadata: dict[str, Any] = {}

    def __init__(self, options: dict[str, Any], base_dir: Path) -> None:
        self.options = options
        self.base_dir = base_dir

    def predict(self, observation: list[float]) -> list[float]:
        raise NotImplementedError

    def reset(self) -> None:
        """Clear per-episode state; a no-op for stateless backends."""

    def describe(self) -> dict[str, Any]:
        return {}


class DemoBackend(Backend):
    """Weight-free deterministic backend used for local smoke tests and contract checks."""

    type = "demo"

    def __init__(self, options: dict[str, Any], base_dir: Path) -> None:
        super().__init__(options, base_dir)
        self.input_width = _positive_int(options.get("input_width"), "backend.input_width")
        self.output_width = _positive_int(options.get("output_width"), "backend.output_width")
        self.gain = float(options.get("gain", 1.0))
        if not math.isfinite(self.gain):
            raise ConfigError("backend.gain must be finite")

    def predict(self, observation: list[float]) -> list[float]:
        values = list(observation[: self.output_width])
        values.extend([0.0] * (self.output_width - len(values)))
        return [float(value) * self.gain for value in values]


def register_backend(kind: str, factory: Any) -> None:
    SUPPORTED_BACKENDS[kind] = factory


register_backend(DemoBackend.type, DemoBackend)


def load_backend(options: dict[str, Any], base_dir: Path) -> Backend:
    kind = options.get("type")
    if not isinstance(kind, str) or not kind:
        raise ConfigError("backend.type is required")
    if kind in SUPPORTED_BACKENDS:
        factory = SUPPORTED_BACKENDS[kind]
        return factory(options, base_dir)
    if kind.startswith("module:"):
        parts = kind.split(":")
        if len(parts) != 3 or not all(part.strip() for part in parts[1:]):
            raise ConfigError("backend.type plugin form is 'module:<module>:<Class>'")
        module_name, class_name = parts[1].strip(), parts[2].strip()
        try:
            module = importlib.import_module(module_name)
        except Exception as error:
            raise ConfigError(
                f"cannot import backend module {module_name!r}: {type(error).__name__}: {error}"
            ) from None
        loaded = getattr(module, class_name, None)
        if not isinstance(loaded, type) or not issubclass(loaded, Backend):
            raise ConfigError(f"{module_name}:{class_name} must be a Backend subclass")
        return loaded(options, base_dir)
    raise ConfigError(
        f"unknown backend type {kind!r}; available: {', '.join(sorted(SUPPORTED_BACKENDS))}, "
        "or 'module:<module>:<Class>'"
    )


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"{name} must be a positive integer")
    return value


# --------------------------------------------------------------------------- config


def _part_list(raw: Any, field: str) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or not raw:
        raise ConfigError(f"{field} must be a non-empty list")
    parts: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ConfigError(f"{field}[{index}] must be an object")
        name = item.get("part", item.get("name"))
        width = item.get("width")
        if not isinstance(name, str) or not PART_NAME.fullmatch(name):
            raise ConfigError(f"{field}[{index}].part must match {PART_NAME.pattern}")
        if name in seen:
            raise ConfigError(f"{field}: duplicate part {name!r}")
        if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
            raise ConfigError(f"{field}[{index}].width must be a positive integer")
        seen.add(name)
        part: dict[str, Any] = {"part": name, "width": width}
        for key in ("offset", "scale"):
            value = item.get(key)
            if value is None:
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                values = [float(value)] * width
            elif isinstance(value, list) and len(value) == width:
                if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
                    raise ConfigError(f"{field}[{index}].{key} must hold numbers")
                values = [float(v) for v in value]
            else:
                raise ConfigError(f"{field}[{index}].{key} must be a number or {width} numbers")
            if not all(math.isfinite(v) for v in values):
                raise ConfigError(f"{field}[{index}].{key} must be finite")
            part[key] = values
        aliases = item.get("aliases", [])
        if not isinstance(aliases, list) or not all(isinstance(a, str) and a for a in aliases):
            raise ConfigError(f"{field}[{index}].aliases must be a list of names")
        part["aliases"] = aliases
        parts.append(part)
    return parts


class ModelConfig:
    """Validated service configuration plus the loaded backend."""

    ALLOWED = {
        "model",
        "backend",
        "inputs",
        "outputs",
        "horizon",
        "action_hz",
        "max_body_mb",
        "api_key_env",
        "allow_flat_state",
        "weights",
        "resources",
        "warmup",
    }

    def __init__(self, path: Path) -> None:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ConfigError(f"cannot read config {path}: {error}") from None
        if not isinstance(raw, dict):
            raise ConfigError("the config must be a JSON object")
        unknown = sorted(set(raw) - self.ALLOWED)
        if unknown:
            raise ConfigError(f"unknown config keys: {', '.join(unknown)}")

        model = raw.get("model")
        if not isinstance(model, str) or not model.strip():
            raise ConfigError("model must be a non-empty string")
        self.model = model.strip()
        self.base_dir = path.resolve().parent
        self.source_path = str(path)

        backend_raw = raw.get("backend")
        if not isinstance(backend_raw, dict):
            raise ConfigError("backend must be an object")
        self.backend_checksum = self._verify_weights(raw.get("weights"))
        self.backend = load_backend(backend_raw, self.base_dir)
        self.backend_type = str(backend_raw.get("type"))

        self.inputs = _part_list(raw.get("inputs"), "inputs")
        self.outputs = _part_list(raw.get("outputs"), "outputs")
        for part in self.outputs:
            if "offset" in part or "scale" in part:
                raise ConfigError("outputs do not take offset/scale")
        input_total = sum(part["width"] for part in self.inputs)
        output_total = sum(part["width"] for part in self.outputs)
        if input_total != self.backend.input_width:
            raise ConfigError(
                f"inputs add up to {input_total} values, but the backend takes {self.backend.input_width}"
            )
        if output_total != self.backend.output_width:
            raise ConfigError(
                f"outputs add up to {output_total} values, but the backend returns "
                f"{self.backend.output_width}"
            )

        horizon = raw.get("horizon", self.backend.horizon)
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            raise ConfigError("horizon must be a positive integer")
        if horizon != self.backend.horizon:
            raise ConfigError(
                f"backend {self.backend_type!r} returns {self.backend.horizon} row(s), so horizon must be "
                f"{self.backend.horizon}"
            )
        self.horizon = horizon

        action_hz = raw.get("action_hz", 20.0)
        if (
            isinstance(action_hz, bool)
            or not isinstance(action_hz, (int, float))
            or not (math.isfinite(action_hz) and action_hz > 0)
        ):
            raise ConfigError("action_hz must be a finite positive number")
        self.action_hz = float(action_hz)

        max_body_mb = raw.get("max_body_mb", 32)
        if (
            isinstance(max_body_mb, bool)
            or not isinstance(max_body_mb, (int, float))
            or not math.isfinite(max_body_mb)
            or max_body_mb <= 0
        ):
            raise ConfigError("max_body_mb must be a positive number")
        self.max_body_bytes = int(max_body_mb * 1024 * 1024)

        env = raw.get("api_key_env", "MODEL_API_KEY")
        if not isinstance(env, str) or not env:
            raise ConfigError("api_key_env must be a non-empty string")
        self.api_key_env = env

        self.allow_flat_state = raw.get("allow_flat_state", True)
        if not isinstance(self.allow_flat_state, bool):
            raise ConfigError("allow_flat_state must be a boolean")

        resources = raw.get("resources") or {}
        if not isinstance(resources, dict):
            raise ConfigError("resources must be an object")
        unknown_resources = sorted(set(resources) - {"require_gpu", "min_gpu_memory_mb", "min_system_memory_mb"})
        if unknown_resources:
            raise ConfigError(f"unknown resources keys: {', '.join(unknown_resources)}")
        self.require_gpu = _bool_option(resources.get("require_gpu", False), "resources.require_gpu")
        self.min_gpu_memory_mb = _non_negative_number(
            resources.get("min_gpu_memory_mb", 0), "resources.min_gpu_memory_mb"
        )
        self.min_system_memory_mb = _non_negative_number(
            resources.get("min_system_memory_mb", 0), "resources.min_system_memory_mb"
        )

        warmup = raw.get("warmup") or {}
        if not isinstance(warmup, dict):
            raise ConfigError("warmup must be an object")
        unknown_warmup = sorted(set(warmup) - {"runs"})
        if unknown_warmup:
            raise ConfigError(f"unknown warmup keys: {', '.join(unknown_warmup)}")
        self.warmup_runs = _positive_int(warmup.get("runs", 1), "warmup.runs")

    def _verify_weights(self, raw: Any) -> str | None:
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise ConfigError("weights must be an object")
        unknown = sorted(set(raw) - {"path", "sha256"})
        if unknown:
            raise ConfigError(f"unknown weights keys: {', '.join(unknown)}")
        path_value = raw.get("path")
        if not isinstance(path_value, str) or not path_value:
            raise ConfigError("weights.path is required")
        path = Path(path_value)
        if not path.is_absolute():
            path = (self.base_dir / path).resolve()
        if not path.is_file():
            raise ConfigError(f"weights.path does not exist: {path}")
        expected = raw.get("sha256")
        if expected is not None:
            if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
                raise ConfigError("weights.sha256 must be a 64-character hex digest")
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            actual = digest.hexdigest()
            if actual.lower() != expected.lower():
                raise ConfigError(f"weights checksum mismatch: expected {expected}, got {actual}")
            return actual.lower()
        return None

    @property
    def state_width(self) -> int:
        return sum(part["width"] for part in self.inputs)

    @property
    def action_width(self) -> int:
        return sum(part["width"] for part in self.outputs)

    def state_parts(self) -> dict[str, int]:
        return {part["part"]: part["width"] for part in self.inputs}

    def action_parts(self) -> dict[str, int]:
        return {part["part"]: part["width"] for part in self.outputs}

    def info(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "backend": self.backend_type,
            "state_parts": self.state_parts(),
            "action_parts": self.action_parts(),
            "state_width": self.state_width,
            "action_width": self.action_width,
            "horizon": self.horizon,
            "action_hz": self.action_hz,
            "inputs": [
                {
                    "part": part["part"],
                    "width": part["width"],
                    "offset": part.get("offset"),
                    "scale": part.get("scale"),
                    "aliases": part["aliases"],
                }
                for part in self.inputs
            ],
            "outputs": [{"part": part["part"], "width": part["width"]} for part in self.outputs],
            "backend_metadata": {**self.backend.metadata, **self.backend.describe()},
            "weights_sha256": self.backend_checksum,
            "stateless": True,
            "endpoints": ["GET /health", "GET /info", "POST /act", "POST /reset"],
        }


def _bool_option(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{name} must be a boolean")
    return value


def _non_negative_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ConfigError(f"{name} must be a non-negative number")
    return float(value)


# --------------------------------------------------------------------------- self checks


def _available_system_memory_mb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                return int(parts[1]) / 1024.0
    except (OSError, ValueError, IndexError):
        return None
    return None


def run_self_checks(config: ModelConfig) -> dict[str, Any]:
    """Verify capacity before accepting traffic; raise ``ConfigError`` on failure."""
    checks: dict[str, Any] = {
        "weights": {
            "ok": True,
            "sha256": config.backend_checksum,
            "verified": config.backend_checksum is not None,
        }
    }

    available_mb = _available_system_memory_mb()
    if config.min_system_memory_mb > 0:
        if available_mb is None:
            raise ConfigError("cannot read MemAvailable to enforce resources.min_system_memory_mb")
        if available_mb < config.min_system_memory_mb:
            raise ConfigError(
                f"system memory self-check failed: {available_mb:.0f} MB available, "
                f"{config.min_system_memory_mb:.0f} MB required"
            )
    checks["system_memory"] = {
        "ok": True,
        "available_mb": round(available_mb, 1) if available_mb is not None else None,
        "min_mb": config.min_system_memory_mb,
    }

    if config.require_gpu or config.min_gpu_memory_mb > 0:
        checks["gpu"] = _check_gpu(config.require_gpu, config.min_gpu_memory_mb)
    else:
        checks["gpu"] = {"ok": True, "checked": False, "detail": "disabled by configuration"}
    return checks


def _check_gpu(require_gpu: bool, min_gpu_memory_mb: float) -> dict[str, Any]:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        if require_gpu or min_gpu_memory_mb > 0:
            raise ConfigError(
                "GPU self-check requested but torch is not installed; install torch or disable resources.require_gpu"
            ) from None
        return {"ok": True, "checked": False, "detail": "torch not installed"}
    if not torch.cuda.is_available():
        if require_gpu or min_gpu_memory_mb > 0:
            raise ConfigError("GPU self-check failed: CUDA is not available")
        return {"ok": True, "checked": False, "detail": "CUDA not available"}
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    free_mb = free_bytes / (1024 * 1024)
    total_mb = total_bytes / (1024 * 1024)
    if free_mb < min_gpu_memory_mb:
        raise ConfigError(
            f"GPU memory self-check failed: {free_mb:.0f} MB free, {min_gpu_memory_mb:.0f} MB required"
        )
    return {
        "ok": True,
        "checked": True,
        "device": torch.cuda.get_device_name(0),
        "free_mb": round(free_mb, 1),
        "total_mb": round(total_mb, 1),
        "min_mb": min_gpu_memory_mb,
    }


def warmup(config: ModelConfig) -> float:
    """Run one or more zero-observation predictions and verify finite outputs."""
    started = time.perf_counter()
    zeros = [0.0] * config.state_width
    for _ in range(config.warmup_runs):
        output = config.backend.predict(zeros)
        if len(output) != config.action_width or not all(math.isfinite(float(v)) for v in output):
            raise ConfigError("warmup failed: backend returned an invalid action vector")
    return round((time.perf_counter() - started) * 1000.0, 3)


# --------------------------------------------------------------------------- request handling


def _numbers(value: Any, width: int, name: str) -> list[float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and width == 1:
        value = [value]
    if not isinstance(value, list) or len(value) != width:
        got = len(value) if isinstance(value, list) else type(value).__name__
        raise RequestError(
            422, "invalid_request", f"observation.state.{name} must be {width} numbers, got {got}"
        )
    numbers: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise RequestError(422, "invalid_request", f"observation.state.{name} must hold numbers")
        number = float(item)
        if not math.isfinite(number):
            raise RequestError(422, "invalid_request", f"observation.state.{name} must be finite")
        numbers.append(number)
    return numbers


def build_observation(config: ModelConfig, observation: Any) -> list[float]:
    """Parse named state parts, validate them and assemble the normalized model input."""
    if not isinstance(observation, dict):
        raise RequestError(422, "invalid_request", "observation must be an object")

    flat: list[float] | None = None
    state = observation.get("state")
    if isinstance(state, list):
        if not config.allow_flat_state:
            raise RequestError(422, "invalid_request", "observation.state must be an object of named parts")
        if len(state) != config.state_width:
            raise RequestError(
                422,
                "invalid_request",
                f"observation.state has {len(state)} values, expected {config.state_width}",
            )
        flat = _numbers(state, config.state_width, "state")
        parts: dict[str, Any] = {}
    elif state is None or isinstance(state, dict):
        parts = dict(state or {})
        for key, value in observation.items():
            if isinstance(key, str) and key.startswith("state."):
                parts.setdefault(key[len("state.") :], value)
    else:
        raise RequestError(422, "invalid_request", "observation.state must be an object or a list")

    normalized: list[float] = []
    cursor = 0
    for part in config.inputs:
        width = part["width"]
        if flat is not None:
            raw = flat[cursor : cursor + width]
        else:
            key = next((name for name in [part["part"], *part["aliases"]] if name in parts), None)
            if key is None:
                raise RequestError(
                    422, "invalid_request", f"observation.state is missing part {part['part']!r}"
                )
            raw = _numbers(parts[key], width, part["part"])
        cursor += width
        values = [float(value) for value in raw]
        if "offset" in part:
            values = [value - offset for value, offset in zip(values, part["offset"])]
        if "scale" in part:
            values = [value * scale for value, scale in zip(values, part["scale"])]
        normalized.extend(values)
    return normalized


def split_actions(config: ModelConfig, output: Any) -> dict[str, list[list[float]]]:
    values = [float(value) for value in output]
    if len(values) != config.action_width or not all(math.isfinite(value) for value in values):
        raise RequestError(500, "internal_error", "the model returned an invalid action vector")
    actions: dict[str, list[list[float]]] = {}
    cursor = 0
    for part in config.outputs:
        width = part["width"]
        actions[part["part"]] = [values[cursor : cursor + width]]
        cursor += width
    return actions


def parse_act_request(config: ModelConfig, body: Any) -> tuple[list[float], dict[str, Any]]:
    if not isinstance(body, dict):
        raise RequestError(400, "invalid_request", "the request body must be a JSON object")
    model = body.get("model")
    if model is not None and not isinstance(model, str):
        raise RequestError(422, "invalid_request", "model must be a string or null")
    session_id = body.get("session_id")
    if session_id is not None and not isinstance(session_id, str):
        raise RequestError(422, "invalid_request", "session_id must be a string or null")
    reset = body.get("reset", False)
    if not isinstance(reset, bool):
        raise RequestError(422, "invalid_request", "reset must be a boolean")
    horizon = body.get("horizon", config.horizon)
    if isinstance(horizon, bool) or not isinstance(horizon, int):
        raise RequestError(422, "invalid_request", "horizon must be an integer")
    if horizon != config.horizon:
        raise RequestError(
            422,
            "invalid_request",
            f"this model returns horizon {config.horizon} at {config.action_hz:g} Hz; horizon must be "
            f"{config.horizon}",
        )
    action_hz = body.get("action_hz", config.action_hz)
    if (
        isinstance(action_hz, bool)
        or not isinstance(action_hz, (int, float))
        or not (math.isfinite(action_hz) and action_hz > 0)
    ):
        raise RequestError(422, "invalid_request", "action_hz must be a finite positive number")
    schema = body.get("action_schema")
    if schema is not None:
        if not isinstance(schema, dict) or schema != config.action_parts():
            raise RequestError(
                422,
                "invalid_request",
                f"action_schema must be {json.dumps(config.action_parts())}",
            )
    if "observation" not in body:
        raise RequestError(422, "invalid_request", "observation is required")
    vector = build_observation(config, body["observation"])
    return vector, {"session_id": session_id, "reset": reset, "action_hz": float(action_hz)}


# --------------------------------------------------------------------------- HTTP


class ActionService:
    """Transport-independent service core; the HTTP handler and tests share it."""

    def __init__(
        self,
        config: ModelConfig,
        api_key: str,
        auth_enabled: bool = True,
        *,
        checks: dict[str, Any] | None = None,
        warmup_ms: float | None = None,
    ) -> None:
        self.config = config
        self.api_key = api_key
        self.auth_enabled = auth_enabled and bool(api_key)
        self.checks = checks or {}
        self.warmup_ms = warmup_ms
        self._lock = threading.Lock()

    def authorized(self, headers: Any) -> bool:
        if not self.auth_enabled:
            return True
        supplied = ""
        auth = headers.get("Authorization", "") or ""
        scheme, _, token = auth.partition(" ")
        if scheme.lower() in ("bearer", "api-key") and token.strip():
            supplied = token.strip()
        elif headers.get("X-API-Key"):
            supplied = headers.get("X-API-Key", "").strip()
        return bool(supplied) and hmac.compare_digest(supplied, self.api_key)

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "model": self.config.model,
            "ready": True,
            "backend": self.config.backend_type,
            "state_dim": self.config.state_width,
            "action_dim": self.config.action_width,
            "state_parts": self.config.state_parts(),
            "action_parts": self.config.action_parts(),
            "horizon": self.config.horizon,
            "action_hz": self.config.action_hz,
            "warmup_ms": self.warmup_ms,
            "checks": self.checks,
        }

    def act(self, body: Any) -> dict[str, Any]:
        vector, meta = parse_act_request(self.config, body)
        started = time.perf_counter()
        with self._lock:
            if meta["reset"]:
                self.config.backend.reset()
            output = self.config.backend.predict(vector)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        actions = split_actions(self.config, output)
        return {
            "actions": actions,
            "horizon": self.config.horizon,
            "action_hz": meta["action_hz"],
            "session_id": meta["session_id"],
            "usage": {"latency_ms": latency_ms},
            "latency_ms": latency_ms,
        }


def make_handler(service: ActionService) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "model-service-template/1.0"
        disable_nagle_algorithm = True

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Client address plus the standard request line; never headers or payloads.
            sys.stderr.write("%s - %s\n" % (self.client_address[0], format % args))

        def _send(self, status: int, payload: Any) -> None:
            data = json.dumps(payload, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def _error(self, error: RequestError) -> None:
            self._send(error.status, {"error": {"code": error.code, "message": error.message}})

        def _read_json(self) -> Any:
            length_header = self.headers.get("Content-Length")
            if length_header is None:
                raise RequestError(411, "length_required", "Content-Length is required")
            try:
                length = int(length_header)
            except ValueError:
                raise RequestError(400, "invalid_request", "Content-Length is not a valid integer") from None
            if length < 0:
                raise RequestError(400, "invalid_request", "Content-Length is negative")
            if length > service.config.max_body_bytes:
                raise RequestError(
                    413,
                    "payload_too_large",
                    f"request body exceeds {service.config.max_body_bytes} bytes",
                )
            data = self.rfile.read(length)
            if len(data) != length:
                raise RequestError(400, "invalid_request", "request body is incomplete")
            try:
                return json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                raise RequestError(400, "invalid_request", "request body is not valid JSON") from None

        def _require_auth(self) -> None:
            if not service.authorized(self.headers):
                raise RequestError(401, "unauthorized", "missing or invalid API key")

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            try:
                if path == "/health":
                    self._send(200, service.health())
                elif path == "/info":
                    self._require_auth()
                    self._send(200, service.config.info())
                elif path in ("/act", "/reset"):
                    raise RequestError(405, "method_not_allowed", "use POST for this endpoint")
                else:
                    raise RequestError(404, "not_found", f"unknown path {path!r}")
            except RequestError as error:
                self._error(error)
            except Exception:  # noqa: BLE001
                import traceback

                traceback.print_exc(file=sys.stderr)
                self._error(RequestError(500, "internal_error", "internal server error"))

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            try:
                if path not in ("/act", "/reset"):
                    if path in ("/health", "/info"):
                        raise RequestError(405, "method_not_allowed", "use GET for this endpoint")
                    raise RequestError(404, "not_found", f"unknown path {path!r}")
                self._require_auth()
                body = self._read_json()
                if path == "/reset":
                    if not isinstance(body, dict):
                        raise RequestError(400, "invalid_request", "the request body must be a JSON object")
                    seed = body.get("seed")
                    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
                        raise RequestError(422, "invalid_request", "seed must be an integer or null")
                    with service._lock:
                        service.config.backend.reset()
                    self._send(200, {"ok": True, "model": service.config.model})
                    return
                self._send(200, service.act(body))
            except RequestError as error:
                self._error(error)
            except Exception:  # noqa: BLE001
                import traceback

                traceback.print_exc(file=sys.stderr)
                self._error(RequestError(500, "internal_error", "internal server error"))

    return Handler


def serve(
    config_path: Path,
    host: str,
    port: int,
    *,
    api_key: str | None = None,
    no_auth: bool = False,
) -> None:
    config = ModelConfig(config_path)
    checks = run_self_checks(config)
    warmup_ms = warmup(config)

    key = "" if no_auth else (api_key or os.environ.get(config.api_key_env, "").strip())
    if not no_auth and not key:
        key = secrets.token_urlsafe(32)
    service = ActionService(
        config, key, auth_enabled=not no_auth, checks=checks, warmup_ms=warmup_ms
    )

    server = ThreadingHTTPServer((host, port), make_handler(service))
    bound_host, bound_port = server.server_address[:2]
    display_host = "127.0.0.1" if bound_host in ("0.0.0.0", "::") else bound_host
    urls = [f"http://{display_host}:{bound_port}"]
    ready = {
        "model": config.model,
        "backend": config.backend_type,
        "urls": urls,
        "act_url": urls[0] + "/act",
        "api_key": "disabled" if no_auth else key,
        "state_parts": config.state_parts(),
        "action_parts": config.action_parts(),
        "horizon": config.horizon,
        "action_hz": config.action_hz,
        "warmup_ms": warmup_ms,
        "checks": checks,
    }
    print("READY " + json.dumps(ready, ensure_ascii=False), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(os.environ.get("MODEL_CONFIG", "config.json")),
        help="model JSON config file (default: $MODEL_CONFIG or config.json)",
    )
    parser.add_argument(
        "--host", default=os.environ.get("MODEL_HOST", "0.0.0.0"), help="listen address (default 0.0.0.0)"
    )
    parser.add_argument(
        "--port", type=int, default=int(os.environ.get("MODEL_PORT", "8200")), help="listen port (default 8200)"
    )
    parser.add_argument("--api-key", default=None, help="override the key from the config's api_key_env")
    parser.add_argument("--no-auth", action="store_true", help="disable auth; isolated tests only")
    args = parser.parse_args(argv)
    try:
        serve(args.config, args.host, args.port, api_key=args.api_key, no_auth=args.no_auth)
    except ConfigError as error:
        print(f"config error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
