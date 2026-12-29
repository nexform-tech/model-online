#!/usr/bin/env python3
"""Config-driven HTTP action worker for embodied-inference-server (http_vla /act contract).

The service is intentionally generic: every model-specific detail (weights, input/output part
names and widths, per-part normalization offsets, horizon, action_hz, auth env var, optional
``postprocess``) lives in a model bundle's JSON config file. The engine also maintains
per-session state for inputs declared with ``"source": "session"`` (for example a policy's
``last_action`` feedback) and clears it on ``reset`` / ``POST /reset``. Adding another model
means writing another config; adding another weight format means registering a backend.

Usage:
    MODEL_API_KEY=<token> python server.py --config <bundle>/config.json --host 0.0.0.0 --port 8200
    python server.py --config <bundle>/config.json --no-auth          # isolated tests only

The first stdout line is ``READY {...}`` with the resolved model, URL, auth key (or
"disabled"), state/action parts, horizon, action_hz and warmup time.
"""

from __future__ import annotations

import argparse
import hmac
import json
import math
import os
import re
import secrets
import sys
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import numpy as np

PART_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
DEFAULT_API_KEY_ENVS = ("MODEL_API_KEY",)
SUPPORTED_BACKENDS: dict[str, type["Backend"]] = {}


class ConfigError(ValueError):
    """The model config file is invalid."""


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
    horizon = 1  # how many rows one call can return; stateless MLPs are single-step
    metadata: dict[str, Any] = {}

    def predict(self, observation: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def reset(self) -> None:
        """Clear per-episode state; a no-op for stateless backends."""


class MLPNPZBackend(Backend):
    """NumPy MLP exported as ``W{i}`` / ``b{i}`` layers with ELU(alpha=1) hidden activations.

    Extra non-weight arrays are kept as read-only metadata and exposed via ``/info``.
    """

    type = "mlp_npz"
    horizon = 1

    def __init__(self, options: dict[str, Any], base_dir: Path) -> None:
        path = Path(str(options.get("path", "")))
        if not str(path) or str(path) == ".":
            raise ConfigError("backend.path is required for mlp_npz")
        if not path.is_absolute():
            path = (base_dir / path).resolve()
        if not path.is_file():
            raise ConfigError(f"backend.path does not exist: {path}")
        with np.load(path, allow_pickle=False) as archive:
            names = set(archive.files)
            weight_indexes = sorted(
                int(name[1:]) for name in names if re.fullmatch(r"W\d+", name)
            )
            if not weight_indexes:
                raise ConfigError(f"{path}: no W0..Wn layers found")
            if weight_indexes != list(range(len(weight_indexes))):
                raise ConfigError(f"{path}: weight layers must be W0..W{len(weight_indexes) - 1}")
            self.W = [archive[f"W{i}"].astype(np.float64) for i in weight_indexes]
            self.b = []
            for i in weight_indexes:
                if f"b{i}" not in names:
                    raise ConfigError(f"{path}: missing bias b{i}")
                self.b.append(archive[f"b{i}"].astype(np.float64))
            self.metadata = {
                name: np.asarray(archive[name]).tolist()
                for name in sorted(names)
                if not re.fullmatch(r"[Wb]\d+", name) and archive[name].size <= 64
            }
        for i, (weight, bias) in enumerate(zip(self.W, self.b)):
            if weight.ndim != 2 or bias.ndim != 1 or weight.shape[0] != bias.shape[0]:
                raise ConfigError(f"{path}: layer {i} has inconsistent shapes {weight.shape} / {bias.shape}")
            if i > 0 and self.W[i - 1].shape[0] != weight.shape[1]:
                raise ConfigError(
                    f"{path}: layer {i} expects {weight.shape[1]} inputs, layer {i - 1} outputs "
                    f"{self.W[i - 1].shape[0]}"
                )
        self.input_width = int(self.W[0].shape[1])
        self.output_width = int(self.W[-1].shape[0])
        self.path = str(path)

    def predict(self, observation: np.ndarray) -> np.ndarray:
        x = np.asarray(observation, dtype=np.float64).reshape(-1)
        for i, (weight, bias) in enumerate(zip(self.W, self.b)):
            x = weight @ x + bias
            if i < len(self.W) - 1:
                x = np.where(x > 0.0, x, np.expm1(np.minimum(x, 0.0)))  # ELU(alpha=1)
        return x.astype(np.float32)


def register_backend(kind: str, factory: Callable[[dict[str, Any], Path], Backend]) -> None:
    SUPPORTED_BACKENDS[kind] = factory  # type: ignore[assignment]


register_backend(MLPNPZBackend.type, MLPNPZBackend)


# --------------------------------------------------------------------------- postprocess

POSTPROCESS_TYPES: dict[str, type["Postprocess"]] = {}


class Postprocess:
    """Generic, per-session postprocessing of a raw model action vector.

    Implementations turn a backend's raw output into the command vector the client can
    execute directly (for example joint targets). State is per model session; ``clone()``
    returns an isolated instance with freshly reset state.
    """

    type = "base"

    def reset(self) -> None:
        raise NotImplementedError

    def __call__(self, raw: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def clone(self) -> "Postprocess":
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        return {"type": self.type}


class EmaWindowPostprocess(Postprocess):
    """Normalized action -> clipped/scaled -> (ready ± span) EMA -> slew -> level offset."""

    type = "ema_window"
    _ALLOWED = {
        "type",
        "feedback_part",
        "action_scale",
        "clip",
        "ema_alpha",
        "ready",
        "span",
        "max_speed",
        "control_dt",
        "control_hz",
        "level_offset",
        "level_offset_env",
    }

    def __init__(self, options: dict[str, Any], width: int) -> None:
        unknown = sorted(set(options) - self._ALLOWED)
        if unknown:
            raise ConfigError(f"unknown postprocess keys: {', '.join(unknown)}")
        self.width = int(width)
        if self.width <= 0:
            raise ConfigError("postprocess needs a positive action width")

        self.action_scale = _positive_float(options.get("action_scale", 1.0), "postprocess.action_scale")
        clip = options.get("clip", [-1.0, 1.0])
        if (
            not isinstance(clip, list)
            or len(clip) != 2
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in clip)
            or not all(math.isfinite(float(v)) for v in clip)
            or float(clip[0]) >= float(clip[1])
        ):
            raise ConfigError("postprocess.clip must be [low, high] with low < high")
        self.clip = (float(clip[0]), float(clip[1]))

        alpha = options.get("ema_alpha", 1.0)
        if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not (
            math.isfinite(alpha) and 0 < alpha <= 1
        ):
            raise ConfigError("postprocess.ema_alpha must be in (0, 1]")
        self.ema_alpha = float(alpha)

        ready = options.get("ready")
        span = options.get("span")
        if (ready is None) != (span is None):
            raise ConfigError("postprocess.ready and postprocess.span must be provided together")
        self.ready = self._vector(ready, "postprocess.ready", None) if ready is not None else None
        if span is not None:
            span_values = self._vector(span, "postprocess.span", None)
            if np.any(span_values <= 0):
                raise ConfigError("postprocess.span values must be positive")
            self.span = span_values
        else:
            self.span = None

        max_speed = options.get("max_speed")
        dt = options.get("control_dt")
        control_hz = options.get("control_hz")
        self.rate: float | None = None
        if max_speed is not None or dt is not None or control_hz is not None:
            speed = _positive_float(max_speed, "postprocess.max_speed")
            if dt is not None:
                if control_hz is not None:
                    raise ConfigError("postprocess takes control_dt or control_hz, not both")
                control_dt = _positive_float(dt, "postprocess.control_dt")
            else:
                control_dt = 1.0 / _positive_float(control_hz, "postprocess.control_hz")
            self.rate = speed * control_dt

        level_offset = self._vector(options.get("level_offset"), "postprocess.level_offset", 0.0)
        env_name = options.get("level_offset_env")
        self.level_offset_env = env_name
        if env_name is not None:
            if not isinstance(env_name, str) or not env_name:
                raise ConfigError("postprocess.level_offset_env must be a non-empty string")
            raw_env = os.environ.get(env_name, "").strip()
            if raw_env:
                try:
                    parsed = json.loads(raw_env)
                except ValueError:
                    parsed = [item.strip() for item in raw_env.split(",") if item.strip()]
                level_offset = self._vector(parsed, f"environment {env_name}", None)
        self.level_offset = level_offset
        self.feedback_part = options.get("feedback_part")
        if self.feedback_part is not None and not isinstance(self.feedback_part, str):
            raise ConfigError("postprocess.feedback_part must be a string")
        self.prev_target = np.zeros(self.width, dtype=np.float64)
        self.target_model = np.zeros(self.width, dtype=np.float64)
        self.last_feedback = np.zeros(self.width, dtype=np.float64)
        self.reset()

    def _vector(self, value: Any, name: str, default: float | None) -> np.ndarray:
        if value is None:
            if default is None:
                raise ConfigError(f"{name} is required")
            value = [default] * self.width
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            value = [value] * self.width
        if not isinstance(value, list) or len(value) != self.width:
            raise ConfigError(f"{name} must be {self.width} numbers")
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
            raise ConfigError(f"{name} must hold numbers")
        arr = np.asarray(value, dtype=np.float64)
        if not np.isfinite(arr).all():
            raise ConfigError(f"{name} must be finite")
        return arr

    def reset(self) -> None:
        self.target_model = (
            self.ready.copy() if self.ready is not None else np.zeros(self.width, dtype=np.float64)
        )
        self.prev_target = self.target_model.copy()
        self.last_feedback = np.zeros(self.width, dtype=np.float64)

    def clone(self) -> "EmaWindowPostprocess":
        other = object.__new__(type(self))
        other.__dict__.update(self.__dict__)
        other.reset()
        return other

    def describe(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "width": self.width,
            "action_scale": self.action_scale,
            "clip": list(self.clip),
            "ema_alpha": self.ema_alpha,
            "windowed": self.ready is not None,
            "slew": self.rate is not None,
            "level_offset_env": self.level_offset_env,
        }

    def __call__(self, raw: np.ndarray) -> np.ndarray:
        values = np.asarray(raw, dtype=np.float64).reshape(-1)
        if values.shape != (self.width,) or not np.isfinite(values).all():
            raise RequestError(500, "internal_error", "the model returned an invalid action vector")
        scaled = np.clip(values * self.action_scale, self.clip[0], self.clip[1])
        # The policy's last_action feedback is the scaled/clipped action entering the EMA.
        self.last_feedback = scaled.copy()
        if self.ready is not None and self.span is not None:
            lower = self.ready - self.span
            upper = self.ready + self.span
            target = (scaled + 1.0) * 0.5 * (upper - lower) + lower
            ema = self.ema_alpha * target + (1.0 - self.ema_alpha) * self.prev_target
            ema = np.clip(ema, lower, upper)
            self.prev_target = ema
        else:
            ema = self.ema_alpha * scaled + (1.0 - self.ema_alpha) * self.prev_target
            self.prev_target = ema
        if self.rate is not None:
            delta = np.clip(ema - self.target_model, -self.rate, self.rate)
            self.target_model = self.target_model + delta
        else:
            self.target_model = ema
        return self.target_model - self.level_offset


POSTPROCESS_TYPES[EmaWindowPostprocess.type] = EmaWindowPostprocess


def _positive_float(value: Any, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not (
        math.isfinite(float(value)) and float(value) > 0
    ):
        raise ConfigError(f"{name} must be a finite positive number")
    return float(value)


# --------------------------------------------------------------------------- config


def _part_list(raw: Any, field: str, *, allow_source: bool = False) -> list[dict[str, Any]]:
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
        if not isinstance(width, int) or isinstance(width, bool) or width <= 0:
            raise ConfigError(f"{field}[{index}].width must be a positive integer")
        seen.add(name)
        part: dict[str, Any] = {"part": name, "width": width}
        source = item.get("source", "client")
        if source not in ("client", "session"):
            raise ConfigError(f"{field}[{index}].source must be 'client' or 'session'")
        if source == "session" and not allow_source:
            raise ConfigError(f"{field}[{index}] does not take source")
        part["source"] = source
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

    def __init__(self, path: Path) -> None:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ConfigError(f"cannot read config {path}: {error}") from None
        if not isinstance(raw, dict):
            raise ConfigError("the config must be a JSON object")
        allowed = {
            "model",
            "backend",
            "inputs",
            "outputs",
            "horizon",
            "action_hz",
            "max_body_mb",
            "api_key_env",
            "allow_flat_state",
            "postprocess",
        }
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ConfigError(f"unknown config keys: {', '.join(unknown)}")

        model = raw.get("model")
        if not isinstance(model, str) or not model.strip():
            raise ConfigError("model must be a non-empty string")
        self.model = model.strip()
        self.base_dir = path.resolve().parent

        backend_raw = raw.get("backend")
        if not isinstance(backend_raw, dict):
            raise ConfigError("backend must be an object")
        kind = backend_raw.get("type")
        if kind not in SUPPORTED_BACKENDS:
            raise ConfigError(
                f"unknown backend type {kind!r}; available: {', '.join(sorted(SUPPORTED_BACKENDS))}"
            )
        options = {key: value for key, value in backend_raw.items() if key != "type"}
        self.backend: Backend = SUPPORTED_BACKENDS[kind](options, self.base_dir)
        self.backend_type = str(kind)

        self.inputs = _part_list(raw.get("inputs"), "inputs", allow_source=True)
        self.outputs = _part_list(raw.get("outputs"), "outputs")
        for part in self.outputs:
            if "offset" in part or "scale" in part:
                raise ConfigError("outputs do not take offset/scale")
            if part.get("source", "client") != "client":
                raise ConfigError("outputs do not take source")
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
        if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
            raise ConfigError("horizon must be a positive integer")
        if horizon != self.backend.horizon:
            raise ConfigError(
                f"backend {kind!r} is single-step and returns {self.backend.horizon} row(s), "
                f"so horizon must be {self.backend.horizon}"
            )
        self.horizon = horizon

        action_hz = raw.get("action_hz", 20.0)
        if not isinstance(action_hz, (int, float)) or isinstance(action_hz, bool) or not (
            math.isfinite(action_hz) and action_hz > 0
        ):
            raise ConfigError("action_hz must be a finite positive number")
        self.action_hz = float(action_hz)

        max_body_mb = raw.get("max_body_mb", 32)
        if not isinstance(max_body_mb, (int, float)) or isinstance(max_body_mb, bool) or max_body_mb <= 0:
            raise ConfigError("max_body_mb must be a positive number")
        self.max_body_bytes = int(max_body_mb * 1024 * 1024)

        env = raw.get("api_key_env", "MODEL_API_KEY")
        if not isinstance(env, str) or not env:
            raise ConfigError("api_key_env must be a non-empty string")
        self.api_key_env = env
        self.allow_flat_state = raw.get("allow_flat_state", True)
        if not isinstance(self.allow_flat_state, bool):
            raise ConfigError("allow_flat_state must be a boolean")

        self.postprocess: Postprocess | None = None
        self.feedback_part: str | None = None
        post_raw = raw.get("postprocess")
        if post_raw is not None:
            if not isinstance(post_raw, dict):
                raise ConfigError("postprocess must be an object")
            kind = post_raw.get("type")
            if kind not in POSTPROCESS_TYPES:
                raise ConfigError(
                    f"unknown postprocess type {kind!r}; available: {', '.join(sorted(POSTPROCESS_TYPES))}"
                )
            options = {key: value for key, value in post_raw.items() if key != "type"}
            self.postprocess = POSTPROCESS_TYPES[kind](options, self.action_width)
            feedback = getattr(self.postprocess, "feedback_part", None)
            if feedback is not None:
                if feedback not in self.session_state_parts():
                    raise ConfigError(
                        f"postprocess.feedback_part {feedback!r} must name an input part with source 'session'"
                    )
                if self.session_state_parts()[feedback] != self.action_width:
                    raise ConfigError(
                        f"postprocess.feedback_part {feedback!r} width must equal output width "
                        f"{self.action_width}"
                    )
                self.feedback_part = feedback
        self.source_path = str(path)

    @property
    def state_width(self) -> int:
        return sum(part["width"] for part in self.inputs)

    @property
    def action_width(self) -> int:
        return sum(part["width"] for part in self.outputs)

    def state_parts(self) -> dict[str, int]:
        return {part["part"]: part["width"] for part in self.inputs}

    def client_state_parts(self) -> dict[str, int]:
        return {
            part["part"]: part["width"] for part in self.inputs if part.get("source", "client") == "client"
        }

    def session_state_parts(self) -> dict[str, int]:
        return {
            part["part"]: part["width"] for part in self.inputs if part.get("source") == "session"
        }

    @property
    def stateless(self) -> bool:
        return self.postprocess is None and not self.session_state_parts()

    def action_parts(self) -> dict[str, int]:
        return {part["part"]: part["width"] for part in self.outputs}

    def info(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "backend": self.backend_type,
            "state_parts": self.state_parts(),
            "client_state_parts": self.client_state_parts(),
            "session_state_parts": self.session_state_parts(),
            "action_parts": self.action_parts(),
            "state_width": self.state_width,
            "action_width": self.action_width,
            "horizon": self.horizon,
            "action_hz": self.action_hz,
            "inputs": [
                {
                    "part": part["part"],
                    "width": part["width"],
                    "source": part.get("source", "client"),
                    "offset": part.get("offset"),
                    "scale": part.get("scale"),
                    "aliases": part["aliases"],
                }
                for part in self.inputs
            ],
            "outputs": [{"part": part["part"], "width": part["width"]} for part in self.outputs],
            "postprocess": self.postprocess.describe() if self.postprocess is not None else None,
            "backend_metadata": self.backend.metadata,
            "stateless": self.stateless,
            "endpoints": ["GET /health", "GET /info", "POST /act", "POST /reset"],
        }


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
        if not isinstance(item, (int, float)) or isinstance(item, bool):
            raise RequestError(422, "invalid_request", f"observation.state.{name} must hold numbers")
        number = float(item)
        if not math.isfinite(number):
            raise RequestError(422, "invalid_request", f"observation.state.{name} must be finite")
        numbers.append(number)
    return numbers


def build_observation(
    config: ModelConfig,
    observation: Any,
    session_parts: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Parse the named state parts, validate them and assemble the normalized model input.

    Parts with ``source: session`` are supplied by the service's per-session state and are
    not required from the client; any client-provided value for such a part is ignored.
    """
    if not isinstance(observation, dict):
        raise RequestError(422, "invalid_request", "observation must be an object")
    session_parts = session_parts or {}

    flat: list[float] | None = None
    flat_client_only = False
    state = observation.get("state")
    client_width = sum(config.client_state_parts().values())
    if isinstance(state, list):
        if not config.allow_flat_state:
            raise RequestError(422, "invalid_request", "observation.state must be an object of named parts")
        if len(state) == config.state_width:
            flat = _numbers(state, config.state_width, "state")
        elif config.session_state_parts() and len(state) == client_width:
            flat = _numbers(state, client_width, "state")
            flat_client_only = True
        else:
            raise RequestError(
                422,
                "invalid_request",
                f"observation.state has {len(state)} values, expected {config.state_width}",
            )
        parts: dict[str, Any] = {}
    elif state is None or isinstance(state, dict):
        parts = dict(state or {})
        # DreamAPI raw observations carry flat keys such as "state.arm_q".
        for key, value in observation.items():
            if isinstance(key, str) and key.startswith("state."):
                parts.setdefault(key[len("state.") :], value)
    else:
        raise RequestError(422, "invalid_request", "observation.state must be an object or a list")

    normalized: list[np.ndarray] = []
    cursor = 0
    for part in config.inputs:
        width = part["width"]
        if part.get("source") == "session":
            if flat is not None and not flat_client_only:
                cursor += width
            if part["part"] not in session_parts:
                raise RequestError(
                    500, "internal_error", f"session state is missing part {part['part']!r}"
                )
            raw = np.asarray(session_parts[part["part"]], dtype=np.float64).reshape(-1)
            if raw.shape != (width,):
                raise RequestError(
                    500, "internal_error", f"session state part {part['part']!r} has wrong width"
                )
        elif flat is not None:
            if flat_client_only:
                raw = flat[cursor : cursor + width]
                cursor += width
            else:
                raw = flat[cursor : cursor + width]
                cursor += width
        else:
            key = next(
                (name for name in [part["part"], *part["aliases"]] if name in parts),
                None,
            )
            if key is None:
                raise RequestError(
                    422, "invalid_request", f"observation.state is missing part {part['part']!r}"
                )
            raw = _numbers(parts[key], width, part["part"])
            cursor += width
        values = np.asarray(raw, dtype=np.float64)
        if "offset" in part:
            values = values - np.asarray(part["offset"], dtype=np.float64)
        if "scale" in part:
            values = values * np.asarray(part["scale"], dtype=np.float64)
        normalized.append(values)
    return np.concatenate(normalized).astype(np.float32)


def split_actions(config: ModelConfig, output: np.ndarray) -> dict[str, list[list[float]]]:
    values = np.asarray(output, dtype=np.float64).reshape(-1)
    if values.shape[0] != config.action_width or not np.isfinite(values).all():
        raise RequestError(500, "internal_error", "the model returned an invalid action vector")
    actions: dict[str, list[list[float]]] = {}
    cursor = 0
    for part in config.outputs:
        width = part["width"]
        actions[part["part"]] = [values[cursor : cursor + width].tolist()]
        cursor += width
    return actions


def parse_act_request(config: ModelConfig, body: Any) -> tuple[dict[str, Any], dict[str, Any]]:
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
    if not isinstance(horizon, int) or isinstance(horizon, bool):
        raise RequestError(422, "invalid_request", "horizon must be an integer")
    if horizon != config.horizon:
        raise RequestError(
            422,
            "invalid_request",
            f"this model is single-step at {config.action_hz:g} Hz; horizon must be {config.horizon}",
        )
    action_hz = body.get("action_hz", config.action_hz)
    if not isinstance(action_hz, (int, float)) or isinstance(action_hz, bool) or not (
        math.isfinite(action_hz) and action_hz > 0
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
    if not isinstance(body["observation"], dict):
        raise RequestError(422, "invalid_request", "observation must be an object")
    return body["observation"], {
        "session_id": session_id,
        "reset": reset,
        "action_hz": float(action_hz),
    }


# --------------------------------------------------------------------------- HTTP


class _Session:
    """Per-session model state: server-managed input parts and postprocess state."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.parts: dict[str, np.ndarray] = {}
        self.postprocess: Postprocess | None = None
        self.reset()

    def reset(self) -> None:
        self.parts = {
            part["part"]: np.zeros(part["width"], dtype=np.float64)
            for part in self.config.inputs
            if part.get("source") == "session"
        }
        self.postprocess = (
            self.config.postprocess.clone() if self.config.postprocess is not None else None
        )


class ActionService:
    """Transport-independent service core; the HTTP handler and tests share it."""

    MAX_SESSIONS = 256

    def __init__(self, config: ModelConfig, api_key: str, auth_enabled: bool = True) -> None:
        self.config = config
        self.api_key = api_key
        self.auth_enabled = auth_enabled and bool(api_key)
        self._lock = threading.Lock()
        self._sessions: "OrderedDict[str, _Session]" = OrderedDict()

    def _session(self, session_id: str | None) -> _Session:
        key = session_id or ""
        session = self._sessions.get(key)
        if session is None:
            session = _Session(self.config)
            self._sessions[key] = session
            while len(self._sessions) > self.MAX_SESSIONS:
                self._sessions.popitem(last=False)
        else:
            self._sessions.move_to_end(key)
        return session

    def reset(self, session_id: str | None = None) -> None:
        """Clear one session's state, or all sessions when ``session_id`` is omitted."""
        with self._lock:
            if session_id is None:
                self._sessions.clear()
            else:
                self._sessions.pop(session_id or "", None)
            self.config.backend.reset()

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
            "state_dim": self.config.state_width,
            "action_dim": self.config.action_width,
            "state_parts": self.config.state_parts(),
            "client_state_parts": self.config.client_state_parts(),
            "session_state_parts": self.config.session_state_parts(),
            "action_parts": self.config.action_parts(),
            "horizon": self.config.horizon,
            "action_hz": self.config.action_hz,
            "stateless": self.config.stateless,
        }

    def act(self, body: Any) -> dict[str, Any]:
        observation, meta = parse_act_request(self.config, body)
        started = time.perf_counter()
        with self._lock:
            session = self._session(meta["session_id"])
            if meta["reset"]:
                self.config.backend.reset()
                session.reset()
            vector = build_observation(self.config, observation, session.parts)
            raw_output = np.asarray(
                self.config.backend.predict(vector), dtype=np.float64
            ).reshape(-1)
            if (
                raw_output.shape != (self.config.action_width,)
                or not np.isfinite(raw_output).all()
            ):
                raise RequestError(500, "internal_error", "the model returned an invalid action vector")
            if session.postprocess is not None:
                output = session.postprocess(raw_output)
                feedback = session.postprocess.last_feedback
            else:
                output = raw_output
                feedback = raw_output
            if self.config.feedback_part is not None:
                session.parts[self.config.feedback_part] = np.asarray(
                    feedback, dtype=np.float64
                ).reshape(-1).copy()
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        actions = split_actions(self.config, output)
        # Count each input state value as one input token and each returned action value as one
        # output token so upstreams can meter usage.
        input_tokens = int(vector.size)
        output_tokens = int(output.size)
        return {
            "actions": actions,
            "horizon": self.config.horizon,
            "action_hz": meta["action_hz"],
            "session_id": meta["session_id"],
            "usage": {
                "latency_ms": latency_ms,
                "prompt_tokens": input_tokens,
                "completion_tokens": output_tokens,
            },
            "latency_ms": latency_ms,
        }


def make_handler(service: ActionService) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "model-online-action/1.0"
        # Keep-alive replies write headers and body separately; without TCP_NODELAY the Nagle /
        # delayed-ACK interaction adds ~40 ms to every 50 Hz request.
        disable_nagle_algorithm = True

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Client address, method, path and status only; never headers or payloads.
            sys.stderr.write(
                "%s - %s\n"
                % (self.client_address[0], format % args)
            )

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
                    if path == "/health" or path == "/info":
                        raise RequestError(405, "method_not_allowed", "use GET for this endpoint")
                    raise RequestError(404, "not_found", f"unknown path {path!r}")
                self._require_auth()
                body = self._read_json()
                if path == "/reset":
                    if not isinstance(body, dict):
                        raise RequestError(400, "invalid_request", "the request body must be a JSON object")
                    seed = body.get("seed")
                    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
                        raise RequestError(422, "invalid_request", "seed must be an integer or null")
                    session_id = body.get("session_id")
                    if session_id is not None and not isinstance(session_id, str):
                        raise RequestError(422, "invalid_request", "session_id must be a string or null")
                    service.reset(session_id)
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
    started = time.perf_counter()
    with np.errstate(all="ignore"):
        config.backend.predict(np.zeros(config.state_width, dtype=np.float32))
    warmup_ms = round((time.perf_counter() - started) * 1000.0, 3)

    key = "" if no_auth else (api_key or os.environ.get(config.api_key_env, "").strip())
    if not no_auth and not key:
        key = secrets.token_urlsafe(32)
    service = ActionService(config, key, auth_enabled=not no_auth)

    server = ThreadingHTTPServer((host, port), make_handler(service))
    bound_host, bound_port = server.server_address[:2]
    display_host = "localhost" if bound_host in ("0.0.0.0", "::") else bound_host
    urls = [f"http://{display_host}:{bound_port}"]
    ready = {
        "model": config.model,
        "urls": urls,
        "act_url": urls[0] + "/act",
        "api_key": "disabled" if no_auth else key,
        "state_parts": config.state_parts(),
        "action_parts": config.action_parts(),
        "horizon": config.horizon,
        "action_hz": config.action_hz,
        "warmup_ms": warmup_ms,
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
    parser.add_argument("--config", type=Path, required=True, help="model JSON config file")
    parser.add_argument("--host", default="0.0.0.0", help="listen address (default 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8200, help="listen port (default 8200)")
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
