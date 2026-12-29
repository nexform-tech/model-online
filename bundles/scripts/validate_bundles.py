#!/usr/bin/env python3
"""Validate model bundles in this repository.

Checks manifest/config consistency, the engine config contract, gitignore coverage for
weights, and (when present locally) the weight sha256 recorded in manifest.json.
Mirrors 交付物拆分与独立项目方案.md §六 CI/门禁清单 item 3 + item 6.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHT_PATTERNS = ("*.npz", "*.pt", "*.pth", "*.onnx", "*.ckpt", "*.safetensors")
RESIDUE_NAMES = (".env", "__pycache__", ".pytest_cache", ".venv")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

errors: list[str] = []
notes: list[str] = []


def fail(message: str) -> None:
    errors.append(message)


def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        fail(f"{path.relative_to(ROOT)}: invalid JSON: {exc}")
        return None


def git_tracked_files() -> list[str] | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except Exception:  # noqa: BLE001
        return None
    return [line for line in out.splitlines() if line]


def ignore_patterns() -> list[str]:
    patterns: list[str] = []
    for gitignore in (ROOT / ".gitignore",):
        if gitignore.exists():
            for line in gitignore.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    patterns.append(line)
    return patterns


def is_ignored_weight(name: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(name, pattern) for pattern in patterns)


def validate_bundle(bundle_dir: Path) -> None:
    rel = bundle_dir.relative_to(ROOT)
    manifest_path = bundle_dir / "manifest.json"
    config_path = bundle_dir / "config.json"
    if not manifest_path.exists() or not config_path.exists():
        fail(f"{rel}: manifest.json and config.json are required")
        return
    manifest = load_json(manifest_path)
    config = load_json(config_path)
    if manifest is None or config is None:
        return

    name = manifest.get("name")
    if name != bundle_dir.name:
        fail(f"{rel}: manifest.name {name!r} must match directory name")
    for key in ("version", "model", "engine", "weight", "platform_model"):
        if key not in manifest:
            fail(f"{rel}: manifest missing {key!r}")
    if manifest.get("requires_client_task_plugin") is not False:
        fail(f"{rel}: manifest.requires_client_task_plugin must be false")

    engine = manifest.get("engine") or {}
    if not engine.get("min_version"):
        fail(f"{rel}: manifest.engine.min_version missing")
    if not isinstance(engine.get("config_contract"), int):
        fail(f"{rel}: manifest.engine.config_contract must be an integer")

    weight = manifest.get("weight") or {}
    filename = weight.get("filename")
    sha = weight.get("sha256")
    if not filename:
        fail(f"{rel}: manifest.weight.filename missing")
    elif not is_ignored_weight(filename, WEIGHT_PATTERNS):
        fail(f"{rel}: weight filename {filename!r} is not a recognized weight extension")
    if not isinstance(sha, str) or not SHA256_RE.match(sha):
        fail(f"{rel}: manifest.weight.sha256 must be a 64-char hex digest")
    if weight.get("tracked_in_git") is not False:
        fail(f"{rel}: manifest.weight.tracked_in_git must be false")
    if not weight.get("acquisition"):
        fail(f"{rel}: manifest.weight.acquisition missing")

    if config.get("model") != manifest.get("model"):
        fail(f"{rel}: config.model does not match manifest.model")
    backend = config.get("backend") or {}
    backend_path = backend.get("path")
    if not backend_path or Path(backend_path).name != filename:
        fail(f"{rel}: config.backend.path {backend_path!r} must point at manifest weight {filename!r}")

    inputs = config.get("inputs") or []
    outputs = config.get("outputs") or []
    if not inputs or not outputs:
        fail(f"{rel}: config.inputs and config.outputs must be non-empty")
    input_width = sum(int(item.get("width", 0)) for item in inputs)
    output_width = sum(int(item.get("width", 0)) for item in outputs)
    action_schema = (manifest.get("platform_model") or {}).get("action_schema") or {}
    if sum(int(v) for v in action_schema.values()) != output_width:
        fail(f"{rel}: manifest platform_model.action_schema width != config.outputs width ({output_width})")
    state_parts = (manifest.get("platform_model") or {}).get("state_parts") or {}
    session_parts = (manifest.get("platform_model") or {}).get("session_state_parts") or {}
    for item in inputs:
        part = item.get("part")
        width = int(item.get("width", 0))
        if item.get("source") == "session":
            if session_parts.get(part) != width:
                fail(f"{rel}: session input {part!r} must match manifest.session_state_parts")
        elif state_parts.get(part) != width:
            fail(f"{rel}: client input {part!r} must match manifest.state_parts")
    if input_width <= 0:
        fail(f"{rel}: input width must be positive")

    postprocess = config.get("postprocess")
    if postprocess is not None:
        if not isinstance(postprocess, dict) or postprocess.get("type") != "ema_window":
            fail(f"{rel}: unsupported postprocess type (expected generic ema_window)")
        else:
            feedback = postprocess.get("feedback_part")
            feedback_inputs = [i for i in inputs if i.get("part") == feedback and i.get("source") == "session"]
            if not feedback_inputs:
                fail(f"{rel}: postprocess.feedback_part {feedback!r} must be a session input part")
            for field in ("ready", "span"):
                if len(postprocess.get(field, [])) != output_width:
                    fail(f"{rel}: postprocess.{field} length must equal output width ({output_width})")
            level_offset = postprocess.get("level_offset")
            if level_offset is not None and any(float(v) != 0.0 for v in level_offset):
                fail(f"{rel}: postprocess.level_offset must not hard-code field calibration values")

    # Weight presence / git tracking / checksum.
    weight_path = bundle_dir / str(filename)
    tracked = git_tracked_files()
    if tracked is not None:
        for path in tracked:
            if Path(path).suffix.lower() in {".npz", ".pt", ".pth", ".onnx", ".ckpt", ".safetensors"}:
                fail(f"weight file tracked in git: {path}")
    if weight_path.exists():
        if not is_ignored_weight(weight_path.name, ignore_patterns()):
            fail(f"{rel}: weight {weight_path.name} present but not covered by .gitignore")
        digest = hashlib.sha256(weight_path.read_bytes()).hexdigest()
        if sha and digest != sha:
            fail(f"{rel}: weight sha256 mismatch: manifest {sha} != file {digest}")
        if weight.get("bytes") is not None and weight_path.stat().st_size != int(weight["bytes"]):
            fail(f"{rel}: weight size mismatch: manifest {weight['bytes']} != file {weight_path.stat().st_size}")
        notes.append(f"{rel}: weight present, sha256 verified ({digest[:12]}...)")
    else:
        notes.append(f"{rel}: weight {filename} not present locally (ok; fetch per manifest.acquisition)")


def scan_residue() -> None:
    for path in ROOT.rglob("*"):
        if ".git" in path.parts:
            continue
        name = path.name
        if name in RESIDUE_NAMES or name.endswith(".pyc") or name.endswith(".log") or name.endswith(".egg-info"):
            fail(f"residue in repository: {path.relative_to(ROOT)}")
        if name.startswith(".env") and name != ".env.example":
            fail(f"local env file in repository: {path.relative_to(ROOT)}")
        if path.is_file() and any(fnmatch.fnmatch(name, pattern) for pattern in WEIGHT_PATTERNS):
            # Weight copies are allowed on disk only when ignored; tracked check covers commits.
            if not is_ignored_weight(name, ignore_patterns()):
                fail(f"unignored weight file: {path.relative_to(ROOT)}")


def main() -> int:
    bundles = sorted(p for p in ROOT.iterdir() if p.is_dir() and (p / "manifest.json").exists())
    if not bundles:
        fail("no model bundles found")
    for bundle in bundles:
        validate_bundle(bundle)
    scan_residue()
    for note in notes:
        print(f"[bundles] {note}")
    if errors:
        for error in errors:
            print(f"[bundles] FAIL: {error}", file=sys.stderr)
        return 1
    print(f"[bundles] validated {len(bundles)} bundle(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
