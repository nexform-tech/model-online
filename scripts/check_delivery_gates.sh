#!/usr/bin/env bash
# Delivery gates for model-online (model service engine).
# Mirrors 交付物拆分与独立项目方案.md §六 CI/门禁清单 item 3 + item 6.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

fail=0
fail_step() {
  echo "[gates] FAIL: $1" >&2
  fail=1
}

# 1. Engine repo carries no concrete model name / bundled weights / local IPs.
if grep -rniE "pingpong" server.py Dockerfile tests examples >/dev/null 2>&1; then
  grep -rniE "pingpong" server.py Dockerfile tests examples >&2
  fail_step "concrete model name found in engine code/tests/examples"
fi
if grep -nE "\.npz|192\.168\.|127\.0\.0\.1" server.py Dockerfile >/dev/null 2>&1; then
  grep -nE "\.npz|192\.168\.|127\.0\.0\.1" server.py Dockerfile >&2
  fail_step "weight path / local IP hard-coded in server.py or Dockerfile"
fi

# 2. No concrete model config or weight files in the engine repo.
for path in config.json model-bundle.json; do
  if [ -e "$path" ]; then
    fail_step "concrete model config present in engine repo: $path"
  fi
done
# Weights are allowed on disk only under bundles/ (ignored locally, checked by bundles/scripts/validate_bundles.py).
disk_weights="$(find . \( -name .git -o -name .venv -o -name node_modules -o -name bundles \) -prune -o \
  -type f \( -name '*.npz' -o -name '*.pt' -o -name '*.pth' -o -name '*.onnx' -o -name '*.ckpt' -o -name '*.safetensors' \) -print 2>/dev/null || true)"
if [ -n "$disk_weights" ]; then
  echo "$disk_weights" >&2
  fail_step "weight files found in engine repo"
fi

# 3. No weights, caches, egg-info, logs or local .env tracked in git (ignore pending deletions).
tracked_existing="$(git ls-files 2>/dev/null | while IFS= read -r f; do [ -e "$f" ] && printf '%s\n' "$f"; done || true)"
tracked_bad="$(printf '%s\n' "$tracked_existing" | grep -E '(^|/)(__pycache__|.*\.egg-info|\.pytest_cache|\.ruff_cache|\.mypy_cache)|\.pyc$|\.log$|(^|/)\.env$|\.(npz|pt|pth|onnx|ckpt|safetensors)$' || true)"
if [ -n "$tracked_bad" ]; then
  echo "$tracked_bad" >&2
  fail_step "forbidden files tracked in git"
fi

# 4. No generated residue on disk (outside local dependency dirs).
disk_bad="$(find . \( -name .git -o -name .venv -o -name node_modules -o -name bundles \) -prune -o \
  \( -name '__pycache__' -o -name '*.egg-info' -o -name '.pytest_cache' -o -name '.ruff_cache' -o -name '.mypy_cache' \
     -o -name '*.pyc' -o -name '*.log' -o -name '.env' \) -print 2>/dev/null || true)"
if [ -n "$disk_bad" ]; then
  echo "$disk_bad" >&2
  fail_step "cache/log/secret residue found in working tree"
fi

if [ "$fail" -ne 0 ]; then
  echo "[gates] model-online gates failed" >&2
  exit 1
fi
echo "[gates] model-online gates passed"
