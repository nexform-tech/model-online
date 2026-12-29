English | [简体中文](README.zh-CN.md)

# Model service template

A deployable HTTP action-service template for platform-hosted models. It implements the same
contract as `model-online/server.py`: `GET /health`, `GET /info`, `POST /act`, `POST /reset`,
and the unified `{"error": {"code", "message"}}` error envelope. No business weights are
bundled; the `backend` section decides how a model is loaded.

```text
dreamlabs-client -> inference (/v1/get_action) -> http_vla -> this service (/act) -> your weights
```

## Files

| Path | Purpose |
| --- | --- |
| `server.py` | HTTP service, request validation, observation normalization, self-checks, warmup, backend registry |
| `config.example.json` | Weight-free `demo` config for local smoke tests |
| `Dockerfile` / `docker-compose.yml` | Non-root image and compose example with `/health` healthcheck |
| `tests/test_server.py` | CPU unit tests for `/health`, `/info`, `/act`, `/reset`, validation, self-checks |

## Local start and smoke test

Requires Python 3.11+ and only the standard library.

```bash
cd model-service-template
MODEL_API_KEY=dev-secret python3 server.py \
  --config config.example.json --host 127.0.0.1 --port 8200

# In another terminal:
curl -sS http://127.0.0.1:8200/health
curl -sS -X POST http://127.0.0.1:8200/act \
  -H 'Authorization: Bearer dev-secret' \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "example-policy",
    "session_id": null,
    "reset": false,
    "observation": {"state": {"arm_q": [0,0,0,0,0,0,0], "gripper": [1.0]}},
    "action_schema": {"arm_q": 7, "gripper": 1},
    "horizon": 1,
    "action_hz": 20.0
  }'
```

Startup prints `READY {json}` after the backend loads, self-checks pass and warmup finishes.
`/health` returns `ok`, `ready`, `warmup_ms`, and the `checks` results.

## Configuration

| Field | Meaning |
| --- | --- |
| `model` | Service name reported by `/health`, `/info` and logs |
| `backend` | Loader: `{"type": "demo", ...}` (smoke only) or `{"type": "module:<module>:<Class>", ...}` loading a `Backend` subclass; extra keys are passed to the backend |
| `inputs` | Ordered state parts `{part, width, offset?, scale?, aliases?}`; widths must sum to the backend input width |
| `outputs` | Ordered action parts `{part, width}`; widths must sum to the backend output width |
| `horizon` | Rows per reply; must match the backend's `horizon` |
| `action_hz` | Default action frequency echoed when the request omits it |
| `max_body_mb` | Request body limit, default 32 |
| `api_key_env` | Environment variable holding the shared token, default `MODEL_API_KEY` |
| `allow_flat_state` | Accept a flat `observation.state` list, default `true` |
| `weights` | Optional `{"path": "...", "sha256": "..."}`: verify the file exists and, when `sha256` is set, matches before loading |
| `resources` | Optional startup self-check: `require_gpu`, `min_gpu_memory_mb` (needs `torch`), `min_system_memory_mb` (`/proc/meminfo`) |
| `warmup` | Optional `{"runs": 1}`: run zero-observation predictions and reject non-finite/wrong-width outputs before listening |

### Implementing a backend

Subclass `server.Backend` and implement `predict(observation)` (plus optional `reset()` and
`describe()`). Declare `input_width`, `output_width`, `horizon`, and optionally `metadata`.

```python
# my_backend.py
from server import Backend


class MyBackend(Backend):
    type = "my_backend"
    input_width = 8
    output_width = 8
    horizon = 1

    def __init__(self, options, base_dir):
        super().__init__(options, base_dir)
        # Load your weights from options["path"] / base_dir here.
        self.model = load_your_model((base_dir / options["path"]).resolve())

    def predict(self, observation):
        return self.model(observation).tolist()
```

Then set `"backend": {"type": "module:my_backend:MyBackend", "path": "weights/model.onnx"}`
and mount `weights/` read-only into the container.

## Contract

| Method and path | Auth | Purpose |
| --- | --- | --- |
| `GET /health` | No | `ok`, `ready`, model dims, `warmup_ms`, self-check results |
| `GET /info` | Yes | Full contract: parts, offsets/scales, horizon, action_hz, metadata, weights checksum |
| `POST /act` | Yes | `http_vla` inference request; returns `actions`, `horizon`, `action_hz`, `session_id`, latency |
| `POST /reset` | Yes | Calls `backend.reset()`; optional `{"seed": <int>}` |

Authentication accepts `Authorization: Bearer <key>`, `Authorization: Api-Key <key>` or
`X-API-Key: <key>`. Errors use `{"error": {"code", "message"}}` with 400/401/404/405/411/413/422/500.
`/act` accepts named state parts, `state.<part>` flat keys or (when `allow_flat_state`) a flat
`observation.state` list; extra parts, images and prompts are ignored. `horizon` must match the
config and `action_schema`, when present, must equal the configured `outputs`.

## Docker and compose

```bash
docker build -t model-service-template:local .
docker run --rm -p 8200:8200 \
  -v "$PWD/config.json:/app/config.json:ro" \
  -v "$PWD/weights:/app/weights:ro" \
  -e MODEL_API_KEY=change-me \
  model-service-template:local
# Or: cp config.example.json config.json && docker compose up --build
```

For GPU hosts, use the NVIDIA container runtime (`--gpus all` or the compose `deploy` block in
`docker-compose.yml`) and set `resources.require_gpu` / `min_gpu_memory_mb` so a missing or
under-provisioned device fails at startup instead of at the first request. For Kubernetes, use
`/health` as the liveness and readiness probe, mount config and weights read-only, run one model
process per pod, and set the same resource limits.

## Registering with inference

Deploy the container, pin the image digest and verify `weights.sha256`, then register it as a
platform provider (`http_vla`) with its `health_path: /health`. The `inference` service probes
`/health` through `GET /admin/v1/models/{id}/health` (cached) and can apply per-model timeout,
concurrency, rate limit and circuit-breaker governance.

```yaml
providers:
  hosted_policy:
    type: http_vla
    base_url: http://model-service:8200
    path: /act
    timeout_ms: 2000
    health_path: /health
    api_key_env: HOSTED_POLICY_API_KEY
models:
  - id: platform/example-policy
    provider: hosted_policy
    upstream_model: example-policy
    action_schema: {arm_q: 7, gripper: 1}
    default_horizon: 1
    action_hz: 20
    governance:
      timeout_ms: 1500
      max_concurrency: 8
      requests_per_minute: 600
      failure_threshold: 5
      cooldown_s: 30
```
