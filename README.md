English | [简体中文](README.zh-CN.md)

model-online is a configurable HTTP action inference service engine for NexForm embodied platform deployments. It loads model-specific configuration, weights, and postprocessing from model bundles instead of hard-coding any model.

# model-online: configurable action inference service engine

A generic HTTP action inference service for NexForm embodied platform deployments. It serves the
`http_vla` provider of `nexform-embodied-platform/inference/` (`POST /act`). The service hard-codes
no model: the weight path, input/output parts, normalization offsets, horizon, `action_hz`, auth
environment variable and optional `postprocess` section all live in a model bundle
(`bundles/<name>/config.json`). The engine repository contains no concrete model configuration or
weights.

```text
dreamlabs-client -> inference (/v1/get_action) -> http_vla provider -> this service (/act) -> bundle weights
```

## Layout

Single repository with a model bundles directory (following the single-repository layout of
`litearm-studio`):

| Path | Purpose |
| --- | --- |
| `server.py` | HTTP service, request validation, observation normalization, backend registry, `postprocess`, session state, `mlp_npz` backend |
| `Dockerfile` | Engine-only image (no model configuration or weights) |
| `tests/test_server.py` | CPU unit tests (temporary fixtures, no concrete model bundle required) |
| `bundles/` | Model bundles: `config.json`, `manifest.json` and README are tracked; weight files stay local and are ignored by `.gitignore` |
| `bundles/scripts/validate_bundles.py` | Validates bundle config/manifest consistency and weight sha256 |
| `Makefile` | `make test` / `make gates` / `make bundles` |

## Run

The only dependencies are the Python 3 standard library and NumPy.

```bash
export MODEL_API_KEY='<shared token>'
python server.py --config <bundle>/config.json --host 0.0.0.0 --port 8200
```

- The service starts listening only after the model is loaded and warmed up. The first line on
  stdout is `READY {json}` (containing `model`, `urls`, `act_url`, `api_key`, `state_parts`,
  `action_parts`, `horizon`, `action_hz`, `warmup_ms`).
- The token comes from `--api-key` first, then the environment variable named by `api_key_env`
  (default `MODEL_API_KEY`). If neither is set, a random token is generated and printed in `READY`.
  `--no-auth` is for isolated tests only.
- Logs go to stderr and record only client address, method, path and status code — never request
  headers or payloads.

### Container deployment

```bash
docker build -t model-online-engine .
docker run --rm -p 8200:8200 \
  -e MODEL_API_KEY='<shared token>' \
  -v /path/to/bundles/<name>:/models:ro \
  model-online-engine
# Runs --config /models/config.json by default; append --config /models/<name>/config.json to override.
```

The image contains only the engine. Mount model bundles as a volume and place or mount the weight
file according to the bundle `manifest.json`, then verify its sha256. **Model weights never enter
Git or the engine image.**

## Configuration fields (bundle `config.json`)

| Field | Description |
| --- | --- |
| `model` | Service name, reported in `/health`, `/info` and logs |
| `backend` | `{"type": "mlp_npz", "path": "<relative to config or absolute>"}`; `mlp_npz` reads `W{i}`/`b{i}`, hidden layers use ELU(alpha=1), small non-weight arrays are exposed as `backend_metadata` |
| `inputs` | Ordered list; each item is `{part, width, offset?, scale?, aliases?, source?}`. `offset` is subtracted first, then `scale` multiplies; lengths may be a scalar or `width` values. `source` is `client` (default, provided by the client) or `session` (maintained by the server session). The sum of widths must equal the backend input width |
| `outputs` | Ordered list; each item is `{part, width}`. Splits backend output in order; the sum of widths must equal the backend output width |
| `postprocess` | Optional; see below |
| `horizon` | Number of rows returned per call; fixed to 1 for the stateless `mlp_npz` backend, and any other value fails at startup |
| `action_hz` | Default action frequency used when a request omits `action_hz`; an explicit request value is echoed back |
| `max_body_mb` | Request body limit in MB, default 32 |
| `api_key_env` | Environment variable name for the token, default `MODEL_API_KEY` |
| `allow_flat_state` | Whether `observation.state` may be a flat array, default `true` |

### Session state (`source: "session"`)

When an input part uses `"source": "session"`, the client does not provide it in the observation.
The server maintains the state per `session_id` (`null` is the default session); a new session
starts at 0, and `POST /act` with `"reset": true` or `POST /reset` clears it. Different `session_id`
values are isolated.

### `postprocess` (optional)

The generic `ema_window` type converts raw model output into commands the client can execute
directly (for example joint targets):

```json
{
  "type": "ema_window",
  "feedback_part": "last_action",
  "action_scale": 1.0,
  "clip": [-1.0, 1.0],
  "ema_alpha": 0.3,
  "ready": [0, 0, 0, 0, 0, 0, 0],
  "span": [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
  "max_speed": 1.0,
  "control_hz": 50.0,
  "level_offset": [0, 0, 0, 0, 0, 0, 0],
  "level_offset_env": "MODEL_POSTPROCESS_LEVEL_OFFSET"
}
```

Processing order:

1. `raw * action_scale` then `clip(clip[0], clip[1])`
2. If `ready` and `span` are provided, map the normalized action to `[ready - span, ready + span]`
   and apply EMA (`ema_alpha`); otherwise apply EMA directly to the scaled action
3. If `max_speed` is provided, slew-limit by `max_speed * control_dt` (`control_dt` or
   `1 / control_hz`)
4. Subtract `level_offset` from the output. When the environment variable named by
   `level_offset_env` is non-empty (JSON array or comma-separated numbers), it overrides the
   configured value so deployments can inject field calibration values
5. If `feedback_part` is declared, it must be a `source: session` input whose width equals the
   output width. Each tick stores the action **after `action_scale` and `clip`** for the next model
   input (zeroed after `/reset`)

Without `postprocess`, the service returns raw model output (stateless).

## API

| Method and path | Auth | Purpose |
| --- | --- | --- |
| `GET /health` | No | `{"ok": true, "model", "ready": true, "state_dim", "action_dim", ...}` |
| `GET /info` | Yes | Full contract: part widths, normalization offsets, `client_state_parts`/`session_state_parts`, postprocess, horizon, action_hz, backend metadata |
| `POST /act` | Yes | `http_vla` inference endpoint |
| `POST /reset` | Yes | Clear session/postprocess state. With `{"session_id": "..."}` clears only that session; without it clears all sessions and resets the backend |

Auth accepts `Authorization: Bearer <key>`, `Authorization: Api-Key <key>` and `X-API-Key: <key>`.

### `/act` request

```json
{
  "model": "demo-model",
  "session_id": "episode-1",
  "reset": false,
  "observation": {
    "state": {
      "arm_q": [0, 0, 0, 0, 0, 0, 0],
      "arm_dq": [0, 0, 0, 0, 0, 0, 0]
    }
  },
  "action_schema": {"joint": 7},
  "horizon": 1,
  "action_hz": 50.0
}
```

- `observation.state` may be a named object, a flat array (`allow_flat_state`), or flat
  `state.<part>` keys directly under `observation`. Parts with `source: session` are injected by
  the server; client values for them are ignored. A flat array may contain only client parts (in
  `client_state_parts` order) or match the full `state_dim` width.
- Every client part must be a finite JSON number array of the configured width; a missing part or
  wrong width returns `422`.
- `horizon` must equal the configured value; `action_schema`, when supplied, must exactly match
  `outputs`.
- When `reset` is true, the session state and backend are reset before inference. `session_id` and
  `action_hz` are echoed back unchanged.
- Extra parts (such as `images`, `frames`, `prompt`, `embodiment`) are ignored.

### `/act` response

```json
{
  "actions": {"joint": [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]},
  "horizon": 1,
  "action_hz": 50.0,
  "session_id": "episode-1",
  "usage": {"latency_ms": 0.13},
  "latency_ms": 0.13
}
```

### Errors

All errors use `{"error": {"code": "...", "message": "..."}}`.

| Status | code | Cause |
| --- | --- | --- |
| `400` | `invalid_request` | Invalid JSON, non-object body, invalid `Content-Length`, incomplete body |
| `401` | `unauthorized` | Missing or wrong token |
| `404` | `not_found` | Unknown path |
| `405` | `method_not_allowed` | Wrong method |
| `411` | `length_required` | Missing `Content-Length` |
| `413` | `payload_too_large` | Body exceeds `max_body_mb` |
| `422` | `invalid_request` | Observation part missing, wrong width or non-finite value; invalid `horizon`/`action_schema`/field type |
| `500` | `internal_error` | Inference exception or non-finite output |

## Model bundles and platform integration

- Model bundles live under `bundles/<name>/`; see `bundles/<name>/README.md` for the directory
  convention and `manifest.json` fields.
- The platform points the `http_vla` provider of `inference` at this service. Keep `action_schema`
  consistent with `outputs`; clients consume actions strictly by the model contract and need no task
  plugin or action adapter.
- New weight format: implement a `Backend` subclass (`predict`, optional `reset`, declaring
  `input_width`/`output_width`/`horizon`) and call `register_backend("type", cls)`.
- Custom postprocessing: implement a `Postprocess` subclass and register it in `POSTPROCESS_TYPES`.

## Tests

```bash
cd model-online
make test     # Engine tests and bundled example template tests
make gates    # Engine isolation gates (no concrete model name, local IP or tracked weights)
make bundles  # Validate model bundles under bundles/ and weight sha256
```

Or run directly:

```bash
python -m unittest discover -s tests -v
```
