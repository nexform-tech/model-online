English | [简体中文](architecture.zh-CN.md)

This document describes the architecture of model-online for platform
integrators and model bundle maintainers.

# Architecture

## Context

model-online is a generic HTTP action inference service. It accepts observations
on `POST /act` and returns actions for the platform `inference` service through
its `http_vla` provider. The engine hard-codes no model: configuration, weights,
normalization, session state, and postprocessing are supplied by a model bundle
under `bundles/`. It does not drive robots and does not manage client plugins.

## Components

| Component | Responsibility | Depends on |
|---|---|---|
| `server.py` | HTTP API, auth, request validation, observation normalization, backend registry, session state, `postprocess` pipeline | Python standard library, NumPy |
| `Dockerfile` | Engine-only container image | Python 3.12 slim, NumPy |
| `bundles/` | Model bundle manifests, configs, bundle validator, and locally staged weights | Engine config contract |
| `scripts/check_delivery_gates.sh` | CI gates: no concrete model names/IPs in the engine, no tracked weights/caches, clean tree | Git |
| `bundles/scripts/validate_bundles.py` | Bundle manifest/config consistency and weight sha256 checks | Python standard library, Git |
| `examples/model-service-template/` | Reference service template and its tests | Same contract as the engine |

## Data flow

```text
platform inference (http_vla)
  -> POST /act with observation.state
  -> validate request and normalize client input parts
  -> inject session parts (for example last_action)
  -> backend.predict (mlp_npz)
  -> optional postprocess (ema_window) -> joint targets
  -> store session feedback and return actions
```

Weights are loaded from the bundle at startup and warmed up before the service
prints `READY` and starts listening.

## Boundaries

- `model-online` owns the generic engine, request contract, bundle contract, and
  delivery gates.
- Model-specific configuration, manifests, and postprocessing parameters belong
  in `bundles/<name>/`.
- Weight files stay local or in an artifact store, never in Git or the engine
  image.
- Platform-side provider registration, client station code, and simulation
  tooling live in their own repositories.

## Decisions

- Model bundles live in a single repository under `bundles/` so the engine and
  its contract stay in sync, following the single-repository layout of
  `litearm-studio`.
- Action postprocessing (`postprocess`) and session `last_action` are executed on
  the server so clients execute joint targets directly without task plugins.
- Field calibration values such as `level_offset` are injected through
  environment variables instead of being committed.
