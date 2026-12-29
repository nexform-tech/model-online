English | [简体中文](setup.zh-CN.md)

This guide installs, runs, and verifies the model-online inference engine for
deployment engineers and model bundle maintainers.

# Setup

## Prerequisites

- Python 3.10+ with the standard library and NumPy 1.24+
- Git
- Docker, only for container deployment

## 1. Install dependencies

```bash
cd model-online
python3 -m pip install "numpy>=1.24" "pytest>=8"
```

## 2. Prepare a model bundle

Model bundles live under `bundles/<name>/`. The weight file (for example
`bundles/litearm-pingpong-v3-7750/litearm_bounce_penhold139g_rx180_v3_7750.npz`)
is ignored by Git and must be placed in the bundle directory or mounted there.
Verify the bundle against its `manifest.json`:

```bash
make bundles
```

Expected result: `[bundles] validated 1 bundle(s)` and, when the weight is
present, a sha256 verified note.

## 3. Run the service

```bash
export MODEL_API_KEY='<shared token>'
python3 server.py --config bundles/litearm-pingpong-v3-7750/config.json \
  --host 0.0.0.0 --port 8200
```

Expected result: the first stdout line starts with `READY {` and includes the
model name, URLs, horizon, and `action_hz`.

Container deployment is covered in the repository [README](../README.md).

## 4. Verify

```bash
make test
make gates
make bundles
```

Expected result: all tests pass, `[gates] model-online gates passed`, and the
bundles validator reports success.

## Troubleshooting

**The service exits at startup with a missing weight file**

The bundle `config.json` points at a weight path relative to the config file.
Place or mount the file named in `manifest.json` into the bundle directory, then
re-run `make bundles` to verify its sha256.

**Port 8200 is already in use**

Pass a different `--port` value; the port is not hard-coded anywhere in the
service.
