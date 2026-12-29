[English](README.md) | 简体中文

# 模型服务模板

平台自部署模型的 HTTP 动作服务部署模板，实现与 `model-online/server.py` 相同的契约：
`GET /health`、`GET /info`、`POST /act`、`POST /reset` 以及统一错误信封
`{"error": {"code", "message"}}`。模板不包含任何业务权重，权重加载方式由 `backend` 配置决定。

```text
dreamlabs-client -> inference (/v1/get_action) -> http_vla -> 本服务 (/act) -> 你的权重
```

## 目录

| 路径 | 作用 |
| --- | --- |
| `server.py` | HTTP 服务、请求校验、观测归一化、启动自检、预热、后端注册表 |
| `config.example.json` | 无权重 `demo` 配置，用于本地冒烟 |
| `Dockerfile` / `docker-compose.yml` | 非 root 镜像和带 `/health` 健康检查的 compose 示例 |
| `tests/test_server.py` | `/health`、`/info`、`/act`、`/reset`、校验和自检的 CPU 单测 |

## 本地启动与冒烟

只需要 Python 3.11+ 标准库。

```bash
cd model-service-template
MODEL_API_KEY=dev-secret python3 server.py \
  --config config.example.json --host 127.0.0.1 --port 8200

# 另一个终端：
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

后端加载、自检和预热完成后，标准输出第一行打印 `READY {json}`。`/health` 返回 `ok`、`ready`、
`warmup_ms` 和自检结果 `checks`。

## 配置字段

| 字段 | 说明 |
| --- | --- |
| `model` | 服务名，写入 `/health`、`/info` 和日志 |
| `backend` | 加载器：`{"type": "demo", ...}`（仅冒烟）或 `{"type": "module:<module>:<Class>", ...}` 加载 `Backend` 子类；其余键传给后端 |
| `inputs` | 有序状态 part `{part, width, offset?, scale?, aliases?}`；宽度之和必须等于后端输入宽度 |
| `outputs` | 有序动作 part `{part, width}`；宽度之和必须等于后端输出宽度 |
| `horizon` | 每次返回行数；必须等于后端 `horizon` |
| `action_hz` | 默认动作频率；请求未带时使用并回显 |
| `max_body_mb` | 请求体上限，默认 32 |
| `api_key_env` | 读取共享令牌的环境变量，默认 `MODEL_API_KEY` |
| `allow_flat_state` | 是否接受扁平的 `observation.state` 列表，默认 `true` |
| `weights` | 可选 `{"path": "...", "sha256": "..."}`：加载前校验文件存在，配置了 `sha256` 时校验摘要 |
| `resources` | 可选启动自检：`require_gpu`、`min_gpu_memory_mb`（需要 `torch`）、`min_system_memory_mb`（读 `/proc/meminfo`） |
| `warmup` | 可选 `{"runs": 1}`：监听前用全零观测预热，输出宽度或有限性不符则启动失败 |

### 实现后端

继承 `server.Backend`，实现 `predict(observation)`（可选 `reset()`、`describe()`），并声明
`input_width`、`output_width`、`horizon`，可选 `metadata`。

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
        # 在这里从 options["path"] / base_dir 加载你的权重。
        self.model = load_your_model((base_dir / options["path"]).resolve())

    def predict(self, observation):
        return self.model(observation).tolist()
```

然后配置 `"backend": {"type": "module:my_backend:MyBackend", "path": "weights/model.onnx"}`，
并把 `weights/` 只读挂载进容器。

## 接口契约

| 方法与路径 | 鉴权 | 用途 |
| --- | --- | --- |
| `GET /health` | 不需要 | `ok`、`ready`、模型维度、`warmup_ms`、自检结果 |
| `GET /info` | 需要 | 完整契约：part 宽度、归一化偏移/缩放、horizon、action_hz、元数据、权重摘要 |
| `POST /act` | 需要 | `http_vla` 推理请求；返回 `actions`、`horizon`、`action_hz`、`session_id`、延迟 |
| `POST /reset` | 需要 | 调用 `backend.reset()`；可选 `{"seed": <int>}` |

鉴权支持 `Authorization: Bearer <key>`、`Authorization: Api-Key <key>` 和 `X-API-Key: <key>`。
错误统一为 `{"error": {"code", "message"}}`，状态码 400/401/404/405/411/413/422/500。
`/act` 接受具名状态 part、`state.<part>` 扁平键，或在 `allow_flat_state=true` 时的扁平
`observation.state` 列表；额外 part、图像和 prompt 会被忽略。`horizon` 必须与配置一致，
提供 `action_schema` 时必须与配置的 `outputs` 完全一致。

## Docker 与 compose

```bash
docker build -t model-service-template:local .
docker run --rm -p 8200:8200 \
  -v "$PWD/config.json:/app/config.json:ro" \
  -v "$PWD/weights:/app/weights:ro" \
  -e MODEL_API_KEY=change-me \
  model-service-template:local
# 或：cp config.example.json config.json && docker compose up --build
```

GPU 宿主机使用 NVIDIA 容器运行时（`--gpus all` 或 `docker-compose.yml` 中的 `deploy` 注释块），
并设置 `resources.require_gpu` / `min_gpu_memory_mb`，让缺卡或显存不足在启动时暴露而不是首个请求时失败。
Kubernetes 部署时用 `/health` 作为 liveness/readiness 探针，只读挂载配置和权重，每个 Pod 跑一个模型进程，
并配置相同的资源限制。

## 登记到 inference

部署容器后固定镜像 digest 并校验 `weights.sha256`，然后在平台登记为 `http_vla` Provider，配置
`health_path: /health`。`inference` 可以通过 `GET /admin/v1/models/{id}/health`（带缓存）探测上游健康，
并可按模型配置超时、并发、限流和熔断治理。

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
