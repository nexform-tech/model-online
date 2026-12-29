[English](README.md) | 简体中文

model-online 是面向 NexForm 具身智能平台部署的可配置 HTTP 动作推理服务引擎。它从模型包加载模型配置、权重与后处理，不写死任何模型。

# model-online：可配置的动作推理服务引擎

面向 NexForm 具身智能平台部署者的通用 HTTP 动作推理服务，对接 `nexform-embodied-platform/inference/` 的 `http_vla` provider（`POST /act`）。
服务本身**不写死任何模型**：权重路径、输入/输出 part、归一化偏移、horizon、action_hz、鉴权环境变量、
可选的 `postprocess` 后处理段都在模型包（`bundles/<name>/config.json`）里；引擎仓库不包含具体模型配置或权重。

```text
dreamlabs-client → inference (/v1/get_action) → http_vla provider → 本服务 (/act) → 模型包权重
```

## 目录

单仓 + 模型包目录（参考 `litearm-studio` 的单仓组织方式）：

| 路径 | 作用 |
| --- | --- |
| `server.py` | HTTP 服务、请求校验、观测归一化、后端注册表、`postprocess`、会话状态、`mlp_npz` 后端 |
| `Dockerfile` | 仅引擎镜像（不包含模型配置/权重） |
| `tests/test_server.py` | CPU 单元测试（临时 fixture，不依赖具体模型包） |
| `bundles/` | 模型包目录：`config.json`、`manifest.json`、README 输出入仓，权重文件本地保留并被 `.gitignore` 忽略 |
| `bundles/scripts/validate_bundles.py` | 校验模型包配置/清单一致性与权重 sha256 |
| `Makefile` | `make test` / `make gates` / `make bundles` |

## 启动

依赖只有 Python 3 标准库和 NumPy。

```bash
export MODEL_API_KEY='<共享令牌>'
python server.py --config <bundle>/config.json --host 0.0.0.0 --port 8200
```

- 模型加载并预热后才监听端口，标准输出第一行是 `READY {json}`（含 `model`、`urls`、`act_url`、`api_key`、
  `state_parts`、`action_parts`、`horizon`、`action_hz`、`warmup_ms`）。
- 令牌优先取 `--api-key`，其次取配置 `api_key_env` 指定的环境变量（默认 `MODEL_API_KEY`）；都没有时随机生成并打印在
  `READY` 里。`--no-auth` 只用于隔离测试。
- 日志写到 stderr，只记录客户端地址、方法、路径和状态码，不记录请求头或负载。

### 容器部署

```bash
docker build -t model-online-engine .
docker run --rm -p 8200:8200 \
  -e MODEL_API_KEY='<共享令牌>' \
  -v /path/to/bundles/<name>:/models:ro \
  model-online-engine
# 默认执行 --config /models/config.json；也可在命令后追加 --config /models/<name>/config.json
```

镜像只含引擎；模型包以卷挂载（权重按模型包 `manifest.json` 放入/挂载并校验 sha256）。**模型权重不进 Git、不进引擎镜像**。

## 配置字段（模型包 `config.json`）

| 字段 | 说明 |
| --- | --- |
| `model` | 服务名，写入 `/health`、`/info` 和日志 |
| `backend` | `{"type": "mlp_npz", "path": "<相对配置文件或绝对路径>"}`；`mlp_npz` 读取 `W{i}`/`b{i}`，隐层 ELU(alpha=1)，非权重小数组作为 `backend_metadata` 暴露 |
| `inputs` | 有序列表，每项 `{part, width, offset?, scale?, aliases?, source?}`；`offset` 先减、`scale` 后乘，长度可为标量或 `width` 个值；`source` 为 `client`（默认，客户端提供）或 `session`（服务端会话维护）；各项宽度之和必须等于后端输入宽度 |
| `outputs` | 有序列表，每项 `{part, width}`；按顺序切分后端输出，宽度之和必须等于后端输出宽度 |
| `postprocess` | 可选；见下节 |
| `horizon` | 每次返回行数；无状态 `mlp_npz` 后端固定为 1，配置成其他值会在启动时报错 |
| `action_hz` | 默认动作频率，请求未带 `action_hz` 时使用；请求带值时原样回显 |
| `max_body_mb` | 请求体上限，默认 32 |
| `api_key_env` | 读取令牌的环境变量名，默认 `MODEL_API_KEY` |
| `allow_flat_state` | 是否接受 `observation.state` 为扁平数组，默认 `true` |

### 会话状态（`source: "session"`）

输入 part 设为 `"source": "session"` 后，客户端不需要在观测里提供它；服务按 `session_id`（`null` 视为默认会话）
维护其状态，新会话初始化为 0，`POST /act` 带 `"reset": true` 或 `POST /reset` 后清零。不同 `session_id` 状态隔离。

### `postprocess`（可选）

当前提供通用 `ema_window` 类型，把模型原始输出转换为客户端可直接执行的命令（如关节目标）：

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

处理顺序：

1. `raw * action_scale` → `clip(clip[0], clip[1])`
2. 若提供 `ready` + `span`：归一化动作映射到 `[ready - span, ready + span]` 并做 EMA（`ema_alpha`）；否则直接对缩放后动作做 EMA
3. 若提供 `max_speed`：按 `max_speed * control_dt`（`control_dt` 或 `1 / control_hz`）做 slew 限速
4. 输出减去 `level_offset`；`level_offset_env` 指向的环境变量若非空会覆盖配置文件值（JSON 数组或逗号分隔数字），用于部署时注入现场标定值
5. 若声明 `feedback_part`，该 part 必须是一个 `source: session` 的输入、宽度等于输出宽度；每拍写入**经过 `action_scale` 与 `clip` 后**的动作，供下一拍模型输入使用（`/reset` 后归零）

未配置 `postprocess` 时直接返回模型原始输出（无状态）。

## 接口

| 方法与路径 | 鉴权 | 用途 |
| --- | --- | --- |
| `GET /health` | 不需要 | `{"ok": true, "model", "ready": true, "state_dim", "action_dim", ...}` |
| `GET /info` | 需要 | 完整契约：part 宽度、归一化偏移、`client_state_parts`/`session_state_parts`、postprocess、horizon、action_hz、后端元数据 |
| `POST /act` | 需要 | `http_vla` 推理接口 |
| `POST /reset` | 需要 | 清空会话/后处理状态；可带 `{"session_id": "..."}` 只清该会话，不带则清空全部会话并重置后端 |

鉴权支持 `Authorization: Bearer <key>`、`Authorization: Api-Key <key>`、`X-API-Key: <key>`。

### `/act` 请求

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

- `observation.state` 可以是具名对象、扁平数组（`allow_flat_state`），或直接放在 `observation` 里的
  `state.<part>` 扁平键。`source: session` 的 part 由服务端注入；客户端即使传了也会被忽略。扁平数组可以只包含
  客户端 part（按 `client_state_parts` 顺序），也可以与完整 `state_dim` 等宽。
- 每个客户端 part 必须是指定宽度、有限的 JSON 数值；缺失或宽度不符返回 `422`。
- `horizon` 必须等于配置值；`action_schema` 若提供必须与 `outputs` 完全一致。
- `reset` 为 true 时先重置该会话状态与后端再推理；`session_id`、`action_hz` 原样回显。
- 额外 part（如 `images`、`frames`、`prompt`、`embodiment`）均被忽略。

### `/act` 响应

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

### 错误

统一为 `{"error": {"code": "...", "message": "..."}}`。

| 状态码 | code | 原因 |
| --- | --- | --- |
| `400` | `invalid_request` | JSON 无效、不是对象、`Content-Length` 无效、请求体不完整 |
| `401` | `unauthorized` | 令牌缺失或错误 |
| `404` | `not_found` | 未知路径 |
| `405` | `method_not_allowed` | 方法不对 |
| `411` | `length_required` | 缺少 `Content-Length` |
| `413` | `payload_too_large` | 超过 `max_body_mb` |
| `422` | `invalid_request` | 观测 part 缺失/宽度错/非有限值，`horizon`/`action_schema`/字段类型无效 |
| `500` | `internal_error` | 推理异常或输出非有限值 |

## 模型包与平台接入

- 模型包目录位于 `bundles/<name>/`，目录约定与 `manifest.json` 字段见 `bundles/<name>/README.md`。
- 平台侧通过 `inference` 的 `http_vla` provider 指向本服务；`action_schema` 与 `outputs` 保持一致，客户端只按模型契约消费动作，不需要任何任务插件或动作适配器。
- 新增权重格式：实现 `Backend` 子类（`predict`，可选 `reset`，声明 `input_width`/`output_width`/`horizon`）并调用 `register_backend("type", cls)`。
- 自定义后处理：实现 `Postprocess` 子类并注册到 `POSTPROCESS_TYPES`。

## 测试

```bash
cd model-online
make test     # 引擎测试 + 示例模板测试
make gates    # 引擎隔离门禁（无具体模型名/本机 IP/入库权重）
make bundles  # 校验 bundles/ 下的模型包与权重 sha256
```

或直接运行：

```bash
python -m unittest discover -s tests -v
```
