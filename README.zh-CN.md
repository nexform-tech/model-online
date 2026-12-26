# model-online：可配置的动作推理 HTTP 服务

把 `model-online/` 下的模型权重包装成局域网 HTTP 动作服务，对接 `nexform-embodied-platform/inference/` 的
`http_vla` provider（`POST /act`）。服务本身**不写死任何模型**：权重、输入/输出 part、归一化偏移、horizon、
action_hz、鉴权环境变量都在 JSON 配置里；换模型只换配置，换权重格式只需在 `server.py` 的 `BACKENDS` 注册新后端。

```text
dreamlabs-client → inference (/v1/get_action) → http_vla provider → 本服务 (/act) → npz 权重
```

## 目录

| 路径 | 作用 |
| --- | --- |
| `server.py` | HTTP 服务、请求校验、观测归一化、后端注册表、`mlp_npz` 后端 |
| `config.json` | 当前乒乓颠球策略（`litearm-pingpong-v3-7750`）的配置 |
| `litearm_bounce_penhold139g_rx180_v3_7750.npz` | 权重（`W0..W3`、`b0..b3`、`bounce_span`） |
| `tests/test_server.py` | CPU 单测（与 `NumpyMLPPolicy` 数值对拍、HTTP 路由/鉴权/错误） |

## 启动

依赖只有 Python 3 标准库和 NumPy。

```bash
export MODEL_API_KEY='<共享令牌>'
python server.py --config config.json --host 0.0.0.0 --port 8200
```

- 模型加载并预热后才监听端口，标准输出第一行是 `READY {json}`（含 `model`、`urls`、`act_url`、`api_key`、
  `state_parts`、`action_parts`、`horizon`、`action_hz`、`warmup_ms`）。
- 令牌优先取 `--api-key`，其次取配置 `api_key_env` 指定的环境变量（默认 `MODEL_API_KEY`）；都没有时随机生成并打印在
  `READY` 里。`--no-auth` 只用于隔离测试。
- 日志写到 stderr，只记录客户端地址、方法、路径和状态码，不记录请求头或负载。

## 配置字段（`config.json`）

| 字段 | 说明 |
| --- | --- |
| `model` | 服务名，写入 `/health`、`/info` 和日志 |
| `backend` | `{"type": "mlp_npz", "path": "<相对配置文件或绝对路径>"}`；`mlp_npz` 读取 `W{i}`/`b{i}`，隐层 ELU(alpha=1)，非权重小数组作为 `backend_metadata` 暴露 |
| `inputs` | 有序列表，每项 `{part, width, offset?, scale?, aliases?}`；`offset` 先减、`scale` 后乘，长度可为标量或 `width` 个值；各项宽度之和必须等于后端输入宽度 |
| `outputs` | 有序列表，每项 `{part, width}`；按顺序切分后端输出，宽度之和必须等于后端输出宽度 |
| `horizon` | 每次返回行数；无状态 `mlp_npz` 后端固定为 1，配置成其他值会在启动时报错 |
| `action_hz` | 默认动作频率，请求未带 `action_hz` 时使用；请求带值时原样回显 |
| `max_body_mb` | 请求体上限，默认 32 |
| `api_key_env` | 读取令牌的环境变量名，默认 `MODEL_API_KEY` |
| `allow_flat_state` | 是否接受 `observation.state` 为 27 个值的扁平数组，默认 `true` |

新增模型：复制 `config.json` 改 `model`、`backend.path`、`inputs`/`outputs`、`horizon`、`action_hz` 即可，无需改代码。
新增权重格式：实现 `Backend` 子类（`predict`，可选 `reset`，声明 `input_width`/`output_width`/`horizon`）并调用
`register_backend("type", cls)`。

## 接口

| 方法与路径 | 鉴权 | 用途 |
| --- | --- | --- |
| `GET /health` | 不需要 | `{"ok": true, "model", "ready": true, "state_dim", "action_dim", ...}` |
| `GET /info` | 需要 | 完整契约：part 宽度、归一化偏移、horizon、action_hz、后端元数据 |
| `POST /act` | 需要 | `http_vla` 推理接口 |
| `POST /reset` | 需要 | 清空后端回合状态；无状态后端为空操作，可选 `{"seed": <int>}` |

鉴权支持 `Authorization: Bearer <key>`、`Authorization: Api-Key <key>`、`X-API-Key: <key>`。

### `/act` 请求

```json
{
  "model": "litearm-pingpong-v3-7750",
  "session_id": null,
  "reset": false,
  "observation": {
    "state": {
      "arm_q": [0, 0, 0, 0, 0, 0, 0],
      "arm_dq": [0, 0, 0, 0, 0, 0, 0],
      "ball_pos": [0.44, 0.0, 0.36],
      "ball_vel": [0, 0, 0],
      "last_action": [0, 0, 0, 0, 0, 0, 0]
    }
  },
  "action_schema": {"bounce_action": 7},
  "horizon": 1,
  "action_hz": 50.0
}
```

- `observation.state` 可以是具名对象、扁平数组（`allow_flat_state`），或直接放在 `observation` 里的
  `state.<part>` 扁平键。额外 part（如 `right_eef_xyz`）、`images`、`frames`、`prompt`、`embodiment` 均被忽略。
- 每个 part 必须是指定宽度、有限的 JSON 数值；缺失或宽度不符返回 `422`。
- `horizon` 必须等于配置值（本模型为 1）；`action_schema` 若提供必须与 `outputs` 完全一致。
- `reset` 在本次推理前调用后端 `reset()`；`session_id`、`action_hz` 原样回显。

### `/act` 响应

```json
{
  "actions": {"bounce_action": [[0.35, -0.58, -0.48, 0.05, -0.12, 0.53, -0.02]]},
  "horizon": 1,
  "action_hz": 50.0,
  "session_id": null,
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

## 当前模型契约（`litearm-pingpong-v3-7750`）

- 输入 27 维，服务端按顺序拼接并归一化：
  `arm_q - ready`、`arm_dq`、`ball_pos - [0.44, 0, 0.36]`、`ball_vel`、`last_action`。
  `ready` 是 `LiteArmPose` 由 URDF IK 得到的 7 维 ready 姿态（模型坐标系，rad）；
  `[0.44, 0, 0.36]` 是 `READY_CENTER`（机器人基座系，m）。这些常量固定在 `config.json`，与权重版本绑定。
- 输出 7 维 `bounce_action`，是策略原始输出（约在 `[-1, 1]`），**不是关节角**，服务不做缩放/裁剪/EMA。
- `bounce_span = [0.10, 0.20, 0.16, 0.15, 0.10, 0.10, 0.16]` 从 npz 元数据读出，经 `/info` 的
  `backend_metadata.bounce_span` 暴露。
- 单步 50 Hz 闭环、无内部状态；`last_action` 由调用方在观测里回传。

机器人侧后处理（与 `litearm-pingpong-sim2real/litearm-pingpong/real/litearm_deploy_bounce.py` 一致）：

1. `raw * action_scale`（真机默认 0.85，仿真 1.0）
2. `clip(-1, 1)`
3. EMA：`alpha=0.3`，目标限幅在 `ready ± bounce_span`
4. 速率限制 ≤ 0.75 rad/s（训练上限 1.0）
5. 下发前减去 leveling offset
6. 下一拍把**未裁剪的原始输出**作为 `state.last_action` 回传；新回合置 0

## 接入 `nexform-embodied-platform`

`inference/config.yaml`：

```yaml
providers:
  litearm_pingpong:
    type: http_vla
    base_url: http://<模型机IP>:8200
    path: /act
    timeout_ms: 2000
    api_key_env: LITEARM_PINGPONG_MODEL_API_KEY
```

启动 inference 时设置 `LITEARM_PINGPONG_MODEL_API_KEY=<与 MODEL_API_KEY 相同的令牌>`。

平台“模型”页登记（`inferenceMode=CLOUD_ENDPOINT`，状态改为 `AVAILABLE`），`endpoint` 填 `http://<模型机IP>:8200/act`，
`inferenceConfig`：

```json
{
  "checkpoint": "local/litearm-pingpong-v3-7750",
  "provider": "litearm_pingpong",
  "upstream_model": "litearm-pingpong-v3-7750",
  "embodiment": "litearm",
  "cameras": [],
  "action_schema": {"bounce_action": 7},
  "default_horizon": 1,
  "max_horizon": 1,
  "action_hz": 50,
  "price_rule": "default"
}
```

说明：
- `checkpoint` 是客户端发送的 id，内部模型解析和平台计费都按它匹配。
- 模型无相机，`cameras` 为 `[]`；`embodiment_config` 留空（平台校验器要求 video 角色）。
- `default_horizon`/`max_horizon` 都为 1，与服务的单步输出一致。

客户端（官方 `dreamlabs-client`）要点：三个 `DREAM_*_URL` 指向 inference，`DREAM_API_KEY` 用平台 key；
`policy()` 建议 `"action_hz": 50, "execution_horizon": 1, "_record": False`；无 `embodiment_config` 时可用
`"strict": False` 或传 shape-spec 形式的 `embodiment`（只声明 state/action part，不声明 video）。
每 20 ms 调一次 `get_action()`，从 `per_key["action.bounce_action"]` 取唯一一行。

注意：`dreamlabs-client` 的 `set_observation(frames, observation)` 要求 `frames` 非空（与模型是否用图像无关），
本模型无相机，客户端传一个占位帧即可，例如：

```python
client.set_observation({"video.dummy": "aGVsbG8="}, observation, timestamp=t)
action = client.get_action()
row = action["per_key"]["action.bounce_action"][0]   # 7 个数
```

占位帧不会被本服务使用，只在推理层计入 `images`/`input_frames` 用量（当前 `default` 价格规则为 0）。
直接用 HTTP `POST /v1/get_action` 时不带 `video.*` 也可以。

## 测试

```bash
cd model-online
python -m unittest discover -s tests -v
```
