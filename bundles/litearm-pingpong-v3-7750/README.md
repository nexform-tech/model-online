# litearm-pingpong-v3-7750 模型包

乒乓颠球测试模型（`mlp_npz`）的模型包。引擎与模型包分离：本目录只放模型配置/说明，权重文件不进 Git。

## 文件

| 文件 | 是否入库 | 说明 |
| --- | --- | --- |
| `config.json` | 是 | 模型输入/输出 part、归一化、`postprocess` 后处理段、会话级 `last_action` 声明 |
| `manifest.json` | 是 | 版本、权重文件名/sha256/获取方式、平台模型登记字段、引擎最低版本 |
| `README.md` | 是 | 本说明 |
| `.gitignore` | 是 | 忽略 `*.npz`/`*.pt`/`*.pth`/`*.onnx` 等权重与缓存/日志 |
| `litearm_bounce_penhold139g_rx180_v3_7750.npz` | **否（本机副本，忽略）** | 权重；部署时按 `manifest.json` 放入/挂载并校验 sha256 |

权重 sha256：`6ce4818a0d0e0efb1886aad9ebbbdbb4d7632430345a12c56d0e0193d9380c60`。

## 动作语义（服务端执行）

`model-online` 加载本模型包后，按 `config.json` 的 `postprocess` 段直接把模型原始输出转换为关节目标，客户端无需任务适配器：

1. `raw * action_scale`（本模型 0.85）
2. `clip(clip[0], clip[1])`（`[-1, 1]`）
3. 映射到 `ready ± span` 窗口并做 EMA（`ema_alpha=0.3`）
4. 按 `max_speed * (1 / control_hz)` 做 slew 限速
5. 减去 `level_offset`（默认全 0；现场标定值通过 `MODEL_POSTPROCESS_LEVEL_OFFSET` 注入）
6. 下一拍模型输入里的 `last_action` 由服务端会话保存的**经过 `action_scale` 与 `clip` 后的动作**提供（与旧适配器实现一致），新会话/`reset` 后归零

`level_offset` 现场标定注入示例：

```bash
export MODEL_POSTPROCESS_LEVEL_OFFSET='[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]'
```

## 启动

```bash
export MODEL_API_KEY='<共享令牌>'
python ../../server.py --config config.json --host 0.0.0.0 --port 8200
```

或使用 `model-online` 引擎镜像，把本目录（含权重文件）挂载到 `/models/litearm-pingpong-v3-7750`，启动参数 `--config /models/litearm-pingpong-v3-7750/config.json`。

## 平台登记字段

见 `manifest.json` 的 `platform_model`；`action_schema` 为 `{"joint": 7}`，`embodiment_config` 的 state parts 只声明客户端提供的 `arm_q/arm_dq/ball_pos/ball_vel`，`last_action` 由模型服务会话维护，客户端不再发送。
