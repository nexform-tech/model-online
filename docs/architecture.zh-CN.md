[English](architecture.md) | 简体中文

本文档面向平台集成者与模型包维护者，描述 model-online 的架构。

# 架构

## 背景

model-online 是通用 HTTP 动作推理服务：通过 `POST /act` 接收观测并返回动作，供平台 `inference`
的 `http_vla` provider 调用。引擎不写死任何模型：配置、权重、归一化、会话状态与后处理均由
`bundles/` 下的模型包提供。它不驱动机器人，也不管理客户端插件。

## 组件

| 组件 | 职责 | 依赖 |
|---|---|---|
| `server.py` | HTTP API、鉴权、请求校验、观测归一化、后端注册表、会话状态、`postprocess` 流水线 | Python 标准库、NumPy |
| `Dockerfile` | 仅引擎的容器镜像 | Python 3.12 slim、NumPy |
| `bundles/` | 模型包清单、配置、校验脚本与本地暂存权重 | 引擎配置契约 |
| `scripts/check_delivery_gates.sh` | CI 门禁：引擎无具体模型名/IP、无入库权重/缓存、工作区干净 | Git |
| `bundles/scripts/validate_bundles.py` | 模型包清单/配置一致性与权重 sha256 校验 | Python 标准库、Git |
| `examples/model-service-template/` | 参考服务模板及其测试 | 与引擎相同的契约 |

## 数据流

```text
平台 inference (http_vla)
  -> POST /act 携带 observation.state
  -> 校验请求并归一化客户端输入 part
  -> 注入会话 part（例如 last_action）
  -> backend.predict (mlp_npz)
  -> 可选 postprocess (ema_window) -> 关节目标
  -> 保存会话反馈并返回 actions
```

权重在启动时从模型包加载并预热，完成后服务才输出 `READY` 并开始监听。

## 边界

- `model-online` 负责通用引擎、请求契约、模型包契约与交付门禁。
- 具体模型配置、清单与后处理参数属于 `bundles/<name>/`。
- 权重文件只留在本地或制品库，绝不进入 Git 或引擎镜像。
- 平台侧 provider 注册、客户端上位机与仿真工具位于各自仓库。

## 决策

- 模型包放在同一仓库的 `bundles/` 目录下，保证引擎与契约同步，沿用 `litearm-studio` 的单仓组织方式。
- 动作后处理（`postprocess`）与会话 `last_action` 在服务端执行，客户端直接执行关节目标，不需要任务插件。
- `level_offset` 等现场标定值通过环境变量注入，不入库。
