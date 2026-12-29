# model-bundles（模型包仓库）

每个模型一个目录（`bundles/<name>/`），随 `model-online` 单仓维护，按需交付到模型服务器，与引擎镜像分离部署。
本仓库只提交 `config.json`、`manifest.json`、`README.md`、`.gitignore`；**模型权重不进 Git**，部署时按
`manifest.json` 拉取/挂载并校验 sha256。

## 当前模型包

| 目录 | 说明 |
| --- | --- |
| `litearm-pingpong-v3-7750/` | 乒乓颠球测试模型（`mlp_npz` 后端；动作后处理与 `last_action` 在 `model-online` 服务端执行） |

## 校验

```bash
python3 scripts/validate_bundles.py
```

脚本校验 `manifest.json`/`config.json` 字段一致、输入输出宽度、权重文件的 gitignore/未跟踪状态；
当权重文件在本机存在时校验 sha256 与字节数（不存在时仅提示，视为从制品库/挂载获取）。

## 约定

- 权重文件（`*.npz` / `*.pt` / `*.pth` / `*.onnx` / `*.ckpt` / `*.safetensors`）由 `.gitignore` 忽略，CI 拦截；
- 不含本地日志、临时文件、`.env` 或真实密钥；
- `config.json` 的 `postprocess` 是通用配置化能力（`ema_window`），现场标定值（`level_offset` 等）通过同名环境变量注入，不写死入库；
- 模型包不要求任何客户端任务插件（`requires_client_task_plugin: false`）。
