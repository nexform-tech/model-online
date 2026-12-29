[English](setup.md) | 简体中文

本指南面向部署工程师与模型包维护者，安装、运行并验证 model-online 推理引擎。

# 安装

## 前置条件

- Python 3.10+，仅依赖 Python 标准库与 NumPy 1.24+
- Git
- Docker，仅容器部署时需要

## 1. 安装依赖

```bash
cd model-online
python3 -m pip install "numpy>=1.24" "pytest>=8"
```

## 2. 准备模型包

模型包位于 `bundles/<name>/`。权重文件（例如
`bundles/litearm-pingpong-v3-7750/litearm_bounce_penhold139g_rx180_v3_7750.npz`）
被 Git 忽略，需要放入或挂载到模型包目录。按 `manifest.json` 校验模型包：

```bash
make bundles
```

预期结果：输出 `[bundles] validated 1 bundle(s)`，权重存在时附带 sha256 校验通过提示。

## 3. 运行服务

```bash
export MODEL_API_KEY='<共享令牌>'
python3 server.py --config bundles/litearm-pingpong-v3-7750/config.json \
  --host 0.0.0.0 --port 8200
```

预期结果：标准输出第一行以 `READY {` 开头，包含模型名、URL、horizon 与 `action_hz`。

容器部署见仓库 [README](../README.zh-CN.md)。

## 4. 验证

```bash
make test
make gates
make bundles
```

预期结果：测试全部通过，输出 `[gates] model-online gates passed`，模型包校验成功。

## 故障排查

**启动时因缺少权重文件退出**

模型包 `config.json` 的权重路径相对配置文件解析。按 `manifest.json` 将权重放入或挂载到模型包目录，
再运行 `make bundles` 校验 sha256。

**端口 8200 已被占用**

传入其他 `--port` 值即可；服务中没有任何硬编码端口。
