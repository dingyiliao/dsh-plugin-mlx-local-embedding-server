# DSH MLX 本地插件

仅在 macOS 上把 Apple Silicon 本地 MLX embedding/RAG FastAPI 服务作为独立进程接入 DeepSeek Harness。MLX 依赖 Apple Silicon/macOS；在其他平台插件会记录警告并不启动服务。

本插件兼容 DeepSeek Harness `0.2.2-rc.3` 到当前 `0.4.x` 系列。它只使用稳定的 Cordis 插件生命周期（`Context.effect`）和原生进程管理，不依赖已经变化的 shell 执行 API。

插件应用时在独立进程组中启动服务。卸载时向整个进程组发送 SIGTERM，最多等待 `stopGraceMs`，必要时发送 SIGKILL，并等待进程组和启动进程退出。启动进程意外退出时，插件也会停止残留的子进程，并记录退出码和信号。Host 崩溃无法执行插件清理；启动替代服务前需检查并移除孤儿进程。本插件不向模型注册 MLX 工具，也不提供内部 HTTP 代理。

默认配置已经内置，不需要在 `cordis.patch.yml` 中重复填写：

- `baseURL`：`http://127.0.0.1:8000`
- `command`：`uv run uvicorn app.main:app --host 127.0.0.1 --port 8000`
- `workdir`：`/Users/dylan/Workspace/AI/mlx-lm-local-demo`
- `stopGraceMs`：`5000` 毫秒

如需覆盖默认值，可在 profile patch 中写：

```yaml
- id: mlx-local
  config:
    command: uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
    workdir: /Users/dylan/Workspace/AI/mlx-lm-local-demo
```

Embedding 服务配置使用：

- endpoint：`http://127.0.0.1:8000/v1/embeddings`
- API key reference：留空
- model：`mlx-community/Qwen3-Embedding-0.6B-8bit`
- vector dimensions：`1024`
