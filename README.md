# DSH MLX local

Run the local MLX embedding/RAG FastAPI server as a managed process of DeepSeek Harness on macOS only. MLX requires Apple Silicon/macOS; on other platforms the plugin logs a warning and does not start the server.

The bundle is compatible with DeepSeek Harness `0.2.2-rc.3` through the current `0.4.x` line. It uses only the stable Cordis plugin lifecycle (`Context.effect`) and native process management; it does not depend on the removed/changed shell execution API.

The plugin starts the server when applied. It runs the command in its own process group. On unload, it sends SIGTERM to the group, waits up to `stopGraceMs`, then sends SIGKILL if needed and waits for the group and launcher to close. An unexpected launcher exit also stops surviving descendants and logs its exit code and signal. A Host crash cannot run plugin cleanup, so inspect and remove any orphaned server before starting a replacement. This plugin does not register model-facing MLX tools or provide an internal HTTP proxy.

The defaults are built in, so `cordis.patch.yml` does not need to repeat them:

- `baseURL`: `http://127.0.0.1:8000`
- `command`: `uv run uvicorn app.main:app --host 127.0.0.1 --port 8000`
- `workdir`: `/Users/dylan/Workspace/AI/mlx-lm-local-demo`
- `stopGraceMs`: `5000` milliseconds

Override them with a profile patch when needed:

```yaml
- id: mlx-local
  config:
    command: uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
    workdir: /Users/dylan/Workspace/AI/mlx-lm-local-demo
```

Embedding configuration: endpoint `http://127.0.0.1:8000/v1/embeddings`, no API key reference, model `mlx-community/Qwen3-Embedding-0.6B-8bit`, and vector dimensions `1024`.
