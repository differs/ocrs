# ocrs

一个用 Rust 写的 OCR 工具箱：

- MCP server：走 `stdio` 协议，默认接 OpenAI `gpt-5.4` 做 OCR 和通用图片理解
- benchmark CLI：对比本地部署 OCR / VLM 模型的识别效果、耗时和文本误差

## 为什么默认用 `gpt-5.4`

按 2026-03-19 查到的 OpenAI 官方文档：

- 模型页把 `gpt-5.4` 标成默认旗舰模型，并明确写了支持 `Image` 输入和 `Responses` API。
- 图片视觉指南说明了最新模型支持图片输入；其中 `gpt-5.4` 支持 `low` / `high` / `original` / `auto` 四档细节级别，`original` 适合大图、密集文本和 OCR 场景。

官方来源：

- https://developers.openai.com/api/docs/models
- https://developers.openai.com/api/docs/models/gpt-5.4
- https://developers.openai.com/api/docs/guides/images-vision

如果你后面想换成别的视觉模型，不用改代码，先改 `OPENAI_MODEL` 即可。

## 功能

- `analyze_image`
  - 支持本地图片路径
  - 支持远程图片 URL
  - 支持一次发多张图
  - 支持自定义 prompt
  - 支持 `detail=low|high|original|auto`
  - 支持按请求覆盖模型名和输出 token 上限
- `benchmark run`
  - 读取模型清单和数据集清单
  - 批量跑多模型、多 case
  - 支持 `command` backend 常驻 worker，避免每个 case 重新加载模型
  - 记录每个 case 的输出文本和耗时
  - 计算字符级相似度、CER、完全一致率
  - 生成 `json` 原始结果和带模型输出内容的 `markdown` 汇总报告
- `benchmark report`
  - 从历史 `json` 结果重新生成 `markdown` 报告

默认 prompt 偏 OCR：

> 先尽量准确提取可见文字，再补充图片/布局/UI/表格等理解结果。

## 本地模型对比软件

这次已经把“对比本地部署模型效果”的首版做进来了。

### 支持的本地部署接入方式

1. `openai-compatible`

适合已经通过下列服务启动的本地模型：

- `vLLM`
- `SGLang`
- `Ollama`

这些服务当前官方文档都支持 OpenAI 兼容的视觉 / Chat Completions 接口：

- vLLM: https://docs.vllm.ai/en/latest/features/multimodal_inputs.html
- vLLM OpenAI server: https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html
- SGLang OpenAI Vision: https://docs.sglang.ai/backend/openai_api_vision.html
- Ollama OpenAI compatibility: https://docs.ollama.com/api/openai-compatibility

2. `command`

适合不能直接挂 OpenAI 兼容接口、但你能自己写本地 wrapper 的模型。

这个 backend 的约定很简单：

- `execution_mode` 不写时默认是一次一进程；设成 `worker` 后，会在 benchmark 开始时只拉起一次进程，后续按行复用
- 一次一进程模式下，程序从 `stdin` 接收一段 JSON：

```json
{
  "prompt": "Extract all visible text exactly as written.",
  "images": [
    "/abs/path/doc.png"
  ],
  "detail": "auto",
  "max_output_tokens": 2048
}
```

- 程序往 `stdout` 输出：
  - 纯文本，或者
  - JSON，且包含 `text` / `output_text` / `answer` 任一字段
- `worker` 模式下，输入输出协议相同，只是改成一行一个 JSON，请求和响应都必须以换行结尾

这样你可以很快给 `LightOnOCR-2-1B`、`Chandra OCR`、`FireRed-OCR` 之类模型写单独 wrapper。

### FireRed-OCR 也已经接进来了

按 `2026-03-19` 查到的 FireRed 官方 Hugging Face 模型页：

- `FireRed-OCR` 当前是 `2B` 量级，基于 `Qwen3-VL-2B-Instruct`
- 官方 quick start 走 `transformers + qwen-vl-utils`
- 官方页把它标成 OmniDocBench v1.5 `92.94%` overall
- 代码和权重许可是 `Apache-2.0`

官方来源：

- https://huggingface.co/FireRedTeam/FireRed-OCR
- https://github.com/FireRedTeam/FireRed-OCR

仓库里现在给的是 `HuggingFace` wrapper 方案：

1. benchmark 示例模型

- `firered-hf-wrapper`
- 配置在 `examples/benchmark/models.example.json`

2. wrapper 脚本

- `scripts/firered_wrapper.py`

安装依赖后就能直接给 benchmark 调：

```bash
pip install torch transformers qwen-vl-utils accelerate
python3 scripts/firered_wrapper.py
```

这个 wrapper 按官方 `Qwen3VLForConditionalGeneration + AutoProcessor` 路线写，不依赖额外 MCP 改造。

### Chandra 必须纳入首批

这点我同意，而且我已经把它补成首批默认示例。

按 Chandra 官方仓库当前 README 和 `2026-03-18` 的最新 release：

- `Chandra OCR 2` 明确支持两种推理方式：本地 `HuggingFace` 和远端 / 本地 `vLLM`。
- 官方 benchmark 表里，`Chandra 2` 的 overall 分数是 `85.9 ± 0.8`，高于同表里的 `dots.ocr 1.5` 的 `83.9` 和 `Deepseek OCR` 的 `75.4`。

官方来源：

- https://github.com/datalab-to/chandra
- https://github.com/datalab-to/chandra/releases/tag/latest

仓库里现在已经给了两种 Chandra 跑法：

1. `chandra-vllm`

直接走 OpenAI 兼容本地服务，示例在：

- `examples/benchmark/models.example.json`

2. `chandra-hf-wrapper`

直接走命令行 wrapper，脚本在：

- `scripts/chandra_wrapper.py`

这个脚本现在直接走 Chandra 官方 Python API，支持一次一进程和常驻 worker 两种模式：

```bash
pip install chandra-ocr[hf]
python3 scripts/chandra_wrapper.py --method hf --worker
```

如果你想走官方推荐的 vLLM 路线：

```bash
pip install chandra-ocr
chandra_vllm
```

然后把 benchmark 里的 `chandra-vllm` 指到本机 `http://127.0.0.1:8000/v1` 即可。

## 环境变量

必填：

- `OPENAI_API_KEY`

可选：

- `OPENAI_MODEL`
  - 默认：`gpt-5.4`
- `OPENAI_BASE_URL`
  - 默认：`https://api.openai.com/v1`
- `OPENAI_MAX_OUTPUT_TOKENS`
  - 默认：`1200`

## 本地运行

```bash
cargo run
```

MCP server 走标准输入输出，正常情况下不会打印业务文本到 stdout。

如果你想显式跑 server：

```bash
cargo run -- serve
```

## Benchmark 用法

先准备两个 JSON：

- 模型清单：`examples/benchmark/models.example.json`
- 数据集清单：`examples/benchmark/dataset.example.json`

运行：

```bash
cargo run -- benchmark run \
  --models examples/benchmark/models.example.json \
  --dataset examples/benchmark/dataset.example.json
```

默认会把结果写到：

```bash
benchmark-runs/<run-id>.json
benchmark-runs/<run-id>.md
```

从已有结果重建报告：

```bash
cargo run -- benchmark report --input benchmark-runs/<run-id>.json
```

或者另存：

```bash
cargo run -- benchmark report \
  --input benchmark-runs/<run-id>.json \
  --output benchmark-runs/<run-id>-rerendered.md
```

真实文档对比现成示例：

```bash
./.venv-benchmark/bin/pip install "chandra-ocr[hf]"
./.venv-benchmark/bin/pip install transformers qwen-vl-utils accelerate

cargo run --release -- benchmark run \
  --models examples/benchmark/models.real-docs.json \
  --dataset examples/benchmark/dataset.real-docs.json
```

这组 real-docs 示例使用同一批官方公开文档样本，当前包含：

- `financial_table.png`
- `lease_filled.png`

### 模型清单格式

OpenAI 兼容本地服务：

```json
{
  "id": "glm-ocr-vllm",
  "backend": "openai-compatible",
  "base_url": "http://127.0.0.1:8000/v1",
  "api_key": "EMPTY",
  "model": "zai-org/GLM-OCR",
  "max_output_tokens": 2048
}
```

命令行 wrapper：

```json
{
  "id": "lightonocr-wrapper",
  "backend": "command",
  "command": "python3",
  "args": [
    "scripts/run_local_ocr.py",
    "--model",
    "lightonai/LightOnOCR-2-1B"
  ],
  "execution_mode": "worker"
}
```

### 数据集格式

```json
{
  "name": "invoice-smoke-test",
  "default_prompt": "Extract all visible text exactly as written.",
  "cases": [
    {
      "id": "invoice-001",
      "images": [
        "./samples/invoice-001.png"
      ],
      "reference_text": "ACME Corp Invoice #1001"
    }
  ]
}
```

## 构建

```bash
cargo build --release
```

产物：

```bash
./target/release/ocrs-mcp
```

## Claude Desktop 示例

把下面这一段放进你的 MCP 配置里：

```json
{
  "mcpServers": {
    "ocrs": {
      "command": "/home/de/works/ocrs/target/release/ocrs-mcp",
      "env": {
        "OPENAI_API_KEY": "sk-..."
      }
    }
  }
}
```

如果你还没编译，也可以先直接用 Cargo 启动：

```json
{
  "mcpServers": {
    "ocrs": {
      "command": "cargo",
      "args": [
        "run",
        "--release",
        "--manifest-path",
        "/home/de/works/ocrs/Cargo.toml"
      ],
      "env": {
        "OPENAI_API_KEY": "sk-..."
      }
    }
  }
}
```

## 工具参数示例

单张本地图：

```json
{
  "image_path": "/tmp/invoice.png",
  "detail": "original",
  "prompt": "提取所有文字，并按版面结构整理。"
}
```

多张远程图：

```json
{
  "image_urls": [
    "https://example.com/page-1.png",
    "https://example.com/page-2.png"
  ],
  "prompt": "对比两张图的差异，并提取文字。",
  "detail": "high"
}
```

## 开发检查

```bash
cargo fmt
cargo test
cargo clippy --all-targets --all-features -- -D warnings
cargo build --release
```

## Git

仓库已经初始化为 `main` 分支，远端是：

```bash
git@github.com:differs/ocrs.git
```

后续首次推送：

```bash
git push -u origin main
```
