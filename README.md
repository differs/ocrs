# ocrs

一个用 Rust 写的 MCP server，走 `stdio` 协议，默认接 OpenAI `gpt-5.4` 做 OCR 和通用图片理解。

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

默认 prompt 偏 OCR：

> 先尽量准确提取可见文字，再补充图片/布局/UI/表格等理解结果。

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
