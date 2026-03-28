# CLAUDE.md — AI Agent 开发指南

## 项目简介

DevKnowledge (`dk`) — 从 AI 编程对话中提取结构化知识的本地 CLI 工具。

> **完整文档见 [`README.md`](./README.md)**，包含架构图、数据流、所有 CLI 命令用法、配置示例和设计决策。

## 核心规则

1. **每次代码变更后必须同步更新 `README.md`**：包括但不限于新增/修改/删除命令、修改架构、增减依赖、变更配置项、调整数据模型或目录结构。确保 README 中的命令示例、架构图、项目结构、注意事项等内容与代码保持一致。
2. 修改前先阅读相关代码，理解现有实现再动手。
3. 遵循项目现有的代码风格和约定。

## 开发命令

```bash
# 安装
pip install -e ".[dev]"

# 测试（改完代码必须跑通）
python -m pytest

# 运行 CLI
python -m devknowledge <command>
```

## 技术栈

- Python ≥ 3.11, Typer, OpenAI SDK, Pydantic, PyYAML, SQLite FTS5
- 构建：hatchling
- 测试：pytest（mock LLM 调用，内存 SQLite）

## 文件职责

| 文件 | 职责 |
|---|---|
| `cli.py` | Typer CLI 命令入口 |
| `scanner.py` | 文件发现 + 增量处理 |
| `parser/claude_code.py` | Claude Code JSONL 解析与预处理 |
| `parser/codex.py` | OpenAI Codex JSONL 解析与预处理 |
| `parser/base.py` | Parser Protocol 接口定义 |
| `extractor.py` | LLM 知识提取 + 摘要 |
| `storage.py` | SQLite 存储 + 双 FTS5 索引 |
| `config.py` | 配置加载 (`~/.dk/config.yaml`) |
| `digest.py` | 每日 Markdown 摘要生成 |
| `eval.py` | Prompt 评测 |
| `shell.py` | Shell/launchd 集成 |
