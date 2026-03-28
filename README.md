# DevKnowledge (`dk`)

从 AI 编程工具对话中自动提取结构化知识的本地 CLI 工具。

## 项目概述

开发者每天使用 AI 编程工具产生大量对话记录，其中包含有价值的问题解决方案、技术决策和学习。本工具自动扫描这些对话文件，通过 LLM 提取结构化知识，存入本地 SQLite 数据库，支持全文搜索和每日摘要。

**支持的数据源：**
- **Claude Code** — `~/.claude/projects/*/*.jsonl`
- **OpenAI Codex** — `~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl`

## 架构

```
CLI (Typer)
  ├── dk scan      →  Scanner → Parser → Extractor (LLM) → Storage (SQLite)
  ├── dk search    →  Storage (双 FTS5 索引)
  ├── dk digest    →  Storage → Digest (Markdown 生成)
  ├── dk status    →  Storage (统计查询)
  ├── dk eval run  →  Extractor + 标注数据集 → 评测报告
  └── dk init      →  Shell 集成 (.zshrc/.bashrc)
```

### 核心数据流

```
~/.claude/projects/*/*.jsonl        (Claude Code)
~/.codex/sessions/*/*/*/rollout-*.jsonl  (Codex)
  → 文件扫描 (增量, 按 mtime 过滤, 自动检测数据源类型)
  → JSONL 解析 (各源独立解析器, 过滤噪音)
  → [msg:N] 标注格式化
  → LLM 提取 (分块并行) + 摘要 (单次完整调用)
  → SQLite 存储 (content_hash 去重)
  → 双 FTS5 索引 (unicode61 BM25 + trigram CJK)
```

## 项目结构

```
devknowledge/
  __init__.py
  __main__.py       # python -m devknowledge 入口
  cli.py            # Typer CLI 命令定义 (scan/search/digest/today/status/eval/init)
  scanner.py        # 文件发现 + 增量处理 (hash 比对, 变更时清理旧数据重新提取)
  parser/
    base.py          # Parser Protocol + ParsedMessage/ParsedConversation 数据模型
    claude_code.py   # Claude Code JSONL 解析器 (预处理过滤 + [msg:N] 标注)
    codex.py         # OpenAI Codex JSONL 解析器 (rollout 文件解析 + 噪音过滤)
  extractor.py      # LLM 知识提取 (OpenAI API, json_object 模式, 指数退避重试)
  storage.py        # SQLite CRUD + 双 FTS5 索引 + 触发器自动同步
  config.py         # ~/.dk/config.yaml 加载 + 首次运行初始化
  digest.py         # 每日 Markdown 摘要生成 (按知识类型分组)
  eval.py           # Prompt 评测 (Precision/Recall/F1/Type Accuracy/Noise Rate)
  shell.py          # Shell 集成 (dk init 标记守卫) + macOS launchd 定时扫描
tests/
  test_cli.py       # CLI 命令集成测试
  test_config.py    # 配置加载测试
  test_digest.py    # 摘要生成测试
  test_extractor.py # 提取结果规范化测试
  test_parser.py    # Claude Code JSONL 解析 + 预处理测试
  test_codex_parser.py  # Codex JSONL 解析测试
  test_scanner.py   # 时间过滤 + 扫描逻辑测试
  test_storage.py   # SQLite 存储 + FTS 搜索 + 去重测试
```

## 数据目录

所有运行时数据存放在 `~/.dk/`：

```
~/.dk/
  config.yaml       # 配置文件 (LLM 设置, 数据源路径, 摘要输出)
  knowledge.db       # SQLite 数据库 (conversations + knowledge_items + FTS 索引)
  digests/           # 每日摘要 Markdown 文件
  eval/              # 评测数据集 (dataset.yaml)
  errors/            # 错误日志
  logs/              # launchd 定时任务日志
```

## CLI 命令

### 扫描与提取

```bash
# 扫描最近 7 天的新对话，提取知识 (默认行为)
dk scan

# 指定时间范围
dk scan --since 14d          # 最近 14 天
dk scan --since 2w           # 最近 2 周
dk scan --since 2026-03-01   # 指定日期起

# 重试之前失败的对话
dk scan --retry

# 详细日志
dk scan --verbose
```

### 搜索

```bash
# 全文搜索 (支持中英文)
dk search "CORS 跨域"
dk search "database migration"

# 限制结果数
dk search "proxy" --limit 5

# 按知识类型过滤
dk search "error" --type solution
dk search "vite" --type command
```

### 每日摘要

```bash
# 生成今日摘要 (输出到 ~/.dk/digests/YYYY-MM-DD.md)
dk digest

# 指定日期
dk digest --date 2026-03-27
```

### 状态查看

```bash
# 查看知识库统计: 总对话数、成功/失败/跳过数、最近失败列表
dk status
```

### Prompt 评测

```bash
# 用当前 prompt 跑评测集
dk eval run

# 指定评测数据集
dk eval run --dataset /path/to/dataset.yaml
```

### Shell 集成

```bash
# 安装: 在 .zshrc/.bashrc 添加每日知识提醒
dk init

# 卸载 shell 集成
dk init --uninstall

# 安装 macOS launchd 定时扫描 (每天 9:00)
dk init --notify
```

## 开发命令

```bash
# 安装开发依赖
pip install -e ".[dev]"

# 运行全部测试 (97 个)
python -m pytest

# 运行带覆盖率
python -m pytest --cov=devknowledge

# 运行单个测试模块
python -m pytest tests/test_parser.py -v
python -m pytest tests/test_storage.py -v

# 通过 module 运行 CLI (无需 pip install)
python -m devknowledge scan --verbose
```

## 关键设计决策

### 知识类型

5 种固定类型：`problem` | `solution` | `decision` | `command` | `learning`

### ID 与去重

- **conversation.id** = `SHA256(file_path)[:40]` — 文件路径到记录的稳定映射
- **content_hash** = `SHA256(conversation_id:type:normalized_content)[:40]` — 去重约束
- normalized = strip + collapse whitespace，**不做 lowercase**（防止大小写不同但内容不同的条目被误去重）

### 增量处理

- 通过 `file_hash`（文件内容的 SHA256）判断文件是否变更
- 未变更 → 跳过；已变更 → 删除旧 knowledge_items 后重新提取
- **竞态安全**：先读取文件内容到内存，再对内存中的 bytes 计算 hash

### JSONL 预处理

各解析器独立过滤噪音以减少 LLM token 消耗 (约 60-80%)：

**Claude Code：**
- 跳过顶层类型：`file-history-snapshot`、`progress`、`last-prompt`
- 跳过 content block：`thinking`
- 工具调用：只保留 `[tool: name]`，丢弃参数和 tool_result 内容
- 跳过 `subagents/` 目录下的文件

**Codex：**
- 跳过顶层类型：`session_meta`、`turn_context`、`compacted`
- 跳过：`reasoning`（加密内容）、`function_call_output`、`custom_tool_call_output`
- 跳过 `developer` 角色消息（系统提示）和 `response_item` 中的 `user` 消息（与 `event_msg.user_message` 重复）
- 工具调用：只保留 `[tool: name]`（`function_call` 和 `custom_tool_call`）
- 仅处理 `rollout-*.jsonl` 文件

### 双 FTS5 索引

- `knowledge_fts`：`unicode61` tokenizer — 用于 BM25 排名（英文效果好）
- `knowledge_fts_cjk`：`trigram` tokenizer — 用于 CJK 子串匹配（中文搜索）
- 搜索时查询两个索引，合并去重结果
- INSERT/DELETE 触发器自动同步两个索引

### LLM 调用策略

- **知识提取**：分块处理（每块 ≤ 200 条消息），多块时并行调用（最多 4 线程）
- **对话摘要**：使用完整对话内容，单独一次调用
- 两者**不共享**同一个 LLM 调用
- 使用 `response_format: {"type": "json_object"}`
- 失败时指数退避重试 2 次
- **多供应商支持**：可配置多个 provider，每个有独立的 `base_url`、`model`、`api_keys`，所有 client 按 round-robin 轮询调用

## 配置文件

`~/.dk/config.yaml` 示例：

```yaml
llm:
  provider: openai
  model: gpt-4o-mini
  api_key_env: OPENAI_API_KEY    # 从此环境变量读取 API key
  base_url: null                  # 可选，用于 OpenAI 兼容 API
  temperature: 0.3

  # 多供应商配置 (可选)：每个 provider 有独立的 base_url、model、api_keys
  providers:
    - name: zhipu
      base_url: https://open.bigmodel.cn/api/paas/v4
      model: glm-4-flash
      api_keys:
        - your-zhipu-key
    - name: deepseek
      base_url: https://api.deepseek.com
      model: deepseek-chat
      api_key_env: DEEPSEEK_API_KEY

sources:
  - name: claude-code
    paths:
      - ~/.claude/projects/*/
    enabled: true
  - name: codex
    paths:
      - ~/.codex/sessions/*/*/*/
    enabled: true
digest:
  output_dir: ~/.dk/digests
  format: markdown
```

**配置说明**：
- 顶层 `llm` 字段（`model`/`base_url`/`api_keys`）作为默认供应商
- `providers` 列表中的每个条目是一个独立的供应商，拥有自己的 `base_url`、`model` 和 `api_keys`/`api_key_env`
- 所有供应商的 client 合并后按 round-robin 轮询，遇到 429 限流自动切换到下一个 client
- 可以只配顶层不配 `providers`（单供应商），也可以只配 `providers` 不配顶层

**首次运行**：`dk scan` 会自动创建 `~/.dk/` 目录、初始化数据库、写入默认配置。如果没有任何可用的 API key，会提示并退出。

## 依赖

- Python ≥ 3.11
- typer ≥ 0.12（CLI 框架）
- openai ≥ 1.30（LLM API 客户端）
- pydantic ≥ 2.7（数据验证）
- pyyaml ≥ 6.0（配置文件解析）
- SQLite FTS5（Python 内置，需系统 SQLite 支持 trigram tokenizer）

## 注意事项

1. **API Key**：运行前需要配置 API key（顶层 `api_keys`/`api_key_env`，或 `providers` 中的对应字段，至少有一个可用）
2. **数据源路径**：默认扫描 Claude Code (`~/.claude/projects/*/`) 和 Codex (`~/.codex/sessions/*/*/*/`) 下的 JSONL 文件。Claude Code 不处理 `subagents/`，Codex 只处理 `rollout-*.jsonl`
3. **默认时间窗口**：`dk scan` 不带 `--since` 时默认只处理最近 7 天（按文件 mtime）
4. **存储位置**：所有数据在 `~/.dk/`，数据库文件为 `~/.dk/knowledge.db`
5. **Shell 标记守卫**：`dk init` 使用 `# >>> dk-init >>>` / `# <<< dk-init <<<` 标记，`dk init --uninstall` 只移除标记内的内容
6. **测试运行**：测试使用内存 SQLite 和 mock，不依赖真实 API key 或文件系统
7. **评测数据集**：放在 `~/.dk/eval/dataset.yaml`，YAML 格式，包含 conversation_file 路径和 expected_items
