# MiniMind Studio — 小模型微调流水线：完整实施方案（S1–S5）

> 目标：把「下载底座 → 准备数据集 → 训练 → 评测 → 导出上架」做成一条**可复现、带门禁、可删除、可发布**的本地流水线，
> 用 minimind-3（64M）这类小模型在单卡消费级显卡上跑通全链路。

---

## 0. 已确认的产品决策

| 决策项 | 结论 |
|---|---|
| 运行形态 | **本地服务 + 浏览器**（FastAPI + 同源静态前端，单端口 `127.0.0.1:8730`） |
| 远程能力 | 仅本机，但 `host` / `token` 做成配置项，改 `0.0.0.0` 时强制 Bearer 鉴权 |
| 代码位置 | **独立新仓库** `D:\llm\minimind-studio`，不修改 `D:\llm\minimind` 上游 |
| 训练底座 | **minimind 系列（原生 .pth）** + **通用 HF 小模型（peft LoRA）** 双引擎 |
| 数据生成 | **模板展开** 与 **LLM 合成** 双路，统一进审核队列与体检门禁 |
| LLM 接入 | **OpenAI 兼容端点**（`baseUrl + apiKey + model`），可指向云端或本地 LM Studio/Ollama/vLLM |
| 模型广场 | **本地模型库 + 直传 HuggingFace / ModelScope**（用户自备 token），不自建市场后端 |
| 导出格式 | LoRA `.pth`、合并 `safetensors`、`GGUF`、`Ollama Modelfile` |
| Python 环境 | **检测 + 引导手动安装**，不做自动装 torch |

### 非目标（全阶段都不做）

- 多用户、账号体系、审核后台、自建市场服务端。
- 公网部署、多机任务分发、分布式训练（DDP/Slurm）。
- 自动安装 CUDA 驱动；不做云 GPU 调度。
- 自动训练超参搜索（NAS / 大规模 sweep）。

---

## 1. 架构

### 1.1 进程模型

```
┌────────────────────────────────────────────────────────────┐
│ minimind-studio.exe?  →  NO.  start.bat → python -m studio │
│                                                            │
│  ┌──────────────────────────────────────────────────────┐  │
│  │ 单个 uvicorn 进程 (127.0.0.1:8730)                   │  │
│  │  · FastAPI 路由                                      │  │
│  │  · 同源托管 web/dist                                 │  │
│  │  · 作业队列（单 GPU 串行，长度 1）                   │  │
│  │  · SSE 事件总线                                      │  │
│  │  · SQLite 索引（可重建投影）                         │  │
│  └───────────────┬──────────────────────────────────────┘  │
│                  │ subprocess（独立进程组）                │
│  ┌───────────────▼──────────────────────────────────────┐  │
│  │ 训练/评测子进程                                      │  │
│  │  · 独占 GPU，跑完即释放显存                          │  │
│  │  · stdout 逐行 JSON 事件                             │  │
│  │  · 取消 = 杀进程树                                   │  │
│  └──────────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────┘
```

**为什么训练必须子进程**：取消能杀干净；OOM 不带崩服务；训练结束显存立即归还。

**为什么单端口同源**：无 CORS、无第二个 dev server、打包只有一个静态目录。

### 1.2 分层与依赖方向（强制）

```
web (React)  ──HTTP/SSE──▶  server (FastAPI)
                               │ 只做校验/调度/转发
                               ▼
                            core (纯 Python 库, 不 import fastapi)
                               │
                               ▼
                       engines (minimind | hf_peft)
```

硬规则：

1. `core` 的每个能力都能用 CLI 单独跑：`python -m core.build --task x.yaml`。
2. `server` 不含业务逻辑。
3. `engines` 是适配器，新增底座只加实现，不动 core/ui。

### 1.3 目录布局

```
D:\llm\minimind-studio\
├─ pyproject.toml
├─ start.bat                    # venv 检测 → 起服务 → 开浏览器
├─ config.example.yaml
├─ README.md
├─ core\
│  ├─ __init__.py
│  ├─ spec.py                   # TaskSpec / RunSpec / HyperParams（pydantic v2）
│  ├─ paths.py                  # HOME 解析、目录创建、跨平台路径
│  ├─ fingerprints.py           # 组合指纹 + 幂等判定
│  ├─ tokens.py                 # tokenizer 单一来源 + 渲染长度实算
│  ├─ analyze.py                # 数据集类型推断 / 需求量估算
│  ├─ build\
│  │  ├─ template.py            # 模板展开（catalog → 变体/参数样例）
│  │  ├─ llm_synth.py           # LLM 合成（OpenAI 兼容）
│  │  ├─ review.py              # 审核队列持久化
│  │  └─ writer.py              # dataset.jsonl 写出 + 统计
│  ├─ check\
│  │  ├─ runner.py              # 检查项注册与执行
│  │  └─ checks\
│  │     ├─ length.py           # 目标标签非空 / 长度实算
│  │     ├─ conflict.py         # 同句异标
│  │     ├─ coverage.py         # 每意图样本数 / 参数覆盖率
│  │     ├─ tokenizer.py        # tokenizer 一致性
│  │     └─ parse.py            # 目标输出可解析
│  ├─ runs.py                   # run 目录生命周期 + 状态机
│  ├─ eval.py                   # 回测 + 泛化 + 三指标
│  ├─ gpu.py                    # torch/cuda/显存/磁盘探测
│  ├─ envcheck.py               # 依赖检测与引导命令
│  ├─ publish\
│  │  ├─ manifest.py            # 发布包 manifest
│  │  ├─ archive.py             # zip 打包
│  │  ├─ huggingface.py         # HF 直传
│  │  └─ modelscope.py          # ModelScope 直传
│  └─ engines\
│     ├─ base.py                # Engine 协议
│     ├─ minimind.py            # minimind 适配（原生 .pth）
│     ├─ minimind_runner.py     # 子进程入口（import trainer/）
│     ├─ hf_peft.py             # 通用 HF + peft
│     ├─ hf_peft_runner.py
│     └─ convert\
│        ├─ hf_to_native.py     # transformers → minimind .pth
│        ├─ merge_lora.py       # LoRA 合并 → safetensors 目录
│        ├─ gguf.py             # llama.cpp 转换调用
│        └─ ollama.py           # Modelfile 生成
├─ server\
│  ├─ app.py                    # 组装、挂静态、健康检查
│  ├─ config.py                 # 服务配置加载
│  ├─ security.py               # 本机判定 / token 鉴权
│  ├─ jobs.py                   # 单 worker 队列、取消、恢复
│  ├─ events.py                 # SSE 总线（带 last-event-id 重放）
│  ├─ db.py                     # index.sqlite（投影，可重建）
│  └─ routes\
│     ├─ system.py  models.py  tasks.py  datasets.py
│     ├─ runs.py    exports.py  publish.py  env.py
├─ web\
│  ├─ package.json  vite.config.ts
│  └─ src\
│     ├─ main.tsx  App.tsx
│     ├─ lib\ api.ts  sse.ts  format.ts
│     └─ pages\
│        ├─ RunsPage.tsx  RunDetailPage.tsx
│        ├─ TaskEditorPage.tsx  DatasetReviewPage.tsx
│        ├─ HealthReport.tsx  EvalReport.tsx
│        └─ ModelLibraryPage.tsx  PublishPage.tsx
├─ templates\
│  └─ tool-call-router\         # 内置任务模板（system prompt / tools.json）
└─ tests\
   ├─ test_spec.py  test_build.py  test_checks.py
   ├─ test_fingerprint.py  test_eval.py  test_export.py
   └─ fixtures\ (小样本 jsonl / 假 tokenizer)
```

### 1.4 数据目录

```
%USERPROFILE%\.minimind-studio\      # 可用 MINIMIND_STUDIO_HOME 覆盖
├─ config.yaml
├─ models\
│  └─ <source>\<repo>\<revision>\    # 只读底座，元数据 model.json
├─ tasks\<taskId>.yaml
├─ tasks\<taskId>\review\            # LLM 合成待审样本
├─ runs\<runId>\
│  ├─ run.yaml                       # 唯一配置真相 + 指纹
│  ├─ dataset.jsonl
│  ├─ build.json
│  ├─ health.json
│  ├─ base.pth 或 base link
│  ├─ lora.pth
│  ├─ merged\                        # safetensors 目录
│  ├─ gguf\
│  ├─ ollama\Modelfile
│  ├─ eval.json
│  └─ console.log
├─ exports\
└─ index.sqlite                      # 投影，可删后重建
```

**删除 run 目录 = 彻底删除**；`index.sqlite` 只是投影，重建扫描目录即可。

---

## 2. 核心数据模型

### 2.1 `tasks/<id>.yaml`

```yaml
id: ola-intent-router
name: Ola 意图路由
version: 1
kind: tool_call_router        # tool_call_router | sft_chat | classification
base: minimind-3              # 逻辑名，run 时解析为具体路径+sha256
system_prompt_file: system.txt
tools_file: tools.json        # 顺序即契约
catalog_file: catalog.md      # 可选：意图清单（用于覆盖率校验）
generation:
  mode: template              # template | llm | both
  variants_per_intent: 12
  param_samples_per_intent: 8
  unknown_min: 10
  llm:                        # 仅 mode=llm/both
    endpoint: http://127.0.0.1:1234/v1
    model: qwen3-8b
    api_key_env: MINIMIND_STUDIO_LLM_KEY
    max_concurrency: 4
    samples_per_call: 20
checks:
  min_intent_accuracy: 0.90
  min_param_exact: 0.70
  max_parse_failure: 0.02
  min_per_intent_samples: 8
  max_length_ratio: 0.90     # required_len ≤ max_seq_len * ratio
```

### 2.2 `runs/<runId>/run.yaml`

```yaml
run_id: 20261026-1530-a1b2
task_id: ola-intent-router
status: done                 # queued|preparing|training|evaluating|done|failed|cancelled
fingerprint: 9f3c...         # sha256(task+dataset+base+hyperparams+engine)
created_at: 2026-10-26T15:30:00+08:00
base:
  name: minimind-3
  path: ~/.minimind-studio/models/modelscope/minimind-3/main
  sha256: <safetensors sha256>
  format: transformers
engine: { name: minimind, version: 0.1.0 }
dataset:
  file: dataset.jsonl
  sha256: <sha256>
  rows: 371
  tokens_max: 2582
  targets_min: 23
hyperparams:
  epochs: 30
  batch_size: 8
  learning_rate: 1.0e-4
  max_seq_len: 2700
  lora_rank: 16
  dtype: float16
  seed: 42
eval:
  temperature: 0.3
  top_p: 0.95
  top_k: 50
  max_new_tokens: 60
  seed: 42
env: { python: 3.11, torch: 2.6.0, cuda: 12.6, gpu: RTX 4080 Laptop }
artifacts: [lora.pth, eval.json, health.json, console.log]
```

### 2.3 `health.json`

```json
{
  "verdict": "block",
  "generated_at": "2026-10-26T15:12:00+08:00",
  "dataset_sha256": "…",
  "checks": [
    { "id": "length.target", "level": "block",
      "message": "403/403 样本 assistant 目标被截断为空",
      "detail": { "max_seq_len": 1200, "tokens_max": 6755, "suggested_max_seq_len": 7420 } },
    { "id": "conflict.duplicate", "level": "block", "count": 23,
      "samples": [{ "text": "列出 src 文件夹的内容", "labels": ["{}", "{\"path\":\"src\"}"] }] },
    { "id": "coverage.params", "level": "warn", "ratio": 0.035,
      "message": "86 条需抽参样本中仅 3 条有参数监督" }
  ]
}
```

`verdict` 取值：`pass` | `warn` | `block`。**`block` 时 `POST /api/runs` 返回 422 且不创建 run。**

### 2.4 `eval.json`

```json
{
  "run_id": "…",
  "mode": "backtest+generalization",
  "overall": { "intent_accuracy": 0.938, "param_exact": 0.035, "parse_failure": 0.005 },
  "per_intent": [{ "intent": "file_list", "total": 13, "correct": 12, "accuracy": 0.923 }],
  "confusion": [{ "gt": "file_glob", "pred": "file_list", "count": 3 }],
  "misclassified": [{ "text": "列出所有 .md 文件", "gt": "file_glob", "pred": "file_list", "raw": "…" }],
  "generalization": { "total": 16, "correct": 15, "accuracy": 0.938 },
  "gate": { "passed": false, "failed": ["param_exact"] }
}
```

### 2.5 SSE 事件

```json
{"t":"stage","stage":"training","total_steps":47}
{"t":"step","step":12,"loss":0.087,"lr":8.1e-5,"eta_s":41,"gpu_mem_mb":8344}
{"t":"log","line":"Epoch:[3/30](20/47) loss: 0.4289"}
{"t":"warn","id":"gpu_mem","message":"预计占用 7.8/12 GB"}
{"t":"stage","stage":"evaluating","total_steps":371}
{"t":"done","verdict":"pass","artifacts":["lora.pth","eval.json"]}
{"t":"error","code":"OOM","message":"CUDA out of memory at step 12"}
```

每个事件带单调 `seq`，`GET /events` 支持 `Last-Event-ID` 重放，页面刷新不丢历史。

---

## 3. API 契约（完整）

```
# 系统与环境
GET    /api/system                       版本/GPU/CUDA/显存/磁盘
GET    /api/env                          依赖检测结果 + 安装引导命令
POST   /api/env/recheck

# 底座
GET    /api/models                       本地底座（含体积/被引用次数）
POST   /api/models/download              {source: hf|modelscope, repo, revision?}
DELETE /api/models/{id}                  校验无 run 引用
POST   /api/models/{id}/convert           transformers → 原生 .pth

# 任务与数据集
GET    /api/tasks
POST   /api/tasks                        {yaml}
GET    /api/tasks/{id}
PUT    /api/tasks/{id}
POST   /api/analyze                      {source} → {kind, requiredFields, estimate}
POST   /api/tasks/{id}/generate          {mode} → review 队列统计
GET    /api/tasks/{id}/review            待审样本（分页）
POST   /api/tasks/{id}/review            {accept:[], reject:[], edits:[]}
POST   /api/tasks/{id}/build             → {dataset, build, health}

# 训练
POST   /api/runs                         {taskId, base, hyperparams} → runId | 409 | 422
GET    /api/runs?taskId=&status=
GET    /api/runs/{id}
GET    /api/runs/{id}/health
GET    /api/runs/{id}/eval
GET    /api/runs/{id}/events             SSE
GET    /api/runs/{id}/log?offset=
POST   /api/runs/{id}/cancel
POST   /api/runs/{id}/resume             {fromResume: true}
DELETE /api/runs/{id}

# 导出与发布
POST   /api/runs/{id}/export             {formats:["lora","merged","gguf","ollama"]}
GET    /api/runs/{id}/exports
POST   /api/runs/{id}/publish            {target:"huggingface"|"modelscope", repo, tokenEnv, private}
GET    /api/publish/{jobId}
```

约定：

- 所有写操作返回 `{ok, data}` 或 `{ok:false, code, message, detail}`。
- `POST /api/runs` 在 `health.verdict == "block"` 时 **422**，body 带 `health`。
- 同时只允许 1 个运行中 run，第二个返回 **409** 并给出当前 `runId`。
- 默认仅监听 `127.0.0.1`；`host != 127.0.0.1` 时 `security.py` 强制 Bearer token，缺失即 401。

---

## 4. 引擎层设计

### 4.1 Engine 协议（`core/engines/base.py`）

```python
class Engine(Protocol):
    name: str
    supports: set[str]            # {"minimind_native", "hf_transformers"}

    def prepare(self, run: RunContext) -> None: ...
    def probe(self, run: RunContext) -> ProbeResult: ...      # 1 step 试跑 + 显存实测
    def train(self, run: RunContext) -> Iterator[Event]: ...  # 产出 step/loss/eta
    def evaluate(self, run: RunContext) -> EvalResult: ...
    def export(self, run: RunContext, fmt: str) -> Path: ...
```

`RunContext` 提供：run 目录、dataset 路径、hyperparams、base 路径、事件回调。

### 4.2 minimind 引擎（`minimind.py`）

**事实依据（已验证）**：

- `D:\llm\minimind\trainer\train_lora.py` 参数：`--from_weight --data_path --max_seq_len --lora_name --epochs --batch_size --num_workers --dtype --from_resume`
- 底座需为原生 `.pth`：`out/full_sft_768.pth`，由 `scripts/convert_hf_to_torch_router.py` 从 transformers 目录转换（键名完全对齐）。
- LoRA：`apply_lora` / `save_lora` / `load_lora` / `merge_lora` 在 `model/model_lora.py`；仅对 `in_features == out_features` 的 Linear 生效，rank 默认 16，实测 0.393M 可训练参数（0.61%）。
- 数据：`dataset/lm_dataset.py::SFTDataset`，用 `bos_id = tokenize("<|im_start|>assistant\n")`、`eos_id = tokenize("<|im_end|>\n")` 打标签，**超长时直接切片，assistant 段可能被整段截掉**（这是本次 0% 的根因）。
- 模板：`model/tokenizer_config.json` 的 chat_template 支持 `tools`，输出 `<tool_call>\n{"name":…,"arguments":…}\n</tool_call>`。
- 实测：371 条、`max_seq_len=2700`、`batch_size=8`、`epochs=30`，显存占用 8344/12282 MiB，约 20–25 分钟。

实现方式：

```
minimind_runner.py:
  sys.path.insert(0, MINIMIND_REPO)        # 从 config 读取，默认 D:\llm\minimind
  from trainer.trainer_utils import init_model
  from model.model_lora import apply_lora, save_lora
  from dataset.lm_dataset import SFTDataset
  复刻 train_lora.py 的训练循环（不复制文件，import 复用）
  每 step 向 stdout 打印一行 JSON 事件
```

**不修改上游 `train_lora.py`**；如需 hooks，用 runner 内自建循环。

### 4.3 HF + peft 引擎（`hf_peft.py`）

- 支持任意 `AutoModelForCausalLM` 小模型（Qwen3-0.6B/1.7B、SmolLM、TinyLlama 等）。
- 依赖 `peft`、`accelerate`；缺失时 `envcheck` 报 `block` 并给安装命令。
- **chat template 与工具调用格式由 TaskSpec 显式声明**，不猜：

```yaml
chat:
  template: "auto"                        # auto | file:<path> | literal
  tool_call_format: "qwen_xml"            # qwen_xml | json_in_content | none
```

- 训练输出 `adapter_model.safetensors`（peft 标准），导出合并时用 `merge_and_unload`。

### 4.4 引擎选择

`TaskSpec.kind` 与底座 `format` 决定引擎：

| 底座 | 数据格式 | 引擎 |
|---|---|---|
| minimind `*.pth` | `{"conversations":[…]}` | `minimind` |
| transformers 目录 | 同上 | 先 `convert`，或直接 `hf_peft` |

UI 上给两个入口：「极小模型（minimind）」与「通用小模型（HF）」，避免用户误配。

---

## 5. 数据集流水线（S1 的核心价值）

### 5.1 两路生成

**A. 模板展开（`build/template.py`）**

读 `catalog_file`（意图清单）→ 每个意图产出：
- 变体：`arguments = {}`（或任务定义的默认参数）
- 参数样例：抽取 `params` 作为 `arguments`
- unknown 兜底集

必须做的两条清洗（本次踩过的坑）：
1. **同句异标剔除**：若某句同时出现在变体和参数样例中，只保留参数样例那条。
2. **参数覆盖统计**：输出 `param_coverage = 有参数标签的样本数 / 需要参数的样本数`。

**B. LLM 合成（`build/llm_synth.py`）**

- 输入：意图名 + 描述 + 边界 + 参数 schema。
- 调用 OpenAI 兼容端点，要求返回严格 JSON 数组。
- 每批 `samples_per_call`（默认 20），`max_concurrency` 默认 4，失败重试 2 次、指数退避。
- 产出直接进 `tasks/<id>/review/`，**不自动并入训练集**。

**C. 审核（`build/review.py` + 前端 `DatasetReviewPage`）**

- 表格：样本 / 意图 / 参数 / 来源（template|llm）/ 重复标记。
- 操作：接受、拒绝、编辑后接受；支持按意图过滤与批量。
- 接受后才写入 `dataset.jsonl`。

### 5.2 体检门禁（`core/check`）

| id | 级别 | 判定 | 对应本次真实问题 |
|---|---|---|---|
| `length.target` | block | 任一渲染样本 `labels` 有效 token 数 == 0 | 403/403 目标为空 |
| `length.budget` | block | `required_len = ceil(max_tokens * 1.1) > max_seq_len` | 6755 > 1200 |
| `conflict.duplicate` | block | 同句存在 ≥2 个不同 `(intent, arguments)` | 23 条 |
| `parse.target` | block | 目标字符串无法解析为 `{name, arguments}` | 保证可评测 |
| `tokenizer.consistency` | block | 训练/体检/评测 tokenizer 的 `sha256` 不一致 | 分布偏移 |
| `coverage.intent` | warn | 某意图样本 < `min_per_intent_samples` | `team_task_update` 仅 3 条 |
| `coverage.params` | warn | 参数覆盖率 < 0.5 | 实测 3.5% |
| `balance.ratio` | warn | 最大类 / 最小类 > 5 | 17 vs 3 |
| `unknown.ratio` | warn | unknown 占比 < 3% | 防误触发 |

`required_len` 由 `tokens.py` 用**真实 tokenizer** 渲染全部样本后计算，绝不写死。

### 5.3 输出

```
runs/<id>/dataset.jsonl     训练用
runs/<id>/build.json        {rows, per_intent, param_coverage, tokens_min/max}
runs/<id>/health.json       门禁结果
```

---

## 6. 训练与评测

### 6.1 训练作业

```
POST /api/runs
 → jobs.enqueue
 → preparing:  校验 base / tokenizer / dataset 哈希，生成 run.yaml
 → probe:      引擎跑 1 step，实测显存；>90% 直接 failed
 → training:   子进程，逐行事件转发 SSE
 → evaluating: 子进程，跑回测 + 泛化
 → done / failed / cancelled
```

- **串行**：`jobs` 用 `asyncio.Lock` + 队列长度 1。
- **取消**：Windows `taskkill /PID <pid> /T /F`；POSIX 杀进程组；状态 `cancelled`，保留 checkpoint。
- **重启恢复**：启动扫描 `index.sqlite`，把 `training/evaluating` 改成 `failed(interrupted)`，**不自动续跑**（避免误烧卡）；UI 提供「续训」按钮走 `--from_resume`。
- **幂等**：`fingerprint` 命中已有 `done` run → 返回 `{reuse:true, runId}`，UI 提示复用。

### 6.2 评测三指标（必须分开报）

1. `intent_accuracy`：意图分类准确率。
2. `param_exact`：**非空参数**样本的参数完全匹配率（当前 3.5%，必须暴露）。
3. `parse_failure`：无法解析为合法 tool_call 的比例。

外加：
- `generalization`：从 `tests/fixtures/generalization.jsonl` 或任务自带泛化集跑一遍。
- `confusion`：混淆矩阵 + 每条错例的原始输出（本次靠这个定位 23 条错误）。
- 固定 `temperature=0.3, top_p=0.95, top_k=50, seed=42`，写入 `run.yaml`，两次同配置结果一致。

---

## 7. 导出与上架（S5）

### 7.1 四种导出

| 格式 | 实现 | 前置 |
|---|---|---|
| `lora` | minimind `save_lora` 已产出 `lora.pth`；HF 为 peft `adapter_model.safetensors` | 训练完成 |
| `merged` | minimind 用 `merge_lora`（源码已实现）；HF 用 `merge_and_unload()`，写出标准 transformers 目录 | 无需额外界 |
| `gguf` | 调 `llama.cpp` 的 `convert_hf_to_gguf.py`，再 `llama-quantize` 可选 | **需外部工具**，`envcheck` 检测；缺失则把该格式标为不可用并给出获取说明 |
| `ollama` | 生成 `Modelfile`（`FROM ./model.gguf` + `TEMPLATE` + `PARAMETER`） | 依赖 GGUF 产物 |

导出目录固定：`runs/<id>/exports/{lora,merged,gguf,ollama}`。

### 7.2 发布包（`publish/manifest.py`）

```json
{
  "schema": "minimind-studio.model/1",
  "name": "ola-intent-router-minimind3-lora",
  "version": "1.0.0",
  "base": { "model": "minimind-3", "sha256": "…" },
  "task": { "id": "ola-intent-router", "kind": "tool_call_router" },
  "training": { "epochs": 30, "rows": 371, "max_seq_len": 2700 },
  "eval": { "intent_accuracy": 0.938, "param_exact": 0.035, "parse_failure": 0.005 },
  "files": [ { "path": "adapter/lora.pth", "sha256": "…", "bytes": 797206 } ],
  "recommended_runtime": { "temperature": 0.3, "max_new_tokens": 60 },
  "chat_template_sha256": "…",
  "tools_sha256": "…",
  "created_at": "…"
}
```

`archive.py` 打成 `dist/<name>-<version>.zip`（含 manifest + 权重 + README）。

### 7.3 直传 HF / ModelScope

- 用户填 `repo`（如 `me/ola-intent-router`）与 token **环境变量名**（不落库、不写日志）。
- HF：`huggingface_hub.HfApi.create_repo` + `upload_folder`。
- ModelScope：`modelscope.hub.api.HubApi` 类似流程。
- 上传前校验：manifest 存在、所有 `sha256` 匹配、无 `console.log` 等敏感文件。
- 上传进度走同一个 SSE 通道；失败可重试，已上传文件跳过。
- **不做审核后台**：模型广场的可见性、LICENSE、卡片信息都由 HF/ModelScope 平台负责。

---

## 8. 前端页面

| 页面 | 内容 | 关键交互 |
|---|---|---|
| ModelLibrary | 底座列表、体积、来源、被引用次数、下载/删除/转换 | 下载进度、删除前引用检查 |
| TaskEditor | 编辑 `task.yaml`、跑 `analyze`、看每意图样本数条形图 | 保存即校验 schema |
| DatasetReview | 合成样本审核表 | 接受/拒绝/编辑、批量、按意图过滤 |
| HealthReport | 门禁清单，block 项给修复建议 | 一键「按建议设置 max_seq_len」 |
| Runs | 历史列表、状态徽标、可复用标记 | 删除、复制配置 |
| RunDetail | stepper + 实时 loss 曲线 + 显存/ETA + 日志 | SSE 重连、取消、续训 |
| EvalReport | 三指标 + 混淆矩阵 + 错例原始输出 | 按意图钻取 |
| ExportPage | 四种格式、产物大小、可用性检测 | GGUF 不可用时解释原因 |
| PublishPage | 目标平台、repo、token 环境变量、进度 | 发布前 manifest 预览 |

技术：React 19 + Vite + Tailwind + recharts（曲线/矩阵）+ zustand（状态）。构建产物 `web/dist` 由 FastAPI `StaticFiles` 同源托管。

---

## 9. 环境与启动

### 9.1 `envcheck.py` 检测项

| 项 | 缺失时 | 引导命令 |
|---|---|---|
| Python ≥ 3.10 | block | 提供下载链接 |
| `torch` + CUDA 可用 | block | `pip install torch --index-url https://download.pytorch.org/whl/cu126` |
| `transformers`/`datasets`/`safetensors` | block | `pip install ...` |
| `peft`/`accelerate` | 仅 HF 引擎需要 | `pip install peft accelerate` |
| `huggingface_hub` / `modelscope` | 仅对应发布目标需要 | `pip install ...` |
| llama.cpp 转换脚本 | 仅 GGUF 需要 | 给出仓库地址与 Python 依赖 |
| 磁盘空间 ≥ 20GB | warn | 显示当前可用 |
| 显存 ≥ 6GB | warn | 显示实测值 |

### 9.2 `start.bat`

```bat
@echo off
if not exist .venv\Scripts\python.exe (
  echo [1/3] 创建虚拟环境…
  python -m venv .venv || goto :err
)
call .venv\Scripts\activate
echo [2/3] 检查依赖…
python -m studio --check || goto :err
echo [3/3] 启动服务 http://127.0.0.1:8730
python -m studio --open-browser
goto :eof
:err
echo 启动失败，请查看上方提示
pause
```

---

## 10. 分阶段实施

### S1 — 数据与体检（无 UI，CLI 优先）

**文件**：`core/spec.py`、`paths.py`、`tokens.py`、`fingerprints.py`、`analyze.py`、`build/template.py`、`build/writer.py`、`check/**`、`runs.py`、`cli.py`

**行为**
- `python -m core.cli analyze --source catalog.md`
- `python -m core.cli build --task tasks/ola-intent-router.yaml`
- `python -m core.cli check --dataset dataset.jsonl --task …`

**验收**
- 对现有 371 条数据跑出 `health.json`，能报出：
  - 参数覆盖率 3.5%（warn）
  - `file_list`/`file_glob` 等小样本意图（warn）
  - 若把 `max_seq_len` 设成 1200，必须报 `length.target` block 并给出建议值 2700+
- 单测：冲突检测、长度实算、指纹稳定。

### S2 — 引擎与作业（仍无 UI）

**文件**：`engines/base.py`、`minimind.py`、`minimind_runner.py`、`core/runs.py`、`server/jobs.py`、`server/events.py`

**行为**
- `python -m core.cli run --task … --epochs 30` 一条命令完成 prepare→probe→train→eval→done
- 产出完整 run 目录；支持 `--cancel`、`--resume`

**验收**
- 用 minimind-3 跑通 371 条，得到 `lora.pth` + `eval.json`
- SSE 事件在 CLI 里以 JSON 行可见
- 模拟 OOM（batch 128）时 probe 阶段报错并退出，不进入 training

### S3 — 服务与最小前端

**文件**：`server/app.py`、`routes/*`、`web/` 骨架、`RunsPage`、`RunDetailPage`

**行为**
- 浏览器看 run 列表 + 实时 loss 曲线 + 日志 + 取消
- `GET /api/system` 显示 GPU/显存
- 页面刷新后 SSE 重连不丢状态

**验收**
- 起服务 → 浏览器发一次训练 → 曲线实时更新 → 关闭页面再打开仍能看到进度
- 第二个 run 请求返回 409

### S4 — 任务编辑、审核与报告

**文件**：`TaskEditorPage`、`DatasetReviewPage`、`HealthReport`、`EvalReport`、`build/llm_synth.py`、`build/review.py`

**行为**
- 编辑任务 → 生成（模板/LLM/两者）→ 审核 → build → 体检 → 训练
- 评测页展示三指标 + 混淆矩阵 + 错例原始输出

**验收**
- 用 OpenAI 兼容端点合成 200 条，审核后并入，体检参数覆盖率提升
- 混淆矩阵能定位 `file_glob → file_list` 这类错误

### S5 — 导出与发布

**文件**：`publish/*`、`engines/convert/*`、`ExportPage`、`PublishPage`、`ModelLibraryPage` 完善

**行为**
- 四种格式导出，GGUF 缺失工具时降级提示
- 打包 zip + manifest
- 直传 HF / ModelScope，进度可见、失败可重试

**验收（全流程黄金路径）**
1. 空环境启动 → `envcheck` 报告缺失项与命令
2. 下载 minimind-3（或复用 `D:\llm\models\minimind-3`）
3. 转换 → 原生 `.pth`
4. 建任务 → 生成数据 → 审核 → build
5. 体检验证：故意把 `max_seq_len` 设 1200 → 必须 block
6. 改回 2700 → 训练 30 轮（约 20–25 分钟）
7. 评测：意图准确率 ≥ 0.90（当前基线 0.938）
8. 导出 LoRA / 合并 / GGUF / Modelfile 四件套
9. 打包 zip，manifest 校验通过
10. 直传 HF 私有仓库成功（可用测试 token）
11. 删除该 run 目录 → 列表消失、磁盘释放

---

## 11. 与现有资产的衔接（迁移）

| 现有 | 处理 |
|---|---|
| `D:\llm\minimind` | 只读依赖，`config.yaml` 里配 `minimind_repo` |
| `D:\llm\models\minimind-3` | 作为本地底座导入，记录 sha256 |
| `out/full_sft_768.pth` | 首次运行时自动生成（`POST /api/models/{id}/convert`） |
| `dataset/sft_router.jsonl` | 导入为 `runs/legacy-router/`，作为 S1 体检的输入样本 |
| `out/lora_router_768.pth` | 导入为历史 run 的产物，`eval.json` 由现有回测结果回填 |
| `docs/llm-training/INTENT_ROUTER_STANDARD.md` | 保留；新工具产出的 `run.yaml` 字段与之对齐，不回写 Ola 仓库 |
| `scripts/build_router_data.py` | 逻辑迁入 `core/build/template.py`，原文件保留不动 |

**不回写、不修改 Ola 仓库**（除非后续单独决定集成）。

---

## 12. 边界情况

| 场景 | 处理 |
|---|---|
| 数据集为空 / 只有 1 类 | `build` 失败，422，提示最少样本数 |
| base 与 task 的 tokenizer 不一致 | `tokenizer.consistency` block |
| 训练中服务被杀 | 重启后标 `failed(interrupted)`，可手动续训 |
| 训练中用户删除 run | 拒绝（409），先 cancel |
| 磁盘不足 | prepare 阶段检查，block |
| 显存不足 | probe 阶段实测，failed，给出建议 batch_size |
| 同一 run 重复导出 | 幂等覆盖，记录 `exports` 时间戳 |
| GGUF 工具缺失 | 该格式不可选，附安装说明，其余三种照常 |
| HF/ModelScope token 无效 | 401 透传为可读错误，不打印 token |
| 发布中断 | 重试跳过已上传文件（按 sha256 比对） |
| 远程模式未带 token | 401，日志记录来源 IP |
| 数据集含敏感内容 | 发布前扫描 `console.log`、`.env`、绝对路径，命中即 block |

---

## 13. 依赖与版本

```toml
# pyproject.toml（建议）
requires-python = ">=3.10"
dependencies = [
  "fastapi>=0.115", "uvicorn[standard]>=0.30", "pydantic>=2.7",
  "pyyaml>=6.0", "sse-starlette>=2.1",
]
[project.optional-dependencies]
train-minimind = ["torch", "transformers", "datasets", "numpy", "safetensors"]
train-hf        = ["peft", "accelerate"]
publish         = ["huggingface_hub", "modelscope"]
test            = ["pytest", "pytest-asyncio", "httpx"]
```

`torch` 不写死版本，由 `envcheck` 引导用户按 CUDA 版本安装。

---

## 14. 验证矩阵

| 层 | 手段 | 覆盖 |
|---|---|---|
| core 单测 | pytest，假 tokenizer + 小样本 | 指纹、长度、冲突、覆盖率、导出 manifest |
| 引擎集成 | 真跑 1 epoch（371 条，约 40 秒） | 事件流、checkpoint、resume |
| API | httpx + 临时 HOME | 422/409/401、SSE 重放 |
| 前端 | 手工 + 一条 Playwright 冒烟（可选） | 训练曲线、刷新重连 |
| 全链路 | 第 10 节 S5 的 11 步黄金路径 | 端到端可用 |

CI 建议（可选）：只跑 core 单测 + API 契约，不跑真训练。

---

## 15. 交付节奏（按顺序，不跳步）

| 阶段 | 可独立交付 | 预计占用 |
|---|---|---|
| S1 | CLI：analyze / build / check，第一份 `health.json` | 1–2 天 |
| S2 | CLI：一次完整训练+评测，run 目录 | 1–2 天 |
| S3 | 浏览器：run 列表 + 实时曲线 | 1–2 天 |
| S4 | 任务编辑 + LLM 合成 + 审核 + 报告 | 2–3 天 |
| S5 | 四种导出 + 打包 + HF/ModelScope 上传 | 2–3 天 |

每个阶段结束都要能回答：**"这一步失败了，用户在哪里看到、怎么修。"**

---

## 16. 需要你知道的三个事实基线

1. **当前模型能力边界**：意图分类 348/371（93.8%），但**参数完全匹配仅 3/86（3.5%）**。S1 的体检会把这条变成红灯，S4 的合成+审核是唯一解法。
2. **训练成本**：371 条 × 30 轮在 4080 Laptop 上约 20–25 分钟，显存 8.3/12 GB，`max_seq_len=2700`、`batch_size=8`。UI 的默认值就取这组。
3. **工具表是契约**：顺序与内容必须训练/推理完全一致。`tools_sha256` 写进 run 与 manifest，任何变更都要求重训，否则模型失效。

---

## 17. 批准后的第一步

落地 S1：

1. 建 `D:\llm\minimind-studio` 仓库骨架（`pyproject.toml` + `core/`）。
2. 实现 `spec.py` / `tokens.py` / `check/**` / `build/template.py` / `cli.py`。
3. 用现有 371 条数据跑出第一份 `health.json`，确认能报出「参数覆盖率 3.5%」和「按 1200 长度会全截断」。
4. 补 4 个单测（长度、冲突、覆盖率、指纹）并跑通。

不改 `D:\llm\minimind`，不碰 Ola 仓库。
