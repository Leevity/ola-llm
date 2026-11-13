# MiniMind Studio

本地的小模型微调流水线：**底座 → 数据 → 训练 → 评测 → 导出上架**，一条可复现、带门禁、可删除的路径。
默认用 [minimind-3](https://github.com/jingyaogong/minimind)（64M）在单张消费级显卡上跑通；也支持任意 HF 小模型 + peft。

```
浏览器 (React) ──HTTP/SSE──▶ FastAPI 服务 ──子进程──▶ 训练 / 评测 / 导出
                                   │
                                   └── core（纯 Python 库，CLI 可单跑）
```

## 快速开始

```bat
start.bat
```

它会创建 `.venv`、装依赖、做环境自检、构建前端，然后打开 <http://127.0.0.1:8730>。

首次使用需要三样东西：

1. **minimind 上游仓库**（只读依赖，不修改）：默认 `D:\llm\minimind`，写进 `%USERPROFILE%\.minimind-studio\config.yaml` 的 `minimind_repo`。
2. **底座权重**：`models` 页登记 `D:\llm\models\minimind-3`（linked，不复制），再点「转原生 .pth」（产物落在 HOME 的 `exports/native/`，不写进上游仓库）。
3. **训练数据**：任务页建任务 → 数据集页模板展开 / 导入 jsonl / LLM 合成 → 审核 → build。

## 目录约定

数据都在 `%USERPROFILE%\.minimind-studio`（可用 `MINIMIND_STUDIO_HOME` 覆盖）：

```
config.yaml
models/index.json                      底座登记（可指向任意目录）
tasks/<id>.yaml                        任务配置（唯一真相）
tasks/<id>/{system.txt,tools.json,catalog.md,build.json,health.json}
tasks/<id>/dataset.jsonl               训练集（已切掉 holdout）
tasks/<id>/holdout.jsonl               从数据集分层抽出的留出集，只用于评测
tasks/<id>/generalization.jsonl        模板/LLM 造出的新说法，只用于评测
tasks/<id>/review/queue.jsonl          LLM 合成 / 错例回灌的待审样本
runs/<id>/run.yaml                     run 配置 + 指纹（唯一真相）
runs/<id>/{dataset.jsonl,holdout.jsonl,generalization.jsonl,chat_template.jinja}
runs/<id>/{lora.pth,resume.pth,eval.json,eval_raw.jsonl,health.json,console.log,events.jsonl}
runs/<id>/exports/{lora,merged,gguf,ollama}/ + status.json + manifest.json
exports/native/<name>_native.pth       transformers → 原生 .pth 的转换产物
exports/jobs.json                      导出/发布作业历史（重启不丢，可取消）
dist/<name>-<version>.zip              发布包
index.sqlite                           run 列表的投影，可删可重建
```

三份数据的文本交集恒为空：审核接收了与 `holdout` / `generalization` 同句的样本后，
会自动把那句从评测文件里删掉，避免「训练过的东西出现在留出集里」。

## CLI（不启服务也能用）

```bat
python -m core.cli env                                        :: 依赖自检
python -m core.cli analyze --task ola-intent-router           :: 数据画像与需求量
python -m core.cli build  --task ola-intent-router            :: 模板展开 dataset.jsonl（含 holdout / 泛化集）
python -m core.cli check  --task ola-intent-router --max-seq-len 1200
python -m core.cli run    --task ola-intent-router --epochs 30 --max-seq-len 2900 [--pad-strategy bucket]
python -m core.cli run    --resume 20261026-1827-6773          :: 从 resume.pth 续训
python -m core.cli export --run 20261026-1827-6773 --formats lora,merged --wait
python -m core.cli infer  --run 20261026-1827-6773 --prompt "帮我看一下 README.md"
python -m core.cli compare --a 20261026-1827-6773 --b 20261026-1900-2a3e [--json]
python -m core.cli schema --task ola-intent-router             :: 从数据推导工具参数 schema
python -m core.cli mistakes --run 20261026-1827-6773 --requeue  :: 错例回灌审核队列
python -m core.cli models --add D:\llm\models\minimind-3
```

## 体检门禁（`health.json`）

| id | 级别 | 判定 |
|---|---|---|
| `length.target` | block | 有样本的 assistant 目标被截成空（训练学不到东西） |
| `length.budget` | block / warn | 最长样本 > `max_seq_len` block；> `max_seq_len × 0.9` warn |
| `conflict.duplicate` | block | 同一句话有 ≥2 个不同标注 |
| `parse.target` | block | 目标无法解析成 `{name, arguments}`，或参数不是 dict |
| `parse.tool` | block | 目标工具不在任务契约的工具表里 |
| `tokenizer.consistency` | block | 体检/训练/评测用的 tokenizer sha256 不一致 |
| `coverage.intent` | warn | 某意图样本数为 0，或 < `min_per_intent_samples` |
| `coverage.params` | warn | 需要抽参的样本里带齐参数的比例 < 50% |
| `schema.parameters` / `schema.type` | warn | 数据里出现的参数名/类型与 `tools.json` 声明不符 |
| `schema.catalog` | warn | catalog 声明的工具与 `tools.json` 有出入 |
| `balance.ratio` / `unknown.ratio` | warn | 长尾（最多类 > 5× 最少类）/ unknown 占比 < 3% |

后两项不是独立检查，是 `check_coverage` 里的条件告警：**只在触发时才出现在报告里**，
全绿时不会留下条目 —— 所以一份干净报告的 check 条数比上表的行数少。

`verdict == "block"` 时 `POST /api/runs` 返回 **422** 并附完整报告，不会创建 run。
`health.suggested_max_seq_len` 可以直接一键应用。

写这份工具的直接原因：371 条历史数据在 `max_seq_len=1200` 下 **全部样本的 assistant 目标被截空**，
训练 loss 不降；而意图准确率 93% 的同时**参数完全匹配只有 4.6%**。两条都被做成了红灯。

## 微调方式

只支持 **LoRA**，没有全量微调开关：两个引擎都无条件冻结非 LoRA 参数。
HF 引擎的 `lora_alpha`（= 2×rank）、`lora_dropout`（0.05）、`target_modules`（q/k/v/o/gate/up/down）
是写死在 `hf_peft_runner.py` 里的，不进 `HyperParams` 也就进不了指纹 —— 要开放得先加字段
并 bump `FINGERPRINT_VERSION`，否则历史 run 的幂等复用会失效。

## 评测三段（必须分开看）

回测、留出、泛化三段分开报 —— 混在一起会掩盖两种最常见的问题：

- `overall`（**训练集回测**，in-sample）：只看「学没学会」，指标天然虚高；
- `holdout`：数据集内按意图分层抽 10% 出来的**留出集**，看有没有过拟合；
- `generalization`：模板/LLM 造的**新说法**，看换个说法还认不认得。

每段都算三项指标：`intent_accuracy`、`param_exact`（只统计需要抽参的样本）、`parse_failure`。
`gate` 沿用历史语义只看回测；**发布前该看 `holdout_gate`**，两者各用自己的阈值。
新报告 `split_version=1`；旧 `eval.json` 是 0，前端会标注「旧版本未做 holdout，指标不可比」。

此外还有 `per_intent`、`confusion`、`misclassified`（含模型原始输出，最多 200 条）。

对比两次 run 用 `python -m core.cli compare` 或页面 `/runs/compare`：除了指标差值，
还会列出 `envDiff` —— 数据集 sha、底座、超参、任务契约任一不同，指标差异就不该算作模型改进。

## API

所有响应都是 `{ok, data}` 或 `{ok:false, code, message, detail}`。

```
GET    /api/system   /api/env   /api/env/recheck
POST   /api/maintenance/gc                            清理过期的 tasks/adhoc-* 临时目录
GET    /api/models   POST /api/models/{import,download}   DELETE /api/models/{id}   POST /api/models/{id}/convert
GET    /api/tasks    POST /api/tasks   GET|PUT|DELETE /api/tasks/{id}
POST   /api/analyze
POST   /api/tasks/{id}/generate      GET|POST /api/tasks/{id}/review
POST   /api/tasks/{id}/build         POST /api/tasks/{id}/catalog/rebuild
GET    /api/tasks/{id}/dataset       GET /api/tasks/{id}/schema
POST   /api/datasets/check   POST /api/datasets/catalog   GET /api/datasets/tokenizer
POST   /api/runs   GET /api/runs   GET /api/runs/{id}
GET    /api/runs/compare?a=&b=
GET    /api/runs/{id}/health|eval|log|events(SSE)
GET    /api/runs/{id}/mistakes        POST /api/runs/{id}/mistakes/requeue
POST   /api/runs/{id}/infer           Playground 推理（每次冷启动一个子进程）
POST   /api/runs/{id}/cancel|resume   DELETE /api/runs/{id}
GET    /api/runs/{id}/exports   POST /api/runs/{id}/exports
GET    /api/runs/{id}/manifest  POST /api/runs/{id}/archive  POST /api/runs/{id}/publish
GET    /api/publish?runId=&kind=  GET /api/publish/{jobId}  POST /api/publish/{jobId}/cancel
```

约定：

- `POST /api/runs` 体检 block → 422；已有 run 在跑时不拒绝，而是**排队**（`{queued: true, position: 1}`），
  队列满 → 429 `QUEUE_FULL`；`GET /api/runs` 与 `/api/system` 都返回 `queue`。
- `/api/runs/compare` 必须排在前面的路由之前注册，否则会被当成 `run_id`。
- SSE 每个事件带单调 `seq`，刷新页面用 `Last-Event-ID` 补发，不丢历史。
- 导出/发布作业落盘在 `exports/jobs.json`，重启后仍能查到；`POST /api/publish/{jobId}/cancel`
  对导出是杀子进程树，对上传是在下一个文件前中断。
- `infer` 在 GPU 被 run 占用时返回 409 `GPU_BUSY`，单次超时 504 `TIMEOUT`（`config.infer_timeout_s`）。

## 导出与发布

| 格式 | 产物 | 前置 |
|---|---|---|
| `lora` | `exports/lora/lora.pth`（或 peft `adapter/`） | 训练完成 |
| `merged` | `exports/merged/*.safetensors` + tokenizer | 需要一份 transformers 底座目录 |
| `gguf` | `exports/gguf/model-f16.gguf`（可选 Q4_K_M） | `config.yaml → llama_cpp_dir` 指向 llama.cpp |
| `ollama` | `exports/ollama/Modelfile` + README | 已有 GGUF |

`POST /api/runs/{id}/archive` 会先写 `manifest.json`（schema、底座与数据 sha256、指标、文件清单、
`tools_sha256`）再打 `dist/*.zip`。`POST /publish` 直传 HF / ModelScope：token 只从**环境变量**读取
（`HF_TOKEN` / `MODELSCOPE_API_TOKEN`），不落配置、不进日志；上传前校验 manifest，缺文件、sha 不符、
含 `console.log` 或绝对路径直接拒绝。

## 安全与边界

- 默认只监听 `127.0.0.1`；`host` 改成其它地址时强制 `Authorization: Bearer <token>`（401）。
- 单 GPU 串行：一次只跑一个 run，其余排队（`config.yaml → max_queue`，默认 8）。
- 训练/评测/导出/转换/推理都在独立子进程，取消 = 杀进程树；OOM 不会带崩服务。
- 指纹（task 契约 + 数据 + 底座 + 超参 + 引擎）相同的已完成 run 直接复用。
- 服务重启把中断的 run 标成 `failed(INTERRUPTED)`，**排队中的 run 重新入队**，不自动烧卡，UI 给「续训」按钮。
- `tools.json` 的 schema 只从数据推导 + 展示 + 体检告警，**不回写**：写回会改变 `tools_sha256`，
  让历史 run 的指纹失效、幂等复用失效。
- `chat.template` 不是 `auto` 时按任务目录里的 jinja 文件覆盖底座模板，并固化进 run 目录，
  体检 / 训练 / 评测三处用同一份渲染。
- `pad_strategy` 默认 `fixed`（每条样本 pad 到 `max_seq_len`，与上游 `SFTDataset` 一致）；
  选 `bucket` 则按长度分桶组批、只 pad 到批内最长并对齐到 64 的倍数（不对齐会让
  CUDA 分配器每步都换形状，显存反而不降）。该字段进指纹，切换即新 run。

## 开发

```bat
python -m pytest                       :: core 单测 + API 契约（不需要 GPU）
python tools\verify_s1.py              :: 371 条数据的体检断言
python tools\verify_s3_api.py          :: 全部接口冒烟
python tools\verify_s5_golden.py       :: 导出 → manifest → zip
python tools\verify_e2e.py             :: 起服务后跑真实 HTTP：SSE 补发 / 409 / 取消 / 导出
cd web && npm run dev                  :: 前端热更新（/api 反代到 8730）
```

CI（`.github/workflows/ci.yml`）跑两件事：`pip install -e ".[test]" && python -m pytest -q`，以及
`cd web && npm install && npm run build`。

不修改上游 `D:\llm\minimind`，也不回写任何其它仓库。

---

## 仓库结构与历史资产

本仓库（`ola-llm`）以 MiniMind Studio 的目录为根 —— `pyproject.toml`、`start.bat` 与 CI 都假设这里就是仓库根，
因此不要把 `web/`、`core/`、`server/` 再套一层目录。仓库只收录源码、配置、测试、模板与文档。

以下内容**不在仓库内**，部署时需自行准备：

| 依赖 | 位置 | 说明 |
|---|---|---|
| 上游训练代码 | `D:\llm\minimind`（可由 `minimind_repo` 配置） | jingyaogong/minimind，只读引用，子进程动态加载其 `model/`、`dataset/lm_dataset.py`、`trainer/` |
| 底座权重 | `D:\llm\models\minimind-3` | HF 格式 64M 模型约 134 MB，在模型页登记后转原生 `.pth` |
| 训练产物 | `out/*.pth`、`checkpoints/*.pth` | 数百 MB，不入库，可按上文流程重新转换 / 训练生成 |
| 运行时数据 | `%USERPROFILE%\.minimind-studio` | tasks / runs / exports / dist / index.sqlite |

### `legacy/`

2026-10 在上游仓库中做的第一轮可行性验证脚本，原本未纳入任何版本管理，现归档于此。
**仅作存档，不建议直接运行**：这些脚本硬编码了本地绝对路径，且依赖上游 `model/`、`dataset/lm_dataset.py`，
要复现需放回上游仓库对应目录并修正路径。

| 文件 | 用途 |
|---|---|
| `scripts/build_router_data.py` | 51 个工具的模板展开，生成 371 条工具调用样本；逻辑已迁入 `core/build/template.py` |
| `data/sft_router.jsonl` | 那 371 条样本，是体检门禁与三段评测的初始输入 |
| `scripts/convert_hf_to_torch_router.py` | HF safetensors → 原生 MiniMind `.pth`；对应现在的「转原生」接口 |
| `test_router.py` / `test_router_lora.py` | 底座与 LoRA 微调后的手工推理验证 |
| `eval_router_backtest.py` | 全样本回测：意图分类准确率与参数完全匹配率 |
| `check_len.py` / `check_render.py` | 排查 `max_seq_len=1200` 时目标全被截空，以及 chat template 的渲染结果 |

当时测得的事实基线：意图准确率 93.3%，而参数完全匹配仅 4.6%；`max_seq_len=1200` 时全部样本的
assistant 目标被截成空、loss 不降，修正到 2900 后才复现。这两条正是本仓库体检门禁、三段评测与
数据工程闭环的立项原因。另一个未解决的问题是 51 个工具全部缺 `parameters`、带参样本偏少 —— 这是
数据侧瓶颈，不是超参能修的。

### `docs/`

两份实施前的决策记录，建议按序阅读：

- `01-implementation-plan-s1-s5.md` — 完整实施方案：架构、进程模型、数据契约、API、双引擎、验证矩阵与产品决策。
- `02-feature-completion-plan.md` — P0/P1/P2 补全计划：代码事实基线、评测可信度、排队与导出作业、工程化清理。

它们是**当时的计划**，部分条目已实现、部分口径已变化；当前行为以本 README 与代码为准。
