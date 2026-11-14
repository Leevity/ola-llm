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
:: Windows
start.bat
```
```bash
# macOS / Linux
chmod +x start.sh && ./start.sh
```

它会创建 `.venv`、装依赖、做环境自检、构建前端，然后打开 <http://127.0.0.1:8730>。
也可直接用 `python -m server.app`（需先 `pip install -e .`）。

首次使用需要三样东西（**没有固定盘符要求**）：

1. **minimind 上游仓库**（只读依赖，不修改）：把路径写进 `~/.minimind-studio/config.yaml` 的
   `minimind_repo`，或设 `MINIMIND_STUDIO_REPO`。留空会自动探测仓库同级 `../minimind`、`~/minimind`。
2. **底座权重**：`models` 页登记本地的 HF 格式 `minimind-3` 目录（linked，不复制），再点「转原生 .pth」。
   合并导出需要 HF 目录时，会依次查 `run.base.tokenizer_path`、`MINIMIND_STUDIO_HF_BASE`、同级 `../models/minimind-3`。
3. **训练数据**：任务页建任务 → 数据集页模板展开 / 导入 jsonl / LLM 合成 → 审核 → build。
   历史 371 条在 `legacy/data/sft_router.jsonl`；**建议导入补齐带参样本后的
   `legacy/data/sft_router_v2.jsonl`**（见下方「参数抽取与上下文预算」）。

## 目录约定

数据都在 `~/.minimind-studio`（Windows 为 `%USERPROFILE%\.minimind-studio`，可用 `MINIMIND_STUDIO_HOME` 覆盖）：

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
python -m core.cli models --add ~/models/minimind-3
```

## 体检门禁（`health.json`）

| id | 级别 | 判定 |
|---|---|---|
| `length.target` | block | 有样本的 assistant 目标被截成空（训练学不到东西） |
| `length.budget` | block / warn | 最长样本 > `max_seq_len` block；> `max_seq_len × 0.9` warn |
| `conflict.duplicate` | block | 同一句话有 ≥2 个不同标注 |
| `parse.target` | block | 目标无法解析成 `{name, arguments}`，或参数不是 dict |
| `parse.tool` | block | 目标工具不在任务契约的工具表里 |
| `tokenizer.consistency` | block | 体检 tokenizer 与**底座声明目录**的 sha256 不一致（不再是自己跟自己比） |
| `coverage.intent` | warn | 某意图样本数为 0，或 < `min_per_intent_samples` |
| `coverage.params` | warn | 需要抽参的样本里带齐参数的比例 < 50% |
| `coverage.param_names` | warn | 有参数名样本 < 10 条（64M 模型学不会只出现 1~2 次的参数） |
| `schema.parameters` | pass / block | 精简契约 + 完整 schema 存档 → pass；两者皆无且有带参样本 → **block** |
| `schema.type` / `schema.catalog` | warn | 参数类型冲突 / catalog 与工具表有出入 |
| `eval.splits` / `eval.generalization` | warn | holdout 为空或覆盖不足、泛化集缺失/有缺额/仅模板变体 |
| `balance.ratio` / `unknown.ratio` | warn | 长尾（最多类 > 5× 最少类）/ unknown 占比 < 3% |

后三项不是独立检查，是 `check_coverage` 里的条件告警：**只在触发时才出现在报告里**，
全绿时不会留下条目 —— 所以一份干净报告的 check 条数比上表的行数少。

`verdict == "block"` 时 `POST /api/runs` 返回 **422** 并附完整报告，不会创建 run。
`health.suggested_max_seq_len` 可以直接一键应用。

写这份工具的直接原因：371 条历史数据在 `max_seq_len=1200` 下 **全部样本的 assistant 目标被截空**，
训练 loss 不降；而意图准确率 93% 的同时**参数完全匹配只有 4.6%**。两条都被做成了红灯。

## 参数抽取与上下文预算（重要取舍）

`templates/tool-call-router/tools.json` 是 64M 模型在 `max_seq_len=2900` 下的**精简契约**
（只有 `name` + 短 `description`）。实测：内联参数名列表会让 tools 表从 2295 tokens 涨到
3139，完整 JSON Schema 更到 5293 —— 两者都会把 assistant 目标挤出窗口，体检
`length.budget` 直接 block。**不要顺手把 schema 贴回 tools.json**。

- 完整契约（51 个工具，含 `properties` / `required`）存档在 `docs/tool-contract-full.json`，
  供导出、人工核对或将来换更大底座时使用；精简表与完整表的工具名必须一致。
- 参数抽取能力靠**带参样本**教。运行 `python tools/augment_router_data.py` 会从
  `legacy/scripts/build_router_data.py` 的例句/参数样例出发替换参数值，生成
  `legacy/data/sft_router_v2.jsonl`：762 条、带参 62.6%、52 个实际用到的参数名每个 ≥12 条
  （原始 371 条里带参仅 86 条、多数参数名只出现 1~2 次）。tools 表保持精简版不变。
- 完整契约里另有 20 个声明了、但从未在任何例句出现过的参数（`hidden` / `maxDepth` /
  `timeout` …）。脚本不为它们硬造句子，只输出清单；业务需要时应补真实例句。
- 想根治参数抽取，下一步是换更长上下文的底座，或把「51 类路由 + 槽位抽取」拆成两阶段；
  继续调 `epochs` / `learning_rate` 收益有限。

## 微调方式

只支持 **LoRA**，没有全量微调开关：两个引擎都无条件冻结非 LoRA 参数。
`lora_alpha`（0 = 2×rank）、`lora_dropout`、`target_modules` 都是 `HyperParams` 字段，
HF 引擎从 `run.yaml` 读取，**进指纹**：改了会触发新 run，不会复用旧权重。
指纹版本 `FINGERPRINT_VERSION = 2`（`core/fingerprints.py`），涵盖 chat template 内容、
tokenizer 文件组合 sha、LoRA 细节、评测解码参数；升级指纹 schema 时必须 bump 它。

## 评测三段（必须分开看）

回测、留出、泛化三段分开报 —— 混在一起会掩盖两种最常见的问题：

- `overall`（**训练集回测**，in-sample）：只看「学没学会」，指标天然虚高；
- `holdout`：按意图分层切出的**留出集**，每个可切分的意图至少 2 条（v2 切分），看有没有过拟合；
- `generalization`：模板/LLM 造的**新说法**，看换个说法还认不认得。

每段都算三项指标：`intent_accuracy`、`param_exact`（只统计需要抽参的样本）、`parse_failure`。
`gate` 沿用历史语义只看回测，**不能作为发布依据**；`holdout_gate` 看留出集；
`release_gate` 才是发布门禁：holdout 与泛化集必须都真实存在且达标，缺一段直接
`missing:holdout` / `missing:generalization`，绝不把空集当 0 分。`POST /api/runs/{id}/publish`
会拦未通过门禁的 run（返回 422 `RELEASE_GATE_BLOCKED`），确需发实验产物可传 `force=true`。
报告里的 `mode` / `evaluated_segments` 只列真正评过的段，不再谎报包含泛化集。

新报告 `split_version=2`（v1 是「≥10 条的类各抽 1 条」的退化切分，v0 是旧版全量回测）；
`compare` 会把 `eval.split_version` 差异列进 `envDiff`，并把 holdout / 泛化准确率一起摆进主指标表。
评测解码默认贪心（temperature=0 / 96 tokens），与 Playground 一致；逐样本定种，两次评测可复现。**注意 `temperature=0` 只是「我要贪心」的声明，不会原样传给 minimind 引擎**：上游 `generate()`
无条件做 `logits / temperature`，fp16 下 0 会除出 `inf`/`nan`，argmax 拿到的全是垃圾，
表现为每条样本首 token 直接输出 `<|im_end|>`、准确率恒等于 0（`core/engines/minimind_eval_runner._gen_kwargs`
负责在贪心时剥掉采样参数，`tests/test_decode_kwargs.py` 锁死该行为）。

此外还有 `per_intent`、`confusion`、`misclassified`（含模型原始输出，最多 200 条）。

**泛化集的标签必须与题面自洽**，否则会造出「陷阱题」：catalog 里既有
`往下滚动页面` 也有 `往下滚动页面（direction：main）`，若按「第一个子串命中」取参数，
后者会被错配成前者的 `{"direction": "down"}`——题面写 main、标签要 down，模型照题面答反而扣分。
`core/build/generalize.py` 现在取**最长匹配**的样例，并在产出前用 `hint_conflicts()`
丢弃一切「题面提示与标签打架」的样本（实测这条 bug 曾让泛化 `param_exact` 从 0.38 压到 0.25）。

**两阶段路由的第 2 阶段（可选）**：`MINIMIND_STUDIO_CONTRACT_NORMALIZE=1` 新建 run 时，
评测会在模型输出之后按完整契约（`docs/tool-contract-full.json`）丢掉非法键、归一化类型、
丢弃类型不符且非必填的参数，再比对答案。效果记在 `eval.json → params.contract_normalize`，
并**进指纹**——开启与否是两种口径，不能与历史 run 直接比。开关跟着 run 走（写进 run.yaml），
不依赖 shell 环境。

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

两条容易踩的坑，代码里已经处理，但值得知道为什么：

- **tokenizer 取与底座权重配对的那份**。仓库里有两份 6400 词表：上游
  `minimind/model/`（`full_sft_768.pth` 训练用的就是它）与 `models/minimind-3/`（HF 架构模板随包）。
  已验证两者的 `tokenizer.json` **词表逐 id 相同、真实文本编码逐条相同**，差别只是 JSON 缩进
  （482KB 美化 vs 451KB 规范化）——所以 tokenizer 指纹按语义内容（规范化 JSON）算而不是按字节，
  否则这两份等价的词表会被判成两个 tokenizer。真正不同的是 `tokenizer_config.json`：
  上游那份内嵌 `chat_template`，HF 模板里是 `null`，这条差异保留（chat template 本来就该单独进指纹）。
  导出时仍按 `run.base.tokenizer_path` 取，落盘后再读回来做词表等价校验。
- **自训练词表必然触发 `BPE pre-tokenizer was not recognized`**。llama.cpp 的 `get_vocab_base_pre()`
  靠「测试文本编码结果的 sha256」反查一张已收录公开模型的指纹表，MiniMind 的 6400 词表不在表里。
  `tools/gguf_convert.py` 只替换「查表」这一步：从 `tokenizer.json` 读出 `ByteLevel(use_regex=True)`，
  声明 `tokenizer.ggml.pre = "gpt-2"`（与 llama.cpp 的 gpt-2 preset 正则逐字相同，已复算切分边界），
  其余转换逻辑仍走官方脚本。`MINIMIND_STUDIO_GGUF_STRICT=1` 可退回官方行为做对照。

相关环境变量：`MINIMIND_STUDIO_LLAMA_CPP`（llama.cpp 根目录，`tools/setup_llama_cpp.py` 可自动克隆）、
`MINIMIND_STUDIO_EXPORT_TOKENIZER`（强制指定导出用 tokenizer 目录）、
`MINIMIND_STUDIO_GGUF_PRETOKENIZER`（强制指定 pre-tokenizer 名）。

`POST /api/runs/{id}/archive` 会先写 `manifest.json`（schema、底座与数据 sha256、指标、文件清单、
`tools_sha256`）再打 `dist/*.zip`。`POST /publish` 直传 HF / ModelScope：token 只从**环境变量**读取
（`HF_TOKEN` / `MODELSCOPE_API_TOKEN`），不落配置、不进日志；上传前校验 manifest，缺文件、sha 不符、
含 `console.log` 或绝对路径直接拒绝。

## 安全与边界

- 默认只监听 `127.0.0.1`；`host` 改成其它地址时强制 `Authorization: Bearer <token>`（401，常量时间比较）。
  本地模式同样不接受跨站请求：非回环 `Origin` / `Sec-Fetch-Site: cross-site` 一律 403，
  CORS 只放行回环同源与 Vite 开发端口（不再 `allow_origins=["*"]`）。
- 单 GPU 串行：一次只跑一个 run，其余排队（`config.yaml → max_queue`，默认 8）。
  重启时排队中的 run 重新入队**并立即拉起**，不会僵死；中断中的标 `failed(INTERRUPTED)`。
- train / probe / eval / infer 都有子进程超时（`*_timeout_s`），超时标 `failed(TIMEOUT)` 而不是永久挂住；
  子进程日志与事件统一脱敏，token 不会进 `events.jsonl` / `console.log`。
- 训练/评测/导出/转换/推理都在独立子进程，取消 = 杀进程树；OOM 不会带崩服务。
- 指纹（task 契约 + chat template + 数据 + 底座/tokenizer + 超参 + LoRA 细节 + 评测解码 + 引擎）相同的已完成 run 直接复用。
- 服务重启把中断的 run 标成 `failed(INTERRUPTED)`，**排队中的 run 重新入队**，不自动烧卡，UI 给「续训」按钮。
  子进程运行期间监督进程每 15s 写一次 `heartbeat`；没有服务实例时（CLI / 验收脚本直跑），
  进程被关窗口 / kill 后心跳会过期，下次启动或下次跑验收脚本即可把这条 run 判死并回收，
  不会出现「永远停在 training、新 run 全部撞 RunConflict」（阈值 `core.runs.HEARTBEAT_STALE_S`）。
- `tools.json` 的 schema 只从数据推导 + 展示 + 体检告警，**不回写**：写回会改变 `tools_sha256`，
  让历史 run 的指纹失效、幂等复用失效。完整 schema 单独存档在 `docs/tool-contract-full.json`。
- `chat.template` 不是 `auto` 时按任务目录里的 jinja 文件覆盖底座模板，并固化进 run 目录，
  体检 / 训练 / 评测三处用同一份渲染。
- `pad_strategy` 默认 `fixed`（每条样本 pad 到 `max_seq_len`，与上游 `SFTDataset` 一致）；
  选 `bucket` 则按长度分桶组批、只 pad 到批内最长并对齐到 64 的倍数（不对齐会让
  CUDA 分配器每步都换形状，显存反而不降）。该字段进指纹，切换即新 run。

## 开发

```bat
python -m pytest                       :: core 单测 + API 契约 + 数据契约（不需要 GPU）
python tools\augment_router_data.py    :: 重建完整契约存档 + 扩充带参样本（可重复运行）
python tools\verify_s1.py              :: 导入 v2 数据后的体检断言
python tools\verify_s3_api.py          :: 全部接口冒烟
python tools\verify_s5_golden.py       :: 导出 → manifest → zip
python tools\verify_e2e.py             :: 起服务后跑真实 HTTP：SSE 补发 / 排队 / 取消 / 导出
python tools\verify_pipeline.py --task-id ola-router-v2 --epochs 30
                                       :: 真跑一遍：建三段数据 → 训练 → 三段评测 → 导出 → manifest
python tools\gguf_convert.py <merged目录> --outfile out.gguf --outtype f16
                                       :: 自训练词表的 GGUF 转换（需 MINIMIND_STUDIO_LLAMA_CPP）
python tools\setup_llama_cpp.py        :: 克隆 llama.cpp 到 ~/.minimind-studio/llama.cpp
cd web && npm run dev                  :: 前端热更新（/api 反代到 8730）
```

CI（`.github/workflows/ci.yml`）跑三件事：`pip install -e ".[test]" && python -m pytest -q`
（含数据契约可复现检查）、`cd web && npm install && npm run build`、以及真起一次 uvicorn 的
`api-smoke`（统一 404 信封、跨站 403）。真训练 / GGUF / 发布因需要 GPU 与外部资产，仍靠本地验收脚本。

不修改上游 minimind 仓库，也不回写任何其它仓库。

---

## 仓库结构与历史资产

本仓库（`ola-llm`）以 MiniMind Studio 的目录为根 —— `pyproject.toml`、`start.bat` 与 CI 都假设这里就是仓库根，
因此不要把 `web/`、`core/`、`server/` 再套一层目录。仓库只收录源码、配置、测试、模板与文档。

以下内容**不在仓库内**，部署时需自行准备：

| 依赖 | 位置 | 说明 |
|---|---|---|
| 上游训练代码 | 任意目录，`minimind_repo` / `MINIMIND_STUDIO_REPO` 指定 | jingyaogong/minimind，只读引用，子进程动态加载其 `model/`、`dataset/lm_dataset.py`、`trainer/`；留空自动探测 |
| 底座权重 | 本地 HF 目录，`models` 页登记 | minimind-3 约 134 MB，登记后转原生 `.pth` |
| 训练产物 | `out/*.pth`、`checkpoints/*.pth` | 数百 MB，不入库，可按上文流程重新转换 / 训练生成 |
| 运行时数据 | `~/.minimind-studio` | tasks / runs / exports / dist / index.sqlite |

### `legacy/`

2026-10 在上游仓库中做的第一轮可行性验证脚本，原本未纳入任何版本管理，现归档于此。
**仅作存档，不建议直接运行**：这些脚本硬编码了本地绝对路径，且依赖上游 `model/`、`dataset/lm_dataset.py`，
要复现需放回上游仓库对应目录并修正路径。

| 文件 | 用途 |
|---|---|
| `scripts/build_router_data.py` | 51 个工具的模板展开，生成 371 条工具调用样本；逻辑已迁入 `core/build/template.py` |
| `data/sft_router.jsonl` | 那 371 条样本，是体检门禁与三段评测的初始输入 |
| `data/sft_router_v2.jsonl` | 补齐带参样本后的 762 条（由 `tools/augment_router_data.py` 生成），**推荐导入这一份** |
| `scripts/convert_hf_to_torch_router.py` | HF safetensors → 原生 MiniMind `.pth`；对应现在的「转原生」接口 |
| `test_router.py` / `test_router_lora.py` | 底座与 LoRA 微调后的手工推理验证 |
| `eval_router_backtest.py` | 全样本回测：意图分类准确率与参数完全匹配率 |
| `check_len.py` / `check_render.py` | 排查 `max_seq_len=1200` 时目标全被截空，以及 chat template 的渲染结果 |

当时测得的事实基线：意图准确率 93.3%，而参数完全匹配仅 4.6%；`max_seq_len=1200` 时全部样本的
assistant 目标被截成空、loss 不降，修正到 2900 后才复现。这两条正是本仓库体检门禁、三段评测与
数据工程闭环的立项原因。另一个未解决的问题是 51 个工具全部缺 `parameters`、带参样本偏少 —— 这是
数据侧瓶颈，不是超参能修的：现已补出 `sft_router_v2.jsonl`（52 个实际参数名每个 ≥12 条样本）
与完整契约存档 `docs/tool-contract-full.json`，但**正式环境尚未跑过带三段评测的 30 epochs 完整训练**。

### `docs/`

- `tool-contract-full.json` — 51 个工具的完整 JSON Schema（含 `properties` / `required`）。
  因 64M 模型上下文预算不放进训练 prompt，只作契约存档。
- `01-implementation-plan-s1-s5.md` — 完整实施方案：架构、进程模型、数据契约、API、双引擎、验证矩阵与产品决策。
- `02-feature-completion-plan.md` — P0/P1/P2 补全计划：代码事实基线、评测可信度、排队与导出作业、工程化清理。

它们是**当时的计划**，部分条目已实现、部分口径已变化；当前行为以本 README 与代码为准。
