# MiniMind Studio 功能补全计划（P0 + P1 + P2 全量）

目标目录：`D:\llm\minimind-studio`。上游 `D:\llm\minimind` 与 `D:\llm\models\minimind-3` **只读**，本计划不需要写入它们。

---

## 1. 已确认的决策

| 议题 | 决定 |
|---|---|
| 范围 | P0 + P1 + P2 全量 |
| holdout 语义 | **双轨**：数据集内分层抽 10% 做 `holdout`（训练集相应变小）+ 另造 `generalization` 新说法 |
| Playground | 每条请求起一个子进程（冷启动 5–15s），不做常驻 worker |
| 工程化 | `git init` + GitHub Actions CI；CLI 补 `export/infer/compare`；清理死配置 |
| tools.json schema | **只推导 + 展示 + 体检告警，不写回**（`tools_sha256` 不变，历史 run 仍可复用） |
| 训练排队 | **真排队**：已有活跃 run 时新建 `queued` run 并返回位置，不再 409 |
| 旧 run 兼容 | 向后兼容；旧 `eval.json` 显示「旧版本未做 holdout」，不做回填重跑 |

---

## 2. 代码事实基线（已逐条核实，本计划据此改动）

| 事实 | 位置 |
|---|---|
| 回测用**全部训练集**，无 holdout | `core/engines/minimind_eval_runner.py:129`、`core/engines/hf_peft_runner.py:300` |
| 聚合只分 backtest / generalization | `core/services.py:518-522` |
| `generalization.jsonl` **只有消费者，没有生产者** | `core/services.py:346-350`（仅 copyfile） |
| 错例上限 60，且不含 gold 参数 | `core/eval.py:30,122-130` |
| 模板变体封顶 18（6 前缀 × 3 后缀） | `core/build/template.py:30-31,100-114` |
| 51 个工具全部缺 `parameters` | `.devhome/tasks/ola-intent-router/tools.json`（实测 `51 / 0`） |
| 后端已支持 `edits`，前端未接 | `server/routes/tasks.py:44,205`；前端 `TaskDetailPage.tsx` 无 `edits` |
| 训练只传 `max_seq_len` | `web/src/pages/TaskDetailPage.tsx:126` |
| 无 infer / compare | 全仓 `grep -i "infer\|playground\|compare"` 无命中 |
| 活跃 run 存在即 409，`max_workers` 形同虚设 | `server/jobs.py:32,90-91`；`core/services.py:327-328` |
| `recover()` 把 `queued` 也标 failed | `server/jobs.py:46-55` |
| 导出/发布作业纯内存、不可取消 | `server/routes/exports.py:20,95,195` |
| 一个任务只能有一个活跃 run | `core/runs.py:152-156` |
| 转账原生在**服务进程内** import torch | `server/routes/models.py:14,111`（docstring 与实现矛盾） |
| manifest 绝对路径正则漏正斜杠 | `core/publish/manifest.py:14`（`C:/Users/x` 不匹配） |
| `adhoc-<digest>` 目录永不清理 | `server/routes/datasets.py:86-101` |
| 死配置：`ChatSpec.tool_call_format`、`DatasetRef.targets_min/max`、`HyperParams.num_workers`、`RunSpec.resumed_from` | `core/spec.py:89,226-227,191,260` |
| `TokenizerAdapter.set_chat_template` 从未被调用 | `core/tokens.py:72-75` |
| 无 `.git`、无 CI；已有 42 个 pytest | 实测 `NO_GIT`，`tests/` 5 个文件 |
| 上游 `SFTDataset` 全量 pad 到 `max_length` | `D:\llm\minimind\dataset\lm_dataset.py:109-115` |

---

## 3. 阶段 A：评测可信度（P0）

### A1. 数据切分（新增 `core/build/split.py`）

- `split_rows(rows, ratio, seed, min_train_per_intent=4) -> (train, holdout)`
  - 按 label（`target_call().name` 或 `target_label()`）分层；每个意图用 `random.Random(f"{seed}:{label}")` 打乱后取 `floor(n*ratio)`，且保证 `train` 至少留 `min_train_per_intent` 条、`n < 4` 时该意图不切出 holdout。
  - 完全确定性：同一 `rows + ratio + seed` → 同一结果。
- `write_holdout(task, rows) -> Path`：写 `tasks/<id>/holdout.jsonl`（`to_disk_row` 形态，与 dataset 一致）。
- `holdout_texts(task) -> set[str]`：读回时用 `conversation_key` 归一化。
- `remove_from_holdout(task, texts) -> int`：从 `holdout.jsonl` 删除给定文本，返回删除条数（供审核接收后做数据卫生）。
- `read_holdout(task) -> list[dict]`。

### A2. 泛化集生成（新增 `core/build/generalize.py`）

两级来源，离线优先：

1. **离线模板**（无需 LLM）：内置与训练前缀/后缀**不相交**的标记集，围绕 catalog 的每条 example 生成新说法：
   - 前缀：`麻烦` `帮忙` `辛苦` `想请你` `可以帮我` `劳驾`
   - 后缀：`呢` `吧` `好吗` `行不行` `谢谢啦` `一下`
   - 组合顺序与 `template.py` 不同，产出后**强制过滤**掉 `dataset ∪ holdout` 中已存在的文本（归一化空白比较）。
2. **LLM 补充**（可选）：`generalize_with_llm()` 复用 `core/build/llm_synth.synthesize()` 的 `_post_chat`，绕过审核队列直接写文件（泛化集不参与训练，无需审核）。

`generate_generalization(task, *, per_intent=4, mode="template"|"llm") -> dict` 返回 `{rows, per_intent, shortfall, source}`；不足额时写 `shortfall` 并在 UI 提示，绝不重复训练文本。

**保证**：`conversation_key(g)` 与 `dataset ∪ holdout` 的交集恒为空（有单测）。

### A3. 接入构建流水线（`core/build/__init__.py`）

- `build_from_template()` / `import_jsonl()`：`merge_rows` 之后调用 `split_rows` → `write_dataset(train)` + `write_holdout(holdout)`；再调 `generate_generalization()` 写 `tasks/<id>/generalization.jsonl`。
- `build.json` 增加 `train_rows / holdout_rows / generalization_rows / generalization_shortfall`。
- `rebuild_catalog_from_dataset()` 不变。

### A4. Schema 扩展（`core/spec.py`）

```python
class GenerationSpec(BaseModel):      # 新增两字段，默认值保持旧行为
    holdout_ratio: float = 0.1       # 0 = 关闭
    generalization_per_intent: int = 4

class DatasetRef(BaseModel):
    # 删除 targets_min / targets_max
    holdout_rows: int = 0
    generalization_rows: int = 0

class EvalReport(BaseModel):
    split_version: int = 0           # 1 = 新版（区分「旧 run」与「数据集太小」）
    holdout: Generalization = Field(default_factory=Generalization)
    splits: dict[str, int] = Field(default_factory=dict)   # train/holdout/generalization
```

`GenerationSpec` 不在 `task_contract()` 里（`core/fingerprints.py:20-35`），所以新增字段**不改变已有 run 的指纹**。

### A5. run 目录复制与记录（`core/services.py`）

- `create_run()` 增加：复制 `holdout.jsonl`（若存在）到 run 目录；`dataset_ref()` 写入 `holdout_rows` / `generalization_rows`。
- 当前 `active = runs.active_run(); raise RunConflict` (行 327-328) 改为仅在 `queue_ok=False` 时保留（见 D1）。

### A6. 评测子进程（两个 runner）

`minimind_eval_runner.py:126-130` 与 `hf_peft_runner.py:291-301` 统一为：

```python
train = _read_jsonl(os.path.join(run_dir, run["dataset"]["file"]))
holdout = _read_jsonl(os.path.join(run_dir, "holdout.jsonl"))
general = _read_jsonl(os.path.join(run_dir, "generalization.jsonl"))
jobs = ([("backtest", i, r) for i, r in enumerate(train)]
      + [("holdout",  i, r) for i, r in enumerate(holdout)]
      + [("generalization", i, r) for i, r in enumerate(general)])
```

每条 `eval_raw.jsonl` 记录新增 `"origin": {"file": "dataset.jsonl"|"holdout.jsonl"|"generalization.jsonl", "row": i}`（供 A7 精确回溯 gold 行）。

### A7. 聚合（`core/eval.py`）

- 抽出 `_score(rows, kind, ...) -> dict`，三块共用：`overall`（backtest）、`holdout`、`generalization`。
- `EvalReport.splits = {"train": n, "holdout": n, "generalization": n}`，`split_version = 1`。
- `MAX_MISCLASSIFIED` 60 → **200**（常量，不进 `ChecksSpec`，避免改指纹）。
- `gate` 判定**仍只看 backtest**（in-sample），并在 `EvalReport` 顶层附加 `holdout_gate: GateResult`，同样用 `task.checks` 阈值 —— 发布前看这个才有意义。

---

## 4. 阶段 B：数据工程（P1）

### B1. 错例回灌（新增 `core/build/mistakes.py`）

- `collect_mistakes(run, task, *, kinds=("holdout","generalization"), include_param=True) -> list[dict]`
  - 读 `eval_raw.jsonl`；不匹配定义：`pred.name != gt.name`，或 `gt.arguments` 非空且 `arguments_key` 不等。
  - 只取 `origin.file != "dataset.jsonl"` 的错例（backtest 的错例本来就在训练集里，回灌无意义，直接跳过并计数）。
  - 用 `origin` 从 run 目录对应文件取回 gold 行。
- `requeue_mistakes(task, run, **kw) -> dict`：`review.add_candidates(task, rows, source="eval", skip_texts=<dataset+holdout 文本>)`，返回 `{added, skippedBacktest, skippedDup, kinds}`。
- 审核项 `note` 写 `"{kind}: 应为 {gt} / 实际 {pred}"`（该字段此前闲置，本次在 UI 展示）。

API：`POST /api/runs/{run_id}/mistakes/requeue` → `{added, skipped_backtest, skipped_dup}`；run 必须 `done`。

### B2. tools schema 推导（新增 `core/schema.py`，不写回）

- `derive_schema(tools, rows) -> dict[str, dict]`：对每个工具，从数据里出现过的 `arguments` 统计：
  - `properties[key].type` 取观测值类型的多数（`string|number|boolean|object|array`），冲突时保留 `types` 列表；
  - `required` = 出现率 ≥ 0.9 的键；
  - `enum_candidates` = 不同取值 ≤ 8 且样本 ≥ 3 的短字符串（**仅建议**，不写成 `enum`）。
- `describe(derived) -> str`：生成可复制的 JSON Schema 片段（markdown code block）。
- API：`GET /api/tasks/{task_id}/schema` → `{tools: [{name, hasParameters, samples, schema, conflicts}], summary}`。
- 体检：新增 `core/check/checks/schema.py::check_schema`，**只 warn 不 block**：
  - 有参数样本但工具无 `parameters`；
  - 同键类型冲突（如 `path` 既有 str 又有 number）；
  - 数据里出现但 catalog `params:` 未声明的键。
  注册进 `core/check/runner.py:21-27` 的 `CHECKS`。
- UI：`TaskDetailPage` 新增「工具契约」tab（只读）：每工具一行（名称 / 是否有 schema / 参数键 / 推导类型 / 冲突），右侧「复制 JSON」按钮。顶部提示「仅推导，不回写 tools.json」。

### B3. 审核队列可编辑（`web/src/pages/TaskDetailPage.tsx` 的 `ReviewTab`，562-690 行）

- 数据：`GET /tasks/{id}/review?status=&intent=&limit=1000`；顶部下拉增加「按意图筛选」（来源：`task.tools` 的 name 列表）。
- 行内编辑（`e`）：说法文本框 + 参数 JSON 文本框 + 意图下拉 + 来源 note；保存 → `POST review {edits:[{id, text, intent, arguments}]}`。
- 键盘：容器 `tabIndex={0}`，`j/k` 上下行、`a` 接受、`r` 拒绝、`e` 编辑、`s` 保存、`Esc` 取消、`Shift+A` 接受当前筛选全部。
- 批量：「接受全部筛选结果」（`status=pending` + 当前 intent），一次提交全部 id。
- 后端小改：`core/build/review.apply_decisions()` 的 edits 分支把字符串形式的 `arguments` 先 `json.loads`；接收后调用 `split.remove_from_holdout(task, accepted_texts)` 与（若存在）从 `generalization.jsonl` 删除同文本，返回值增加 `holdout_removed`，避免 holdout/泛化集被训练数据污染。

### B4. 训练超参表单（`TaskDetailPage.tsx` train tab，约 505-560 行）

- 表单：`epochs / batch_size / learning_rate / lora_rank / dtype / seed / accumulation_steps / max_seq_len`。
- 预设：`冒烟`（`epochs=3, batch_size=4, max_seq_len=health.suggested_max_seq_len`）、`标准`（`epochs=30, batch_size=8`）、`自定义`。
- 上次使用值存 `localStorage["mms.hyperparams"]`。
- 提交仍走 `POST /runs`，`hyperparams` 传完整对象；后端 `HyperParams.model_validate` 已能做边界校验（越界返回 400 `RUN_FAILED`）。

---

## 5. 阶段 C：推理与对比（P1）

### C1. 模型加载抽取（新增 `core/engines/minimind_model.py`）

把 `minimind_eval_runner.py:98-124` 的「base → apply_lora → 载入 lora.pth → eval」抽成 `load_lora_model(run, mods) -> (model, tokenizer, device)`，eval runner 与 infer runner 共用（纯搬运，不改行为）。

### C2. Playground（新增 `core/engines/infer_runner.py`）

- CLI：`python -m core.engines.infer_runner --run-dir <dir> --prompt "..." [--max-new-tokens 96] [--temperature 0.0]`
- 分支：`run["engine"]["name"] == "minimind"` 用 `load_lora_model`；`hf_peft` 用 `AutoModelForCausalLM + PeftModel`（照 `hf_peft_runner.py:280-289`）。
- 渲染统一走 `TokenizerAdapter.render_for_generation`（tools 从 `run` 对应 task 的 `tools.json` 或 `generalization` 行取），`temperature <= 0` 时 `do_sample=False`（复现性优先）。
- 输出一行 JSON：`{"t":"result","text":...,"pred":{...}|null,"parsed":bool,"elapsed_s":..,"peak_vram_mb":..}`；失败输出 `{"t":"error","code","message"}`。
- 服务侧 `core/services.py::infer(run, task, prompt, config, params) -> dict`：拼 argv + `ProcessRunner.run(timeout=config.infer_timeout_s)`，`error/None` 归类为 `{ok:false}`。
- API：`POST /api/runs/{run_id}/infer` body `{prompt, maxNewTokens?, temperature?}`；`run.status != "done"` → 409 `RUN_NOT_DONE`；`jobs.active()` 非空 → 409 `GPU_BUSY`（避免抢显存）；超时 → 504 `INFER_TIMEOUT`。
- UI：`RunDetailPage` 新增「试一试」tab：文本框 + 参数 + 结果区（原始输出 + 解析出的 tool_call）；提示「每次冷启动约 5–15s」。

### C3. Run 对比（新增 `core/compare.py`）

- `compare(a: RunSpec, b: RunSpec, task) -> dict`：
  - `overall` 三项指标 + 差值；
  - `per_intent` 并集表（a/b/Δ，缺样本记 `null`）；
  - `confusion` 各取 top10 + 只在一边出现的组合；
  - `env` 差异标记：`dataset.sha256`、`base.sha256`、`hyperparams`、`task` 契约 sha（用 `tasks.contract_hash`）；
  - `splits` / `holdout` / `generalization` 对比。
- API：`GET /api/runs/compare?a=&b=`。**路由顺序**：必须注册在 `@router.get("/runs/{run_id}")` 之前（`server/routes/runs.py:44`），否则 `compare` 会被当成 run_id。
- UI：新页面 `/runs/compare?a=&b=`（`ComparePage.tsx`），两个下拉 + 差异表格；`RunsPage` 增加「勾选两条 → 对比」入口（最多两条）。
- CLI：`compare --a --b`。

---

## 6. 阶段 D：平台化（P2）

### D1. 真排队（`server/jobs.py` + `core/services.py` + `core/runs.py`）

- `JobManager` 新增 `_queue: list[str]`（顺序即位置），状态真相仍是 `run.yaml` 的 `queued`。
- `submit()`：不再因 `active()` 抛 `RunConflict`。`create_run(...)` 增加 `queue_ok: bool = True` 参数，跳过 `runs.active_run()` 检查；新建的 run 状态即 `queued`。
- 新配置 `max_queue`（`core/config.py` DEFAULTS + `StudioConfig`，默认 8）；超限 → 429 `QUEUE_FULL`。
- `_pump()`：在 `submit()` 之后与每个 `work()` 的 `finally` 中调用；若当前无执行中的 pipeline 且队列非空 → `pop(0)` 并 `_start(...)`。`_start` 前把状态从 `queued` 推进到 `preparing`（`LEGAL_TRANSITIONS` 已允许 `queued → preparing`）。
- `cancel(run_id)`：若该 run 处于 `queued` 且不在执行 → `runs.set_status(spec, "cancelled")` 并从队列移除（`queued → cancelled` 已合法）；否则走原杀进程逻辑。
- `recover()`：**`queued` 不再标 failed**，而是重新入队（按 `created_at` 升序）；`preparing/training/evaluating` 仍标 `failed(INTERRUPTED)`。
- `Index.active()` 当前把 `queued` 也算作 active（`server/db.py:142-151`）→ `/api/system.activeRun` 改用 `jobs.active()`（内存中的执行者），新增 `queued` 列表来自 `index.query(status="queued")`。
- `/api/runs` 响应增加 `queue: [{runId, position, taskId}]`；`POST /api/runs` 返回 `{runId, queued: true, position}`，前端不再出现 `RUN_CONFLICT` 分支（保留兜底）。
- UI：`RunsPage` 顶部一条「排队中（N）」胶囊；`Sidebar` 在活跃 run 下方显示 `排队 N`；`RunDetailPage` 对 `queued` 状态显示「排队第 N 位」+「取消排队」。

### D2. 导出/发布作业落盘 + 可取消 + 历史

- 新增 `core/publish/jobs.py`：`HOME/exports/jobs.json` 读写（原子替换），记录 `{jobId, kind:"export"|"publish", runId, formats|target/repo, state, startedAt, endedAt, files, url, error}`；`list_jobs(run_id=None)`、`get_job(id)`、`upsert_job(record)`。
- `server/routes/exports.py`：`PUBLISH_JOBS` 字典删除，改走 `jobs` 模块；导出作业也登记（`kind="export"`，`jobId=f"exp-{run_id}-{ts}"`）。
- 取消：模块级 `_RUNNERS: dict[str, ProcessRunner]`；`POST /api/publish/{job_id}/cancel` → 有 runner 则 `runner.cancel()`；发布任务用 `should_stop=lambda: job["state"]=="cancelled"` 在文件之间中断（`core/publish/huggingface.py` / `modelscope.py` 增加 `should_stop` 参数，每轮循环检查，命中即抛 `RuntimeError("已取消")` 并把 state 记为 `cancelled`）。
- `GET /api/publish` 返回最近 100 条（含 export 与 publish），支持 `?runId=` 过滤。
- UI：`PublishPage` 增加「作业」区块（状态、目标、时间、URL、错误、取消按钮），刷新后可看到历史（重启不丢）。

### D3. 转原生移入子进程

- 新增 `core/engines/convert/native_runner.py`：`--source --target --hidden-size --layers --use-moe`，调 `hf_to_native.convert()` 并打印一行 JSON。
- `server/routes/models.py:111` 改为 `ProcessRunner().run([...])`（timeout 900s），`returncode != 0` → 500 `CONVERT_FAILED` + stderr 尾部；删除顶部 `convert_hf_to_native` 导入与未使用的 `_JOBS`。

### D4. manifest 绝对路径正则

- `core/publish/manifest.py:14` 改为：
  ```python
  ABS_PATH_RE = re.compile(
      r"(?<![\w])(?:[A-Za-z]:[\\/]|\\\\[A-Za-z0-9_.\-]+\\|/(?:home|Users|root|mnt|opt|srv|var|tmp)/)"
  )
  ```
- 单测覆盖：`C:/Users/x` ✅、`D:\llm\minimind` ✅、`\\server\share` ✅、`https://huggingface.co` ❌、`a/b` ❌。

### D5. adhoc 目录 GC

- 新增 `core/maintenance.py::gc_adhoc(max_age_days=7) -> dict`：删除 `tasks/adhoc-*`（无同名 `.yaml` 且 mtime 早于阈值、且不被任何 run 引用）目录，返回 `{removed, bytes}`。
- `server/app.py` 的 `lifespan()` 启动时调用一次（忽略异常，只记日志）；`POST /api/maintenance/gc` 手动触发；`SettingsPage` 增加「清理临时数据」按钮与结果提示。

---

## 7. 阶段 E：工程化与清理

### E1. git + CI

- `git init`，`.gitignore` 追加 `.plan/`（其余条目已齐全）。
- 新增 `.github/workflows/ci.yml`：
  - job `test`：`ubuntu-latest`、Python 3.12、`pip install -e ".[test]"`、`python -m pytest -q`。
  - job `web`：`actions/setup-node@v4`（Node 22）、`cd web && npm install && npm run build`（仓库无 `package-lock.json`，因此用 `npm install`，不用 `npm ci`）。
- 首次提交消息：`chore: baseline`（是否 commit 由用户执行，本计划只负责初始化与文件就位）。

### E2. CLI 补齐（`core/cli.py`）

- `export --run <run_id> --formats lora,merged [--wait]`：`core.engines.convert.export.run_export()`；`--wait` 时实时打印事件。
- `infer --run <run_id> --prompt "..." [--max-new-tokens] [--temperature]`：走 `core.services.infer()`。
- `compare --a <run> --b <run> [--json]`：文本表格 + `--json` 原样输出。
- `run` 子命令移除 `--num-workers`（见 E3）。

### E3. 死配置清理

| 字段 | 处理 |
|---|---|
| `ChatSpec.tool_call_format` | **删除**（`core/spec.py:89`）；`TaskSpec` 默认忽略多余字段，旧 yaml 仍可加载 |
| `DatasetRef.targets_min/targets_max` | **删除**（`core/spec.py:226-227`）；用 `holdout_rows/generalization_rows` 取代 |
| `HyperParams.num_workers` | **删除**（`core/spec.py:191`）与 CLI 的 `--num-workers`（`core/cli.py:146,275`） |
| `RunSpec.resumed_from` | **删除**（`core/spec.py:260`，从未被赋值） |

**副作用（必须在 PR 说明中写明）**：`tool_call_format` 在 `task_contract()` 的 `chat` 字典里（`core/fingerprints.py:33`），删除后所有任务的 run 指纹变化一次 —— 历史 run 保留有效，但新提交不会命中旧 run 的幂等复用，会新建一条 run。

### E4. 接通 `TokenizerAdapter.set_chat_template`（替换死配置的价值）

- `core/services.py::tokenizer_for()` 与 `server/routes/tasks.py::_tokenizer()`：当 `task.chat.template` 既不是 `""` 也不是 `"auto"` 时，用 `task.resolve_file(template)` 读模板文本并 `adapter.set_chat_template(text)`；文件缺失 → 明确报错（`FileNotFoundError`）。
- 让 `chat.template` 从「声明但无用」变成「显式 chat template 覆盖」，与 `ChatSpec` 的 docstring 一致。

### E5. `minimind_repo` 默认值去硬编码

- `core/config.py`：新增 `default_repo() -> str`，按序探测：`MINIMIND_STUDIO_REPO` 环境变量 → `D:/llm/minimind` → `~/minimind` → 仓库同级 `../minimind`；都不存在时仍返回 `D:/llm/minimind`（保持旧行为可读）。
- 仅影响**首次生成** `config.yaml`（已有配置的用户不受影响）。

### E6. README 最小增量

- 「CLI（不启服务也能用）」补 `export / infer / compare` 三行示例；
- 「评测三指标」补一句 `train / holdout / generalization` 三段式与 `holdout_gate`。

---

## 8. 阶段 F：可变长 padding（最高风险，最后做）

- `HyperParams` 新增 `pad_strategy: Literal["fixed","bucket"] = "fixed"`（默认固定长度，行为不变；该字段进指纹，切换即新 run）。
- `core/engines/minimind_runner.py`：`bucket` 时不再实例化上游 `SFTDataset`，改为：
  1. 用 `TokenizerAdapter`（`core/tokens.py`，已逐字复刻上游 `create_chat_prompt` + `generate_labels`）预先把全量样本编码成 `(input_ids, labels)` 列表，缓存到内存；
  2. 每个 batch 按长度排序后 pad 到 **batch 内最大长度**（labels 用 `-100` 填充）；
  3. 训练循环其余逻辑（LoRA 应用、lr 调度、AMP、clip、日志、resume）完全复用现有代码路径。
- 验收标准：同一数据集、同一 seed、`fixed` 与 `bucket` 各跑 3 epoch，`loss` 曲线趋势一致（末值差 < 0.05），`peak_vram_mb` 下降 ≥ 10%，且 `TokenizerAdapter.label_span` 与上游 `SFTDataset.generate_labels` 在 20 条样本上逐 token 相等（该对比测试在无 torch 环境自动 skip）。
- 回滚：`pad_strategy` 默认 `fixed`，发现问题只需删该分支，不影响其他功能。

---

## 9. 数据迁移与兼容

| 场景 | 行为 |
|---|---|
| 旧 `eval.json`（无 `holdout`/`splits`） | `split_version=0`，前端显示「该 run 由旧版本评测，未做 holdout（如需请重训）」 |
| 旧 `run.yaml`（含 `resumed_from` / `targets_min`） | pydantic 忽略多余字段，正常加载 |
| 旧 `task.yaml`（含 `tool_call_format`） | 忽略；保存时自动丢弃该键 |
| 旧 run 目录没有 `holdout.jsonl` | 评测 jobs 里 holdout 为空 → `holdout.total=0`，不报错 |
| 数据集太小（每意图 < 4 条） | `split_rows` 不切出 holdout；`holdout.total=0` 且 `split_version=1`，UI 显示「数据集太小，未切出 holdout」 |
| 审核接收了与 holdout/泛化集同文本的样本 | 从 `holdout.jsonl` / `generalization.jsonl` 删除该文本，API 返回 `holdout_removed`，避免指标污染 |
| 无 LLM 端点 | `generalization` 只用离线模板；`shortfall` 写进 `build.json` 并在 UI 提示 |
| 队列里已有 run 时重启服务 | `recover()` 把它们重新入队，不标 failed |
| 已有 `index.sqlite` | 无 schema 变更；`prune()` 行为不变 |

---

## 10. 测试清单（新增/修改）

新增：
- `tests/test_split.py`：确定性、分层比例、`min_train_per_intent` 保护、holdout 与 train 无交集。
- `tests/test_generalize.py`：与 `dataset ∪ holdout` 无交集；`shortfall` 计算；同 seed 幂等。
- `tests/test_eval_splits.py`：`aggregate()` 对三段分别计算；`holdout_gate`；旧报告（`split_version=0`）反序列化不报错。
- `tests/test_mistakes.py`：只回灌 holdout/generalization 错例；不重复入队；`note` 内容正确。
- `tests/test_schema.py`：类型推断、required 阈值、类型冲突检测、`check_schema` 只 warn。
- `tests/test_compare.py`：并集 per_intent、缺失侧为 null、环境差异标记。
- `tests/test_queue.py`：入队/出队顺序、`max_queue` 429、`recover()` 保留 `queued`、`queued → cancelled`。
- `tests/test_manifest_paths.py`：正则正/反例（含 `https://` 不误报）。
- `tests/test_publish_jobs.py`：`jobs.json` 落盘/读回/状态更新。
- `tests/test_infer_argv.py`：`infer()` 只拼命令（不执行），覆盖 minimind / hf_peft 两条分支。

修改：
- `tests/test_publish.py`：`test_verify_flags_absolute_paths` 补正斜杠用例。
- `tests/test_build.py`：模板构建结果包含 `holdout_rows`；`test_template_roundtrip_is_idempotent` 仍成立（切分确定性）。
- `tests/test_runtime.py`：删除对 `num_workers` 的隐含依赖（如有）。

---

## 11. 验证步骤

前置（控制台为 gbk）：

```
set PYTHONIOENCODING=utf-8
set MINIMIND_STUDIO_HOME=D:\llm\minimind-studio\.devhome
```

1. `python -X utf8 -m pytest -q` → 全绿（原 42 + 新增 ≈ 20）。
2. `cd web && set npm_config_proxy= && set npm_config_https_proxy= && npm run build` → `tsc -b` 无错。
3. `python -X utf8 -m server.app --check` → EXIT=0。
4. 新增 `tools/verify_s6.py`（API 级，无 GPU 时可跳过评测相关断言）：
   - 建任务 → `POST /tasks/{id}/build` → 断言 `dataset.jsonl` + `holdout.jsonl` + `generalization.jsonl` 三者互不重叠；
   - `GET /tasks/{id}/schema` 返回 51 个工具、其中 schema 推导出 `path/command` 等键；
   - `POST /runs` 连续两次 → 第二次返回 `queued:true, position:1`（不再 409）；
   - `POST /publish/{job_id}/cancel` 对不存在的 job → 404；`GET /publish` 重启后仍有记录；
   - `GET /runs/compare?a=&b=` 返回并集表（用两条 done run）。
5. 真实训练一次（`epochs=3`）确认：`run.yaml` 有 `holdout_rows`、`eval.json` 有 `holdout`/`splits`/`split_version=1`、`eval_raw.jsonl` 每条有 `origin`。
6. Playground：`python -X utf8 -m core.cli infer --run <id> --prompt "帮我看一下 README.md"` → 输出可解析的 tool_call。
7. 回归：`python -X utf8 tools/verify_s1.py`、`verify_s3_api.py`、`verify_e2e.py` 全绿；`verify_s5_golden.py` 的 `problems=[]` 仍成立。
8. 上游洁净性：`git -C D:\llm\minimind status --porcelain` 与改动前一致（零新增）。

---

## 12. 风险与回滚

| 风险 | 缓解 |
|---|---|
| 切分改变 `dataset.jsonl` → 与历史 run 不可比 | 先跑一次 3 epoch 基线；`holdout_ratio` 可设 0 关闭 |
| 泛化集模板扩量仍可能不足 | 明确写入 `shortfall`；LLM 作为可选补充；绝不复制训练文本 |
| 排队下 `queued` 被误判为活跃 | `/api/system.activeRun` 改内存态；`Index.active()` 不再用于展示 |
| 导出取消后残留半成品文件 | `status.json` 记 `cancelled` + `manifest` 校验会因缺文件失败，发布前拦截 |
| `bucket` padding 影响训练数值 | 默认 `fixed`；单独验收（A/F 阶段最后做） |
| 指纹变化导致一次重训 | 只在 E3 删除 `tool_call_format` 时发生，PR 中明示 |

---

## 13. 交付顺序（每步可独立验收）

1. **A**（split + generalization + 三段评测）→ 跑 `verify_s1.py` + 一次 3 epoch 训练。
2. **B**（mistakes + schema + 审核编辑 + 超参表单）→ `verify_s6.py` 前 3 条。
3. **C**（infer + compare + CLI 三命令）→ 手动 infer / compare 验证。
4. **D**（排队 + 作业落盘/取消 + native 子进程 + 正则 + GC）→ 队列与作业历史重启验证。
5. **E**（git + CI + 死配置 + template 接线 + README）→ CI 首次绿色。
6. **F**（可选 bucket padding）→ 单独对比验收，失败即回滚默认值。

不改动：`D:\llm\minimind` 与 `D:\llm\models\minimind-3`（只读）；已有 run 目录不做原地改写（除非用户手动重跑评测）。
