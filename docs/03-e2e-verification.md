# 端到端验收记录（真权重真训练）

环境：Windows 11 + RTX 4080 12GB，torch 2.6/cu126，Python 3.12。
底座 `minimind/out/full_sft_768.pth`（Qwen3 架构，8 层 / 768 hidden / 6400 词表），LoRA rank 16。
命令：

```bat
python tools\verify_pipeline.py --task-id ola-router-v2 --epochs 30 --batch-size 8
```

一条命令跑完「三段数据 → 训练 → 三段评测 → 导出 lora/merged → manifest 校验」，
耗时 1720s（训练 1233s / 评测 420s）。

---

## 1. 训练

| 项 | 值 |
|---|---|
| run | `20261114-1318-746c` |
| 数据 | train 725 / holdout 121 / generalization 204（build v3，三段交集 0） |
| 轮次 | 30 epoch，2730 step，0.45 s/step |
| 末轮 loss | 0.0927（最后几步在 0.008~0.027 之间抖动） |
| 显存峰值 | 10820 MB / 12281 MB（约 88%，`pad_strategy=bucket`） |

## 2. 三段评测（split_version=2，贪心解码）

| 段 | n | intent_accuracy | param_exact | parse_failure |
|---|---|---|---|---|
| 回测（训练集） | 725 | **0.9752** | 0.8827 | 0.0041 |
| 留出 | 121 | **0.7851** | 0.7200 | 0.0000 |
| 泛化 | 204 | **0.8382** | 0.2500 | 0.0098 |

`release_gate` 结论：**未通过**，`failed = [holdout:intent_accuracy, generalization:intent_accuracy,
generalization:param_exact]`（阈值 0.9 / 0.7 / 0.02）。`POST /publish` 会以 422 `RELEASE_GATE_BLOCKED` 拦住。

这正是门禁该做的事：回测 97.5% 与留出 78.5% 之间 19 个点的落差就是过拟合，
混在一起报会把「记住训练集」当成「学会了路由」。

### 2.1 泛化段参数准确率为什么这么低

拆开 68 条需抽参样本：

| 原因 | 占比 |
|---|---|
| 参数全空（模型没抽出槽位） | 42.6% |
| 值不对 | 20.6% |
| 键集合不同（把上一槽位的值重复塞进下一槽位，如 `offset: "a.ts"`） | 11.8% |
| 正确 | 25.0% |

其中「键集合不同」一类由可选的契约归一化吸收（`+1.5pp`）；「参数全空」是 64M 底座的能力上限。

**但更要紧的是数据集自己的 bug**：泛化集有 14/68 条（20.6%）的题面提示与标签互相矛盾
（题面写「（direction：up）」标签却是 down），模型照题面答反而被判错。根因是
`_arguments_for()` 按「第一个子串命中」取样例参数，而 catalog 里 `往下滚动页面`
正好是 `往下滚动页面（direction：main）` 的前缀。改为**最长匹配**并对矛盾样本一律丢弃后：

* 任务数据重建：泛化集矛盾 14 → 0 条；
* 同一份模型输出按修正后的标签重新计分：泛化 `param_exact` **0.25 → 0.3824**（+13.2pp）。

结论：这条 bug 让泛化参数指标系统性偏低约 13 个点，历史结论需按此折算。

## 3. 导出（四种格式全绿）

| 格式 | 产物 | 校验 |
|---|---|---|
| lora | `exports/lora/lora.pth`（794 KB） | — |
| merged | `exports/merged/`（7 文件 / 128.3 MB） | 词表回读等价 |
| gguf | `exports/gguf/model-f16.gguf`（128.09 MB） | 见下 |
| ollama | `Modelfile` + `README.txt` | 相对路径，manifest 0 问题 |

GGUF 元数据实测：`general.architecture=qwen3`、`tokenizer.ggml.model=gpt2`、
`tokenizer.ggml.pre=gpt-2`、6400 tokens 与 HF 逐 id 一致、`tokenizer.chat_template` 已内嵌。
自训练词表在 llama.cpp 的指纹表里查不到，靠 `tools/gguf_convert.py` 只替换「查表」这一步解决
（`NotImplementedError: BPE pre-tokenizer was not recognized` 不再出现）。

manifest 校验 11 个文件 0 问题；此前 ollama 的 `README.txt` 写了绝对路径，会被发布前校验拒绝，
已改为相对路径。

## 4. 遗留

* 留出/泛化意图准确率距 0.9 阈值还有 11~12 个点，靠数据量（当前 846 条）与底座能力，不是调参能补；
* 泛化集仍是模板前后缀变体，体检里 `eval.generalization` 会给 warn——它只能证明「换个语气还认得」，
  不能替代真实的说法多样性；接一个本地 LLM 端点走 `llm_synth` 才会质变（当前无可用 8B 权重，自动退回模板）；
* 参数全空率 42.6%（泛化）说明这个 64M 底座在长上下文 + 多槽位抽取上已到天花板，
  根治要换底座或上两阶段（第 1 阶段只选工具，第 2 阶段另跑抽取）。
