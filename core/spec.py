"""任务与运行的数据模型（pydantic v2）以及任务目录的文件解析。

``TaskSpec`` 是 ``tasks/<id>.yaml`` 的映射；``RunSpec`` 是 ``runs/<id>/run.yaml`` 的映射。
两者都是「唯一配置真相」，服务端与 CLI 共用同一套校验。

旧 yaml 里已经删掉的字段（``tool_call_format`` / ``targets_min`` / ``num_workers`` /
``resumed_from``）会被 pydantic 直接忽略，不需要迁移脚本。
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from . import paths

TaskKind = Literal["tool_call_router", "sft_chat", "classification"]
GenMode = Literal["template", "llm", "both"]
CheckLevel = Literal["pass", "warn", "block"]
RunStatus = Literal[
    "queued", "preparing", "training", "evaluating", "done", "failed", "cancelled"
]


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def dump_yaml(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(
        data, allow_unicode=True, sort_keys=False, default_flow_style=False, width=120
    )
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    try:
        tmp.replace(path)
    except OSError:
        # Windows 上覆盖已被其它进程打开的文件会 WinError 5；原子性换不掉时
        # 退化为直接写入，总比「配置写不进去、链路假性不可用」好。
        path.write_text(text, encoding="utf-8")
        tmp.unlink(missing_ok=True)


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# 任务
# --------------------------------------------------------------------------- #
class LLMConfig(BaseModel):
    endpoint: str = "http://127.0.0.1:1234/v1"
    # auto = 从 /v1/models 自动挑一个可用模型，不再假设本机一定装了 qwen3-8b
    model: str = "auto"
    api_key_env: str | None = "MINIMIND_STUDIO_LLM_KEY"
    max_concurrency: int = 4
    samples_per_call: int = 20
    timeout_s: float = 120.0
    retries: int = 2


class GenerationSpec(BaseModel):
    mode: GenMode = "template"
    variants_per_intent: int = 12
    param_samples_per_intent: int = 8
    unknown_min: int = 10
    # 0 = 不切 holdout（旧行为）；数据集太小时 split 会自动跳过
    holdout_ratio: float = Field(0.1, ge=0.0, le=0.5)
    # 0 = 不生成泛化集
    generalization_per_intent: int = Field(4, ge=0, le=50)
    llm: LLMConfig = Field(default_factory=LLMConfig)


class ChecksSpec(BaseModel):
    min_intent_accuracy: float = 0.90
    min_param_exact: float = 0.70
    max_parse_failure: float = 0.02
    min_per_intent_samples: int = 8
    max_length_ratio: float = 0.90


class ChatSpec(BaseModel):
    """``template`` 为 ``auto``（或空）时用底座自带 chat template，否则当显式覆盖。"""

    template: str = "auto"


class TaskSpec(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    id: str
    name: str = ""
    version: int = 1
    kind: TaskKind = "tool_call_router"
    base: str = "minimind-3"
    system_prompt_file: str = "system.txt"
    tools_file: str = "tools.json"
    catalog_file: str | None = "catalog.md"
    generation: GenerationSpec = Field(default_factory=GenerationSpec)
    checks: ChecksSpec = Field(default_factory=ChecksSpec)
    chat: ChatSpec = Field(default_factory=ChatSpec)

    @field_validator("id")
    @classmethod
    def _check_id(cls, v: str) -> str:
        return paths.safe_id(v, "task id")

    # -- 文件解析 ---------------------------------------------------------- #
    def dir(self) -> Path:
        return paths.task_dir(self.id)

    def resolve_file(self, name: str | None) -> Path | None:
        """任务目录优先，其次内置模板目录；找不到返回 None。"""
        if not name:
            return None
        candidate = Path(name)
        if candidate.is_absolute():
            return candidate if candidate.exists() else None
        for base in (self.dir(), paths.TEMPLATES_DIR / "tool-call-router"):
            p = base / candidate
            if p.exists():
                return p
        return None

    def read_text(self, name: str | None) -> str | None:
        p = self.resolve_file(name)
        return p.read_text(encoding="utf-8") if p else None

    def exists_system_prompt(self) -> bool:
        return self.resolve_file(self.system_prompt_file) is not None

    def exists_tools(self) -> bool:
        return self.resolve_file(self.tools_file) is not None

    def system_prompt(self) -> str:
        text = self.read_text(self.system_prompt_file)
        if text is None:
            raise FileNotFoundError(f"缺少 system prompt 文件: {self.system_prompt_file}")
        return text.strip()

    def tools(self) -> list[dict]:
        text = self.read_text(self.tools_file)
        if text is None:
            raise FileNotFoundError(f"缺少工具表: {self.tools_file}")
        data = json.loads(text)
        if not isinstance(data, list) or not data:
            raise ValueError("tools.json 必须是非空数组")
        for item in data:
            fn = item.get("function") if isinstance(item, dict) else None
            if not fn or not fn.get("name"):
                raise ValueError("tools.json 每项必须是 {type:function, function:{name,...}}")
        return data

    def catalog_text(self) -> str | None:
        return self.read_text(self.catalog_file)

    def tool_names(self) -> list[str]:
        return [t["function"]["name"] for t in self.tools()]

    def tools_sha256(self) -> str:
        return sha256_text(json.dumps(self.tools(), ensure_ascii=False, sort_keys=True))

    def chat_template_override(self) -> str | None:
        """``chat.template`` 指向任务目录里的 jinja 文件时返回其内容，否则 None。"""
        value = (self.chat.template or "").strip()
        if not value or value == "auto":
            return None
        path = self.resolve_file(value)
        if path is None:
            raise FileNotFoundError(f"chat template 不存在: {value}")
        return path.read_text(encoding="utf-8")

    def save(self) -> Path:
        target = paths.task_yaml(self.id)
        dump_yaml(self.model_dump(mode="json", exclude_none=False), target)
        return target

    @classmethod
    def load(cls, task_id: str) -> "TaskSpec":
        path = paths.task_yaml(task_id)
        if not path.exists():
            raise FileNotFoundError(f"任务不存在: {task_id}")
        return cls.model_validate(load_yaml(path))


# --------------------------------------------------------------------------- #
# 运行
# --------------------------------------------------------------------------- #
class HyperParams(BaseModel):
    epochs: int = Field(30, ge=1, le=200)
    batch_size: int = Field(8, ge=1, le=256)
    learning_rate: float = Field(1e-4, gt=0)
    max_seq_len: int = Field(2700, ge=64, le=32768)
    lora_rank: int = Field(16, ge=1, le=256)
    # HF/PEFT 引擎的 LoRA 细节此前写死在 runner 里、不进 HyperParams，
    # 因此不进指纹：改了 alpha / dropout / target_modules 也不会触发重训。
    # 0 是哨兵，表示「按引擎惯例取默认值」，真正落盘 / 进指纹前会经
    # effective_lora_alpha() 解析成生效值（见下）。各引擎惯例不同：
    # minimind 的上游 LoRA 不做 alpha 缩放，hf_peft 用 2 * rank。
    lora_alpha: int = Field(0, ge=0, le=1024)
    lora_dropout: float = Field(0.05, ge=0.0, le=1.0)
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
        ]
    )
    dtype: Literal["float16", "bfloat16"] = "float16"
    seed: int = 42
    # fixed = 每条样本都 pad 到 max_seq_len（上游 SFTDataset 的行为）；
    # bucket = 每个 batch 只 pad 到 batch 内最长，省显存与算力
    pad_strategy: Literal["fixed", "bucket"] = "fixed"
    accumulation_steps: int = Field(1, ge=1, le=32)
    grad_clip: float = 1.0
    log_interval: int = Field(1, ge=1, le=100)


# 各引擎对 ``lora_alpha`` 的语义不同，默认值也不同。
LORA_ALPHA_DEFAULTS: dict[str, str] = {
    # 上游 model/model_lora.py 的 LoRA.forward 是 B(A(x))，**完全不做 alpha/rank 缩放**，
    # 等价于标准 LoRA 的 alpha == rank；显式填别的值也不会改变行为。
    "minimind": "rank",
    # PEFT 社区惯例，也是 hf_peft_runner 里的旧回退逻辑。
    "hf_peft": "2*rank",
}


def effective_lora_alpha(engine: str, rank: int, alpha: int) -> int:
    """把哨兵 ``lora_alpha=0`` 解析成该引擎下真正生效的 alpha。

    为什么必须解析：manifest（run.yaml）是「这次训练到底用了什么」的唯一记录，
    写着 ``lora_alpha: 0`` 会让人以为缩放系数是 0（即适配器完全不生效），
    而 minimind 引擎根本不读这个字段。同时指纹里含 alpha，若不归一，
    同一份等价配置会因为填 0 还是填 rank 得到不同指纹，白白重训一遍。
    """
    if alpha > 0:
        return alpha
    mode = LORA_ALPHA_DEFAULTS.get(engine, "rank")
    return rank * 2 if mode == "2*rank" else rank


class EvalParams(BaseModel):
    # 评测默认贪心解码，与 Playground（temperature=0 / 96 tokens）一致：
    # 采样会让同一模型同一数据集两次评测得出不同分数，也无法复现线上表现。
    #
    # 注意：``temperature=0`` 只是「我要贪心」的声明，**不能**原样透传给
    # minimind 引擎的 generate——上游实现无条件 ``logits / temperature``，
    # 0 会除出 inf/nan，argmax 变成垃圾（详见 minimind_eval_runner._gen_kwargs）。
    temperature: float = 0.0
    top_p: float = 0.95
    top_k: int = 50
    max_new_tokens: int = 96
    seed: int = 42
    # 两阶段路由的第 2 阶段：按完整契约丢掉非法/错类型的可选参数再比对。
    # 进指纹——开启与否得到的是不同口径的 param_exact，不能与历史 run 直接比。
    contract_normalize: bool = False


class BaseRef(BaseModel):
    name: str
    path: str
    sha256: str | None = None
    format: Literal["minimind_pth", "transformers"] = "minimind_pth"
    hidden_size: int | None = None
    num_hidden_layers: int | None = None
    use_moe: bool = False
    tokenizer_path: str | None = None
    params_m: float | None = None

    def resolved_path(self) -> Path:
        return paths.expand_home(self.path)


class DatasetRef(BaseModel):
    file: str = "dataset.jsonl"
    sha256: str = ""
    rows: int = 0
    tokens_max: int = 0
    tokens_min: int = 0
    holdout_rows: int = 0
    generalization_rows: int = 0
    intents: dict[str, int] = Field(default_factory=dict)
    source: str = "template"


class EngineRef(BaseModel):
    name: str
    version: str = "0.1.0"


class EnvInfo(BaseModel):
    python: str = ""
    torch: str | None = None
    cuda: str | None = None
    gpu: str | None = None
    platform: str = ""


class RunSpec(BaseModel):
    run_id: str
    task_id: str
    status: RunStatus = "queued"
    fingerprint: str = ""
    created_at: str = Field(default_factory=now_iso)
    updated_at: str = Field(default_factory=now_iso)
    base: BaseRef
    engine: EngineRef
    dataset: DatasetRef = Field(default_factory=DatasetRef)
    hyperparams: HyperParams = Field(default_factory=HyperParams)
    eval: EvalParams = Field(default_factory=EvalParams)
    env: EnvInfo = Field(default_factory=EnvInfo)
    artifacts: list[str] = Field(default_factory=list)
    error: dict | None = None

    def dir(self) -> Path:
        return paths.run_dir(self.run_id)

    def save(self) -> Path:
        self.updated_at = now_iso()
        target = self.dir() / "run.yaml"
        dump_yaml(self.model_dump(mode="json"), target)
        return target

    @classmethod
    def load(cls, run_id: str) -> "RunSpec":
        path = paths.run_dir(run_id) / "run.yaml"
        if not path.exists():
            raise FileNotFoundError(f"run 不存在: {run_id}")
        return cls.model_validate(load_yaml(path))


# --------------------------------------------------------------------------- #
# 体检 / 评测报告
# --------------------------------------------------------------------------- #
class CheckResult(BaseModel):
    id: str
    level: CheckLevel
    message: str
    count: int | None = None
    detail: dict[str, Any] = Field(default_factory=dict)
    samples: list[dict] = Field(default_factory=list)
    fix: str | None = None


class HealthReport(BaseModel):
    verdict: CheckLevel = "pass"
    generated_at: str = Field(default_factory=now_iso)
    dataset_sha256: str = ""
    dataset_rows: int = 0
    max_seq_len: int = 0
    tokens_max: int = 0
    required_len: int = 0
    suggested_max_seq_len: int = 0
    checks: list[CheckResult] = Field(default_factory=list)

    def recompute_verdict(self) -> "HealthReport":
        levels = {c.level for c in self.checks}
        self.verdict = "block" if "block" in levels else "warn" if "warn" in levels else "pass"
        return self


class PerIntent(BaseModel):
    intent: str
    total: int = 0
    correct: int = 0
    accuracy: float = 0.0


class ConfusionRow(BaseModel):
    gt: str
    pred: str
    count: int


class Misclassified(BaseModel):
    text: str
    gt: str
    pred: str | None = None
    raw: str = ""


class Generalization(BaseModel):
    total: int = 0
    correct: int = 0
    accuracy: float = 0.0
    samples: list[Misclassified] = Field(default_factory=list)


class GateResult(BaseModel):
    passed: bool = False
    failed: list[str] = Field(default_factory=list)
    thresholds: dict[str, float] = Field(default_factory=dict)


class EvalReport(BaseModel):
    run_id: str = ""
    mode: str = "backtest+holdout+generalization"
    # 0 = 旧版本评测（回测用的是全部训练集，指标虚高，不能与新版对比）
    split_version: int = 0
    generated_at: str = Field(default_factory=now_iso)
    overall: dict[str, float] = Field(default_factory=dict)
    per_intent: list[PerIntent] = Field(default_factory=list)
    confusion: list[ConfusionRow] = Field(default_factory=list)
    misclassified: list[Misclassified] = Field(default_factory=list)
    holdout: Generalization = Field(default_factory=Generalization)
    generalization: Generalization = Field(default_factory=Generalization)
    splits: dict[str, int] = Field(default_factory=dict)
    # gate 只看回测（in-sample），仅用于「学没学会」，不能作为发布依据；
    # release_gate 才驱动发布：holdout + 泛化集必须都存在且达标。
    gate: GateResult = Field(default_factory=GateResult)
    holdout_gate: GateResult = Field(default_factory=GateResult)
    release_gate: GateResult = Field(default_factory=GateResult)
    evaluated_segments: list[str] = Field(default_factory=list)
    params: EvalParams = Field(default_factory=EvalParams)
