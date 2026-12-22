"""本地模型库：登记、校验、删除底座。

一张 ``models/index.json`` 记录所有底座；权重可以在 HOME 内，也可以用 ``linked`` 指向
任意外部目录（例如 ``~/models/minimind-3``），不复制 122 MB 的权重。
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from . import paths
from .spec import BaseRef, now_iso, sha256_file

ModelFormat = Literal["transformers", "minimind_pth", "gguf"]

_QUANT_RE = None


def detect_quant(name: str) -> str | None:
    """从 GGUF 文件名推断量化类型（如 Q8_0 / Q4_K_M / F16 / BF16）。"""
    import re

    global _QUANT_RE
    if _QUANT_RE is None:
        _QUANT_RE = re.compile(
            r"(?:^|[._-])((?:IQ[1-4]_(?:XXS|XS|S|M|NL))|(?:Q[2-8]_(?:K(?:_[SML])?|[01]))|BF16|F16|F32)(?:[._-]|$)",
            re.IGNORECASE,
        )
    match = _QUANT_RE.search(name)
    return match.group(1).upper() if match else None


def infer_kind(fmt: str) -> str:
    """对外统一的模型类别：base_hf / gguf / minimind_pth。"""
    if fmt == "gguf":
        return "gguf"
    if fmt == "minimind_pth":
        return "minimind_pth"
    return "base_hf"


def index_file() -> Path:
    return paths.models_dir() / "index.json"


@dataclass
class ModelEntry:
    id: str
    name: str
    path: str
    source: str
    repo: str
    revision: str = "main"
    format: ModelFormat = "transformers"
    sha256: str | None = None
    bytes: int = 0
    hidden_size: int | None = None
    num_hidden_layers: int | None = None
    use_moe: bool = False
    params_m: float | None = None
    tokenizer_path: str | None = None
    linked: bool = False
    created_at: str = field(default_factory=now_iso)
    note: str = ""
    kind: str | None = None
    quant: str | None = None

    def resolved(self) -> Path:
        return paths.expand_home(self.path)

    def exists(self) -> bool:
        return self.resolved().exists()

    def to_base_ref(self) -> BaseRef:
        return BaseRef(
            name=self.name,
            path=self.path,
            sha256=self.sha256,
            format=self.format,
            hidden_size=self.hidden_size,
            num_hidden_layers=self.num_hidden_layers,
            use_moe=self.use_moe,
            tokenizer_path=self.tokenizer_path,
            params_m=self.params_m,
        )


def _load_index() -> list[ModelEntry]:
    path = index_file()
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return [ModelEntry(**item) for item in data.get("models", [])]


def _save_index(entries: list[ModelEntry]) -> None:
    path = index_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema": "minimind-studio.models/1", "models": [asdict(e) for e in entries]}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def weights_files(folder: Path) -> list[Path]:
    if folder.is_file():
        return [folder]
    patterns = ("model.safetensors", "*.safetensors", "*.pth", "*.bin")
    found: list[Path] = []
    for pattern in patterns:
        found = sorted(folder.glob(pattern))
        if found:
            break
    return found


def hash_weights(folder: Path) -> tuple[str | None, int]:
    files = weights_files(folder)
    if not files:
        return None, 0
    total = 0
    for f in files:
        total += f.stat().st_size
    if len(files) == 1:
        return sha256_file(files[0]), total
    import hashlib

    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode())
        h.update(sha256_file(f).encode())
    return h.hexdigest(), total


def detect_config(folder: Path) -> dict:
    info: dict = {}
    if folder.is_dir() and (folder / "config.json").exists():
        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        info["hidden_size"] = cfg.get("hidden_size")
        info["num_hidden_layers"] = cfg.get("num_hidden_layers")
        info["use_moe"] = bool(cfg.get("use_moe") or cfg.get("num_experts"))
        info["vocab_size"] = cfg.get("vocab_size")
    if folder.is_dir() and (folder / "tokenizer.json").exists():
        info["tokenizer_path"] = str(folder)
    return info


def add_local(
    path: str | Path,
    name: str | None = None,
    *,
    linked: bool = True,
    source: str = "local",
    repo: str | None = None,
    revision: str = "main",
) -> ModelEntry:
    folder = paths.expand_home(path)
    if not folder.exists():
        raise FileNotFoundError(f"路径不存在: {folder}")
    if folder.is_file() and folder.suffix.lower() == ".gguf":
        fmt: ModelFormat = "gguf"
    elif folder.is_file() and folder.suffix == ".pth":
        fmt = "minimind_pth"
    else:
        fmt = "transformers"
    if fmt == "transformers" and not weights_files(folder):
        raise ValueError(f"{folder} 里没有 safetensors / pth 权重")
    info = detect_config(folder)
    sha, size = hash_weights(folder)
    name = name or folder.name
    repo = repo or name
    quant = detect_quant(folder.name) if fmt == "gguf" else None
    entry = ModelEntry(
        id=f"{source}/{repo}@{revision}",
        name=name,
        path=paths.rel_to_home(folder) if linked else str(folder),
        source=source,
        repo=repo,
        revision=revision,
        format=fmt,
        sha256=sha,
        bytes=size,
        hidden_size=info.get("hidden_size"),
        num_hidden_layers=info.get("num_hidden_layers"),
        use_moe=info.get("use_moe", False),
        tokenizer_path=info.get("tokenizer_path") or (str(folder) if fmt == "transformers" else None),
        linked=linked,
        kind=infer_kind(fmt),
        quant=quant,
    )
    entries = [e for e in _load_index() if e.id != entry.id]
    entries.append(entry)
    _save_index(entries)
    return entry


def list_models() -> list[ModelEntry]:
    entries = _load_index()
    entries.sort(key=lambda e: (not e.exists(), e.name.lower()))
    return entries


def get(model_id: str) -> ModelEntry:
    for entry in _load_index():
        if entry.id == model_id:
            return entry
    raise KeyError(f"模型不存在: {model_id}")


def update_entry(entry: ModelEntry) -> None:
    entries = _load_index()
    for idx, item in enumerate(entries):
        if item.id == entry.id:
            entries[idx] = entry
            break
    else:
        entries.append(entry)
    _save_index(entries)


def refresh(model_id: str) -> ModelEntry:
    entry = get(model_id)
    folder = entry.resolved()
    if not folder.exists():
        return entry
    sha, size = hash_weights(folder)
    entry.sha256, entry.bytes = sha, size
    entry.__dict__.update(detect_config(folder))
    update_entry(entry)
    return entry


def references(model_id: str) -> list[str]:
    """返回引用了该底座的 run_id 列表。"""
    from .runs import list_runs

    refs = []
    for spec in list_runs():
        if (
            spec.base.sha256 and spec.base.sha256 == get(model_id).sha256
        ) or spec.base.name == get(model_id).name:
            refs.append(spec.run_id)
    return refs


def delete(model_id: str, *, force: bool = False) -> dict:
    entry = get(model_id)
    used = references(model_id)
    if used and not force:
        raise PermissionError(f"该底座仍被 {len(used)} 个 run 引用: {used[:3]}")
    entries = [e for e in _load_index() if e.id != model_id]
    _save_index(entries)
    removed_bytes = 0
    if not entry.linked and entry.resolved().exists():
        target = entry.resolved()
        if target.is_file():
            removed_bytes = target.stat().st_size
            target.unlink(missing_ok=True)
        else:
            removed_bytes = sum(f.stat().st_size for f in target.rglob("*") if f.is_file())
            shutil.rmtree(target, ignore_errors=True)
    return {"id": model_id, "removedBytes": removed_bytes}


def download(src: str, repo: str, revision: str = "main") -> ModelEntry:
    """从 HuggingFace / ModelScope 下载到 HOME/models 下。"""
    target = paths.model_dir(src, repo, revision)
    target.mkdir(parents=True, exist_ok=True)
    if src == "hf":
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=repo,
            revision=revision,
            local_dir=str(target),
            local_dir_use_symlinks=False,
            ignore_patterns=["*.git*", "*.md"],
        )
    elif src == "modelscope":
        from modelscope import snapshot_download as ms_download

        ms_download(repo, revision=revision, local_dir=str(target))
    else:
        raise ValueError(f"不支持的下载源: {src}")
    return add_local(target, name=repo.split("/")[-1], linked=False, source=src, repo=repo, revision=revision)


def ensure_minimind_base(config) -> ModelEntry | None:
    """把 ``config.minimind_repo/model`` 作为默认 tokenizer 来源登记（若还没登记）。"""
    entry_id = "minimind/minimind-tokenizer@main"
    for entry in _load_index():
        if entry.id == entry_id:
            return entry
    model_dir = config.minimind_model_dir
    if not (model_dir / "tokenizer.json").exists():
        return None
    info = detect_config(model_dir)
    entry = ModelEntry(
        id=entry_id,
        name="minimind tokenizer",
        path=paths.rel_to_home(model_dir),
        source="minimind",
        repo="minimind",
        revision="main",
        format="transformers",
        hidden_size=info.get("hidden_size"),
        num_hidden_layers=info.get("num_hidden_layers"),
        tokenizer_path=str(model_dir),
        linked=True,
        note="仅 tokenizer；训练底座请用 .pth",
    )
    entries = _load_index()
    entries.append(entry)
    _save_index(entries)
    return entry
