import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SYSTEM_PROMPT = "你是意图路由模型。只能返回一个工具调用。"
TOOLS = [
    {"type": "function", "function": {"name": "file_read", "description": "读取文件"}},
    {"type": "function", "function": {"name": "file_list", "description": "列出目录"}},
    {"type": "function", "function": {"name": "run_shell", "description": "执行命令"}},
    {"type": "function", "function": {"name": "unknown", "description": "不属于任何工具"}},
]


def make_row(text: str, name: str, arguments: dict | None = None, tools=None) -> dict:
    return {
        "conversations": [
            {"role": "system", "content": SYSTEM_PROMPT, "tools": tools if tools is not None else TOOLS},
            {"role": "user", "content": text},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": name, "arguments": arguments or {}}}],
            },
        ]
    }


def make_task(tmp_path: Path, **overrides):
    from core import tasks

    payload = {
        "id": "demo-router",
        "name": "demo",
        "kind": "tool_call_router",
        "base": "minimind-3",
        "files": {
            "system": SYSTEM_PROMPT,
            "tools": json.dumps(TOOLS, ensure_ascii=False),
            "catalog": CATALOG,
        },
    }
    payload.update(overrides)
    return tasks.create(payload)


CATALOG = """# 意图清单

## file_read
desc: 读取文件
params: path
examples:
- 读取 src/main.ts => {"path": "src/main.ts"}
- 看看 README.md => {"path": "README.md"}

## file_list
desc: 列出目录
params: path
examples:
- 列出 src 目录 => {"path": "src"}
- 当前目录有什么 => {}

## run_shell
desc: 执行命令
params: command
examples:
- 跑一下 git status => {"command": "git status"}
- 执行 npm install => {"command": "npm install"}

## unknown
desc: 不属于任何工具
examples:
- 今天天气怎么样 => {}
- 你叫什么名字 => {}
"""
