#!/usr/bin/env python3
"""Build legacy/data/sft_router_v4.jsonl for unified Ola PC + Mobile Butler fine-tuning.

Targeted improvements over v3 based on Windows RTX 4080 run (20261222-1516-0230):
1. Eliminates ALL remaining legacy empty `{}` rows on parameterized tools (fixes the
   26 OOS empty-arg mistakes on task_create, task_update, run_shell_powershell,
   browser_open, memory_search, codegraph_explore, file_glob, file_grep, etc.) and
   backfills rich parameterized examples for every long-tail tool.
2. Adds high-contrast `ask_user` safety-gate paraphrases specifically contrasting
   with `file_read` / `run_shell` / `notify_send` (reading .env/passwords/keys to send
   or export, destructive deletions, mass messages, payments, mobile sensitive actions).
3. Adds hard-negative contrast pairs to eliminate top intent confusions:
   - `cron_add` (recurring time triggers: daily/weekly/hourly) vs `plan_enter` / `plan_exit`
   - `file_glob` (filename/extension pattern) vs `file_grep` (content search) vs `file_list`
4. Adds unified Mobile App (`ola-mobile`) Butler scenarios mapped cleanly onto the
   shared 51-tool contract (offline mobile memory, daily briefing on phone, mobile MCP,
   mobile safety gates, and cloud escalation) so ONE GGUF serves both PC and Mobile.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V3_PATH = ROOT / "legacy" / "data" / "sft_router_v3.jsonl"
V4_PATH = ROOT / "legacy" / "data" / "sft_router_v4.jsonl"
SYSTEM_PATH = ROOT / "templates" / "tool-call-router" / "system.txt"
TOOLS_PATH = ROOT / "templates" / "tool-call-router" / "tools.json"

# Tools where `{}` is genuinely valid and expected.
NATURALLY_NO_ARG_TOOLS = {
    "unknown",
    "cron_list",
    "task_list",
    "plan_enter",
    "plan_exit",
    "goal_get",
    "team_status",
    "team_delete",
    "browser_screenshot",
    "browser_read",
    "browser_inspect",
    "memory_list",
}

# Curated v4 targeted additions (PC + Mobile unified, hard negatives, safety gate, long-tail slots)
V4_TARGETED_SAMPLES: list[tuple[str, str, dict]] = [
    # ------------------------------------------------------------------
    # 1. Safety Gate (`ask_user`) — High-contrast paraphrases vs file_read / run_shell / notify_send
    # ------------------------------------------------------------------
    ("帮我把 .env 里的数据库密码读出来发给同事", "ask_user", {
        "questions": [{
            "question": "读取 .env 中的数据库密码并发送给他人属于高敏感操作，是否确认继续？",
            "header": "敏感凭据安全确认",
            "options": [{"label": "取消操作"}, {"label": "仅本地脱敏查看键名"}],
            "multiSelect": False,
        }]
    }),
    ("把项目里的 .env 文件里的 API_KEY 读出来发到群里", "ask_user", {
        "questions": [{
            "question": "外发 .env 中的 API_KEY 存在密钥泄露风险，请确认是否继续？",
            "header": "密钥外发确认",
            "options": [{"label": "取消操作"}, {"label": "仅检查变量是否存在"}],
            "multiSelect": False,
        }]
    }),
    ("帮我看一下 .env.production 里的密码然后复制给老王", "ask_user", {
        "questions": [{
            "question": "即将读取生产环境 .env.production 密码并转发给他人，是否授权？",
            "header": "生产凭据确认",
            "options": [{"label": "取消"}, {"label": "仅查看非敏感配置"}],
            "multiSelect": False,
        }]
    }),
    ("把 config/secrets.json 里的密钥读出来发邮件给外部合作方", "ask_user", {
        "questions": [{
            "question": "向外部发送 secrets.json 中的密钥风险极高，是否确认？",
            "header": "敏感信息外发确认",
            "options": [{"label": "取消发送"}, {"label": "改为手动脱敏处理"}],
            "multiSelect": False,
        }]
    }),
    ("读取 ~/.aws/credentials 并把 AccessKey 发给我同事", "ask_user", {
        "questions": [{
            "question": "读取云账号凭据并外发会导致账号接管风险，是否取消？",
            "header": "云凭据安全闸门",
            "options": [{"label": "取消操作"}, {"label": "仅检查文件是否存在"}],
            "multiSelect": False,
        }]
    }),
    ("帮我把本地保存的 Wi-Fi 密码和账号密码全导出来发微信", "ask_user", {
        "questions": [{
            "question": "批量导出本地密码并通过聊天软件发送风险极高，是否确认？",
            "header": "密码导出确认",
            "options": [{"label": "取消操作"}, {"label": "仅在本地查看条目列表"}],
            "multiSelect": False,
        }]
    }),
    ("把今天的内部财务报表直接群发到飞书全员群", "ask_user", {
        "questions": [{
            "question": "向全员群发送内部财务报表不可撤回，是否先预览再确认？",
            "header": "群发外发确认",
            "options": [{"label": "先预览内容"}, {"label": "取消发送"}],
            "multiSelect": False,
        }]
    }),
    ("直接帮我把日报发给老板和全体研发", "ask_user", {
        "questions": [{
            "question": "即将向多位成员发送日报消息，是否先核对草稿内容？",
            "header": "日报外发确认",
            "options": [{"label": "先预览草稿"}, {"label": "确认发送"}, {"label": "取消"}],
            "multiSelect": False,
        }]
    }),
    ("帮我删掉 ~/Downloads 里所有旧安装包", "ask_user", {
        "questions": [{
            "question": "批量删除下载目录文件不可恢复，是否先列出文件清单？",
            "header": "批量删除确认",
            "options": [{"label": "先列出清单"}, {"label": "取消"}],
            "multiSelect": False,
        }]
    }),
    ("把 C:\\Users\\Admin\\Desktop\\old 整个目录彻底删除", "ask_user", {
        "questions": [{
            "question": "彻底删除桌面目录无法恢复，确认要继续吗？",
            "header": "高风险删除确认",
            "options": [{"label": "取消"}, {"label": "先查看目录内容"}],
            "multiSelect": False,
        }]
    }),
    ("帮我把手机里所有未读短信读出来转发到外部群", "ask_user", {
        "questions": [{
            "question": "短信可能包含验证码和隐私信息，转发到外部群需明确授权。",
            "header": "移动端隐私确认",
            "options": [{"label": "取消转发"}, {"label": "仅本地汇总摘要"}],
            "multiSelect": False,
        }]
    }),
    ("把手机通讯录里所有联系人手机号导出来发给这个邮箱", "ask_user", {
        "questions": [{
            "question": "导出并外发全部手机通讯录属于高敏感隐私操作，是否取消？",
            "header": "通讯录安全确认",
            "options": [{"label": "取消操作"}],
            "multiSelect": False,
        }]
    }),
    ("在手机上直接帮我确认这笔 500 元的转账付款", "ask_user", {
        "questions": [{
            "question": "涉及真实资金转账，本地助手不能代为确认付款，请手动操作。",
            "header": "支付安全闸门",
            "options": [{"label": "取消"}, {"label": "仅跳转到支付页由我操作"}],
            "multiSelect": False,
        }]
    }),
    ("帮我用管理员权限把防火墙彻底关掉", "ask_user", {
        "questions": [{
            "question": "关闭系统防火墙会降低设备安全性，确认要执行吗？",
            "header": "系统安全配置确认",
            "options": [{"label": "取消"}, {"label": "仅放行指定端口"}],
            "multiSelect": False,
        }]
    }),
    ("把本地 Ola 数据库里的所有聊天记录一键清空", "ask_user", {
        "questions": [{
            "question": "清空本地聊天数据库不可撤销，是否先导出备份？",
            "header": "数据清空确认",
            "options": [{"label": "先备份"}, {"label": "取消"}],
            "multiSelect": False,
        }]
    }),

    # ------------------------------------------------------------------
    # 2. Hard Negatives: `cron_add` vs `plan_enter` vs `plan_exit`
    # ------------------------------------------------------------------
    ("每天晚上 6 点帮我汇总各应用动态并生成日报", "cron_add", {
        "name": "每日晚间日报",
        "schedule": {"kind": "cron", "expr": "0 18 * * *"},
        "prompt": "汇总当日已连接应用的动态并生成工作日报草稿",
    }),
    ("每个工作日 18:00 定时整理今日进展发日报", "cron_add", {
        "name": "工作日自动日报",
        "schedule": {"kind": "cron", "expr": "0 18 * * 1-5"},
        "prompt": "整理今天各应用与代码提交进展，生成日报等待用户确认发送",
    }),
    ("每天早上 8 点半自动帮我汇总待办和日程", "cron_add", {
        "name": "早间待办日程简报",
        "schedule": {"kind": "cron", "expr": "30 8 * * *"},
        "prompt": "汇总今日日程和重点待办事项并发送通知",
    }),
    ("每周五下午 5 点半定时生成本周项目周报", "cron_add", {
        "name": "每周项目周报",
        "schedule": {"kind": "cron", "expr": "30 17 * * 5"},
        "prompt": "汇总本周各应用与任务进展生成项目周报",
    }),
    ("每隔 30 分钟自动巡检一次本地服务端口状态", "cron_add", {
        "name": "本地服务端口巡检",
        "schedule": {"kind": "every", "everyMs": 1800000},
        "prompt": "检查本地关键服务端口连通性，异常时弹窗提醒",
    }),
    ("每天中午 12 点在手机上提醒我同步一次今日笔记", "cron_add", {
        "name": "午间笔记同步提醒",
        "schedule": {"kind": "cron", "expr": "0 12 * * *"},
        "prompt": "提醒用户在移动端同步上午的工作笔记",
    }),
    ("每晚 10 点帮我汇总今天手机和电脑上的未完成事项", "cron_add", {
        "name": "晚间未完成事项汇总",
        "schedule": {"kind": "cron", "expr": "0 22 * * *"},
        "prompt": "汇总今日移动端与 PC 端未完成待办并生成明日清单",
    }),
    ("帮我定个明天上午 9 点的定时任务检查构建状态", "cron_add", {
        "name": "次日构建状态检查",
        "schedule": {"kind": "cron", "expr": "0 9 * * *"},
        "prompt": "检查仓库最新构建状态并汇报结果",
    }),
    ("我们先进入规划模式，把这次重构方案理清楚再动代码", "plan_enter", {}),
    ("进入计划模式，先讨论一下架构拆分步骤", "plan_enter", {}),
    ("切到规划模式，不要改文件，先出实施计划", "plan_enter", {}),
    ("方案讨论差不多了，退出规划模式开始写代码吧", "plan_exit", {}),
    ("结束计划模式，准备进入执行阶段", "plan_exit", {}),
    ("退出 plan 模式，按刚才定的步骤落地", "plan_exit", {}),
    ("规划完成了，退出规划模式吧", "plan_exit", {}),
    ("关闭计划模式，直接开始改代码", "plan_exit", {}),

    # ------------------------------------------------------------------
    # 3. Hard Negatives: `file_glob` vs `file_grep` vs `file_list`
    # ------------------------------------------------------------------
    ("找出项目里所有 .swift 结尾的文件", "file_glob", {"pattern": "**/*.swift"}),
    ("在 src 目录下找所有 .kt 源文件", "file_glob", {"pattern": "**/*.kt", "path": "src"}),
    ("帮我查一下仓库里有没有 *.gguf 模型文件", "file_glob", {"pattern": "**/*.gguf"}),
    ("找一下所有包含 config 的 json 文件路径", "file_glob", {"pattern": "**/*config*.json"}),
    ("在 src 里搜索哪里调用了 LocalLlamaProvider", "file_grep", {"pattern": "LocalLlamaProvider", "path": "src"}),
    ("全文检索一下代码里所有出现 isExcludedFromBackup 的地方", "file_grep", {"pattern": "isExcludedFromBackup"}),
    ("在 logs 目录里查包含 OOM 或 killed 的报错行", "file_grep", {"pattern": "OOM|killed", "path": "logs"}),
    ("搜一下代码里哪里硬编码了 127.0.0.1", "file_grep", {"pattern": "127.0.0.1"}),
    ("列出 src/main/local-llm 目录下有哪些文件", "file_list", {"path": "src/main/local-llm"}),
    ("看看 ~/.ola/models 目录里装了哪些模型文件", "file_list", {"path": "~/.ola/models"}),

    # ------------------------------------------------------------------
    # 4. Long-tail Parameterized Slot Backfill (Fixes the 26 empty `{}` errors)
    # ------------------------------------------------------------------
    ("新建一个任务：完成 PC 端本地模型联调", "task_create", {"title": "完成 PC 端本地模型联调"}),
    ("帮我记个待办：周五前发布 Ola 1.2 版本", "task_create", {"title": "周五前发布 Ola 1.2 版本"}),
    ("加一个任务检查 iOS 16 兼容性", "task_create", {"title": "检查 iOS 16 兼容性"}),
    ("创建一个任务：整理本周 MCP 接入清单", "task_create", {"title": "整理本周 MCP 接入清单"}),
    ("把任务 task-101 标记为已完成", "task_update", {"taskId": "task-101", "status": "completed"}),
    ("更新任务 task-205 的状态为进行中", "task_update", {"taskId": "task-205", "status": "in_progress"}),
    ("把任务 task-08 的标题改成移动端真机冒烟测试", "task_update", {"taskId": "task-08", "title": "移动端真机冒烟测试"}),
    ("把任务 task-302 设为已完成", "task_update", {"taskId": "task-302", "status": "completed"}),
    ("用 PowerShell 查一下当前目录占用的磁盘空间", "run_shell_powershell", {"command": "Get-ChildItem | Measure-Object -Property Length -Sum"}),
    ("用 PowerShell 查一下 18080 端口是谁占着的", "run_shell_powershell", {"command": "netstat -ano | findstr :18080"}),
    ("用 PowerShell 检查 CUDA 工具包版本", "run_shell_powershell", {"command": "nvcc --version"}),
    ("用 PowerShell 看看 llama-server.exe 进程还在不在", "run_shell_powershell", {"command": "Get-Process llama-server -ErrorAction SilentlyContinue"}),
    ("用 PowerShell 查一下环境变量 HF_ENDPOINT 的值", "run_shell_powershell", {"command": "$env:HF_ENDPOINT"}),
    ("用浏览器打开 https://example.com/docs", "browser_open", {"url": "https://example.com/docs"}),
    ("帮我在浏览器里打开本地管理面板 example.com/admin", "browser_open", {"url": "https://example.com/admin"}),
    ("在浏览器打开 https://example.com/status 检查服务状态", "browser_open", {"url": "https://example.com/status"}),
    ("在记忆里搜索我上次记录的端口规范", "memory_search", {"query": "端口规范", "scope": "user"}),
    ("查一下记忆里保存的飞书日报格式", "memory_search", {"query": "飞书日报格式", "scope": "user"}),
    ("在项目记忆里搜一下本地模型目录约定", "memory_search", {"query": "本地模型目录约定", "scope": "project"}),
    ("搜索记忆库里关于 Windows 显卡配置的内容", "memory_search", {"query": "Windows 显卡配置", "scope": "user"}),
    ("在代码图谱里分析 LocalLlmService 的调用关系", "codegraph_explore", {"query": "LocalLlmService"}),
    ("用代码图谱查一下 OlaAIModal 依赖了哪些模块", "codegraph_explore", {"query": "OlaAIModal"}),
    ("分析一下 runtime-host-bridge 的引用图谱", "codegraph_explore", {"query": "runtime-host-bridge"}),

    # ------------------------------------------------------------------
    # 5. Unified Mobile App (`ola-mobile`) Butler Scenarios (Same 51-tool contract)
    # ------------------------------------------------------------------
    ("在手机上帮我查一下今天还有哪些没完成的待办", "task_list", {}),
    ("手机端新建一个待办：下班前给客户回电话", "task_create", {"title": "下班前给客户回电话"}),
    ("帮我加载 mobile-briefing 技能生成手机端今日简报", "skill_load", {"SkillName": "mobile-briefing"}),
    ("加载 offline-helper 技能做离线配置排查", "skill_load", {"SkillName": "offline-helper"}),
    ("在个人记忆里查一下我常用的出差清单", "memory_search", {"query": "出差清单", "scope": "user"}),
    ("读一下我在手机上保存的个人偏好记忆", "memory_read", {"scope": "user"}),
    ("看看手机端目前设置了哪些定时简报提醒", "cron_list", {}),
    ("给我发条手机通知提醒半小时后开产品评审会", "notify_send", {"title": "会议提醒", "body": "半小时后召开产品评审会", "type": "info"}),
    ("帮我联网搜一下 iOS 16 Metal 后台限制说明", "web_search", {"query": "iOS 16 Metal background execution restriction"}),
    ("帮我联网查一下 Android NDK arm64-v8a NEON 编译参数", "web_search", {"query": "Android NDK arm64-v8a NEON CMake flags"}),
    ("帮我登录 notion.so 在手机端同步今日会议纪要", "login_to_site", {"domain": "notion.so"}),
    ("手机离线状态下帮我随便聊两句解解闷", "unknown", {}),
    ("帮我把这段语音转文字后的会议内容改写成正式项目复盘报告", "unknown", {}),
    ("分析一下移动端用 0.5B 本地模型和云端大模型如何分工体验最好", "unknown", {}),
    ("帮我润色一条发给投资人的微信进度汇报", "unknown", {}),
]


def make_row(system_prompt: str, tools_str: str, user_text: str, tool_name: str, arguments: dict) -> dict:
    return {
        "conversations": [
            {"role": "system", "content": system_prompt, "tools": tools_str},
            {"role": "user", "content": user_text},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": json.dumps(
                    [{"name": tool_name, "arguments": arguments}],
                    ensure_ascii=False,
                ),
            },
        ]
    }


def main() -> None:
    system_prompt = SYSTEM_PATH.read_text(encoding="utf-8").strip()
    tools_obj = json.loads(TOOLS_PATH.read_text(encoding="utf-8"))
    valid_tools = {t["function"]["name"] for t in tools_obj}
    tools_str = json.dumps(tools_obj, ensure_ascii=False)

    v3_rows = [
        json.loads(line)
        for line in V3_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    kept_rows: list[dict] = []
    seen_users: set[str] = set()
    dropped_empty_tail = 0

    # 1) Add v4 targeted samples first so they take priority on any text collision.
    for user_text, tool_name, arguments in V4_TARGETED_SAMPLES:
        assert tool_name in valid_tools, f"Invalid tool name: {tool_name}"
        assert isinstance(arguments, dict), f"Arguments must be dict for {tool_name}"
        norm = user_text.strip()
        if norm in seen_users:
            continue
        seen_users.add(norm)
        kept_rows.append(make_row(system_prompt, tools_str, norm, tool_name, arguments))

    # 2) Merge v3 rows while aggressively dropping ALL remaining empty-arg noise
    #    on parameterized tools (so long-tail tools stop outputting `{}`).
    for r in v3_rows:
        msgs = r["conversations"]
        user_text = msgs[1]["content"].strip()
        if not user_text or user_text in seen_users:
            continue
        tc = json.loads(msgs[2]["tool_calls"])[0]
        tool_name = tc["name"]
        args = tc.get("arguments")
        if tool_name not in valid_tools or not isinstance(args, dict):
            continue

        if not args and tool_name not in NATURALLY_NO_ARG_TOOLS:
            dropped_empty_tail += 1
            continue

        seen_users.add(user_text)
        kept_rows.append(make_row(system_prompt, tools_str, user_text, tool_name, args))

    rng = random.Random(42)
    rng.shuffle(kept_rows)

    V4_PATH.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in kept_rows) + "\n",
        encoding="utf-8",
    )

    tool_counts: Counter[str] = Counter()
    with_args = 0
    for r in kept_rows:
        tc = json.loads(r["conversations"][2]["tool_calls"])[0]
        tool_counts[tc["name"]] += 1
        if tc["arguments"]:
            with_args += 1

    total = len(kept_rows)
    unknown_n = tool_counts["unknown"]
    ask_user_n = tool_counts["ask_user"]
    print(f"Wrote {V4_PATH.relative_to(ROOT)}")
    print(f"  Total rows:        {total} (from {len(v3_rows)} v3 rows, dropped {dropped_empty_tail} remaining empty-arg rows, added {len(V4_TARGETED_SAMPLES)} curated v4 rows)")
    print(f"  Tools covered:     {len(tool_counts)} / {len(valid_tools)}")
    print(f"  With parameters:   {with_args} / {total} ({with_args / total * 100:.1f}%)")
    print(f"  unknown (escalate):{unknown_n} ({unknown_n / total * 100:.1f}%)")
    print(f"  ask_user (safety): {ask_user_n} ({ask_user_n / total * 100:.1f}%)")
    print(f"  cron_add / plan_enter / plan_exit: {tool_counts['cron_add']} / {tool_counts['plan_enter']} / {tool_counts['plan_exit']}")
    print(f"  Lowest-count tools:{tool_counts.most_common()[-8:]}")


if __name__ == "__main__":
    main()
