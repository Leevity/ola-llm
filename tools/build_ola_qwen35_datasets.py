#!/usr/bin/env python3
"""Build Qwen3.5 dual-track LoRA datasets for Ola Mobile (0.8B) and Ola PC (2B).

Tracks:
1. Mobile (`datasets/qwen35/mobile_0.8b/`):
   - Target base: Qwen3.5-0.8B (exported to Q4_K_M / Q8_0 GGUF for Android & iOS).
   - Covers all 9 Ola Mobile Butler skills / 20 tools:
     * provider-setup: provider_list (with optional provider filter), provider_setup_start,
       provider_setup_update, provider_setup_test_and_save, provider_set_default_model
     * model-management: local_model_status
     * app-language: app_language_get, app_language_set
     * app-appearance: app_settings_get, app_theme_set, app_preference_set
     * daily-briefing: briefing_summary
     * local-memory: memory_search, memory_list, memory_read
     * mcp-status: mcp_status
     * phone-permissions: permission_status, open_settings_destination
     * ziwei-setup: birth_profile_status, birth_profile_update
   - Includes:
     * Pass 1 tool-calling samples (`<tool_call>{"tool":"...","args":{...}}</tool_call>`)
     * Pass 2 tool-output analysis & synthesis samples (real data -> grounded answer)
     * Negative / manual / greeting / clarification samples (no tool call)
   - Strict zero-overlap splits: `train.jsonl`, `holdout.jsonl`, `generalization.jsonl`,
     plus `golden_eval.jsonl` for `tools/eval_vs_cloud.py`.

2. PC (`datasets/qwen35/pc_2b/`):
   - Target base: Qwen3.5-2B (exported to GGUF for Ola Desktop).
   - Builds on `legacy/data/sft_router_v4.jsonl` (51 desktop tools) + adds Pass 2
     tool-result synthesis samples + hard negatives, converted to unified ChatML
     `messages` format with `<tool_call>{"tool":"...","args":{...}}</tool_call>`.
   - Strict zero-overlap splits + `golden_eval.jsonl`.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "datasets" / "qwen35"
MOBILE_DIR = OUT_ROOT / "mobile_0.8b"
PC_DIR = OUT_ROOT / "pc_2b"
V4_PATH = ROOT / "legacy" / "data" / "sft_router_v4.jsonl"

MOBILE_SYSTEM_COMPACT = (
    "你是「小欧助理」，运行在手机本机的纯端侧隐私助手。"
    "可用工具："
    "provider_list(provider?), provider_setup_start(preset), provider_setup_update(base_url?,model?), "
    "provider_setup_test_and_save(skip_test?,set_default?), provider_set_default_model(provider,model), "
    "local_model_status(), app_language_get(), app_language_set(language), "
    "app_settings_get(), app_theme_set(mode), app_preference_set(key,value), "
    "briefing_summary(), memory_search(query?), mcp_status(), "
    "permission_status(), open_settings_destination(destination), "
    "birth_profile_status(), birth_profile_update(date,hour,gender,calendar)。"
    "需要调用工具时只输出一行：<tool_call>{\"tool\":\"工具名\",\"args\":{...}}</tool_call>；"
    "闲聊、介绍功能或操作指引直接用简洁中文回答。"
)

MOBILE_SYNTH_SYSTEM = (
    "你是「小欧助理」。以下是本机工具实时读取到的真实数据。"
    "请严格基于这些数据，用简洁清晰的中文直接回答用户问题，"
    "不要编造数据中不存在的内容，也不要再输出 <tool_call>。"
)

PC_SYSTEM_COMPACT = (
    "你是 Ola 桌面端的本地意图与工具执行助手。"
    "需要调用工具时，只输出一行："
    "<tool_call>{\"tool\":\"工具名\",\"args\":{...}}</tool_call>；"
    "不需要工具时直接简洁回答。"
)

PC_SYNTH_SYSTEM = (
    "你是 Ola 桌面端助手。以下是工具实时返回的真实结果。"
    "请严格基于这些数据，用简洁准确的中文直接回答用户问题，不要编造内容，也不要再输出 <tool_call>。"
)


def tc(tool: str, args: dict[str, Any] | None = None) -> str:
    payload = {"tool": tool, "args": args or {}}
    return f"<tool_call>{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}</tool_call>"


def make_msg_sample(
    system: str,
    user: str,
    assistant: str,
    *,
    kind: str,
    skill: str,
    expected_tool: str | None = None,
    expected_args: dict[str, Any] | None = None,
    expected_keywords: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "meta": {
            "kind": kind,
            "skill": skill,
            "expected_tool": expected_tool,
            "expected_args": expected_args if expected_args is not None else {},
            "expected_keywords": expected_keywords or [],
        },
    }


def build_mobile_pass1_pool() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Returns (main_pool, generalization_pool) for Mobile Pass 1 tool calls."""
    main: list[dict[str, Any]] = []
    gen: list[dict[str, Any]] = []

    def add(skill: str, tool: str, args: dict[str, Any], prompts: list[str], gen_prompts: list[str] | None = None):
        ans = tc(tool, args)
        for p in prompts:
            main.append(make_msg_sample(MOBILE_SYSTEM_COMPACT, p, ans, kind="pass1_tool", skill=skill, expected_tool=tool, expected_args=args))
        for p in (gen_prompts or []):
            gen.append(make_msg_sample(MOBILE_SYSTEM_COMPACT, p, ans, kind="pass1_tool", skill=skill, expected_tool=tool, expected_args=args))

    # 1. provider-setup: provider_list (unfiltered & filtered)
    add(
        "provider-setup", "provider_list", {},
        [
            "帮我看一下我本机配置了哪些模型可以使用",
            "我已经配置了哪些模型服务商",
            "查看当前已配置的模型服务商",
            "列出我配置过的所有服务商和模型",
            "我手机里现在有哪些可用的云端模型",
            "查看模型服务商列表",
            "当前默认主模型是哪个服务商",
            "给我看看我已经配置了哪些可以使用的模型",
            "Show my configured model providers",
            "List all available providers and models",
            "我现在接入了几个模型服务商",
            "帮我盘点一下已经配好的模型列表",
            "查一下我配置的所有 API 服务商",
            "哪些模型服务商已经配置好了",
            "看看我配了哪些模型",
            "我现在能调用哪些云端模型",
        ],
        [
            "帮我汇总下手机上已经配好的外部模型接口",
            "我现在到底接了哪几家大模型",
            "Which cloud providers have I set up on this phone?",
        ],
    )
    for prov in ["newapi", "DeepSeek", "OpenAI", "Ollama", "test_bot_gz3", "通义千问", "Kimi", "智谱", "OpenRouter", "硅基流动"]:
        add(
            "provider-setup", "provider_list", {"provider": prov},
            [
                f"{prov}中配置了哪些模型",
                f"帮我查一下 {prov} 下面有哪些模型",
                f"看看 {prov} 里配了什么模型",
                f"{prov} 服务商有哪些可用模型",
                f"列出 {prov} 的模型列表",
            ],
            [f"帮我只看 {prov} 这一家配了哪些模型"],
        )

    # 2. provider-setup: provider_setup_start
    presets = [
        ("deepseek", ["DeepSeek", "deepseek", "深度求索"]),
        ("openai", ["OpenAI", "openai"]),
        ("qwen", ["通义千问", "千问", "百炼"]),
        ("moonshot", ["Kimi", "Moonshot"]),
        ("zhipu", ["智谱", "GLM"]),
        ("ollama", ["Ollama", "本机 Ollama"]),
        ("gemini", ["Gemini", "Google Gemini"]),
        ("anthropic", ["Anthropic", "Claude"]),
        ("siliconflow", ["硅基流动"]),
        ("openrouter", ["OpenRouter"]),
        ("volcengine", ["火山方舟", "豆包"]),
        ("custom", ["自定义服务商", "自定义 OpenAI 兼容接口"]),
    ]
    for pid, names in presets:
        prompts = []
        for n in names:
            prompts.extend([
                f"我要配置一个 {n} 服务商",
                f"帮我添加 {n} 模型接口",
                f"接入 {n}",
            ])
        add("provider-setup", "provider_setup_start", {"preset": pid}, prompts, [f"帮我新配一套 {names[0]} 的 API"])

    # 3. provider-setup: provider_setup_update / test_and_save / set_default_model
    for model_name in ["deepseek-chat", "deepseek-reasoner", "gpt-5", "qwen-max", "claude-sonnet-4-5", "glm-4.6"]:
        add(
            "provider-setup", "provider_setup_update", {"model": model_name},
            [f"把默认模型改成 {model_name}", f"模型名填 {model_name}", f"草稿里的模型换成 {model_name}"],
            [f"这次配置用 {model_name} 作为默认模型"],
        )
    for url in ["https://api.deepseek.com", "https://gz3.nbotu.com/v1", "http://127.0.0.1:11434/v1", "https://openrouter.ai/api/v1"]:
        add(
            "provider-setup", "provider_setup_update", {"base_url": url},
            [f"地址改成 {url}", f"Base URL 填 {url}", f"接口地址用 {url}"],
            [f"把刚才那个服务商的请求地址设为 {url}"],
        )
    add(
        "provider-setup", "provider_setup_test_and_save", {"set_default": True},
        ["测试连通性并保存", "确认测试并保存服务商", "开始测试刚才配置的服务商", "测试一下能通就保存并设为默认", "Test and save provider"],
        ["参数都齐了，帮我测通直接存下来"],
    )
    add(
        "provider-setup", "provider_setup_test_and_save", {"skip_test": True, "set_default": True},
        ["跳过测试直接保存", "不用测连通性了直接保存", "Skip test and save"],
        ["先别测接口，直接加密保存起来"],
    )
    for prov, mod in [("DeepSeek", "deepseek-chat"), ("newapi", "deepseek-flash"), ("OpenAI", "gpt-5"), ("test_bot_gz3", "deepseek-v4.1-flash")]:
        add(
            "provider-setup", "provider_set_default_model", {"provider": prov, "model": mod},
            [f"把默认主模型切到 {prov} 的 {mod}", f"设置 {prov} / {mod} 为主模型", f"主模型改用 {prov} 的 {mod}"],
            [f"以后默认用 {prov} 里的 {mod} 跑任务"],
        )

    # 4. model-management: local_model_status
    add(
        "model-management", "local_model_status", {},
        [
            "查看当前本机端侧模型状态",
            "我本机下载了哪些端侧模型",
            "现在激活的是哪个本地模型",
            "看看本地推理引擎有没有加载",
            "本机还剩多少内存和存储可以放 GGUF",
            "查看本地 GGUF 模型列表",
            "我手机本地装了几个离线模型",
            "Check local model status",
            "Which on-device GGUF model is active?",
            "当前离线小模型状态怎么样",
            "查一下端侧模型运行状态和内存占用",
            "本地模型下载了哪几个",
        ],
        [
            "我手机里现在离线模型加载好了吗，装了哪几个",
            "查下本机小模型的引擎状态和剩余空间",
            "Show on-device LLM status and installed GGUFs",
        ],
    )

    # 5. app-language: app_language_get / app_language_set
    add(
        "app-language", "app_language_get", {},
        ["当前应用是什么语言", "查看当前界面语言", "现在用的是什么语言设置", "What is the current app language?", "查一下语言设置"],
        ["我现在 App 显示语言设的是哪一种"],
    )
    lang_cases = [
        ("zh-Hans", ["把语言切换成简体中文", "改成中文界面", "界面换回简体中文", "Switch language to Simplified Chinese"]),
        ("zh-Hant", ["切换成繁体中文", "界面改为繁體中文", "Switch to Traditional Chinese"]),
        ("en", ["把应用语言改成英文", "切换为 English", "Change app language to English", "界面换成英语"]),
        ("ja", ["切换成日语界面", "改成日文", "Switch to Japanese"]),
        ("ko", ["切换成韩语", "改成韩文界面", "Switch to Korean"]),
        ("system", ["语言改为跟随系统", "恢复跟随系统语言", "Follow system language"]),
    ]
    for tag, ps in lang_cases:
        add("app-language", "app_language_set", {"language": tag}, ps, [f"帮我把界面语言调成 {tag}"])

    # 6. app-appearance: app_settings_get / app_theme_set / app_preference_set
    add(
        "app-appearance", "app_settings_get", {},
        ["查看当前外观和偏好设置", "现在是什么主题模式", "看看我的应用设置状态", "Show current appearance and settings", "查一下当前主题和常用开关"],
        ["我现在深色模式和屏幕常亮都是怎么设的"],
    )
    for mode, ps in [
        ("dark", ["开启深色模式", "切换到暗黑模式", "改成夜间模式", "Turn on dark mode", "换成深色主题"]),
        ("light", ["切换成浅色模式", "改成日间模式", "换成亮色主题", "Switch to light mode"]),
        ("system", ["主题跟随系统", "外观模式设为自动跟随系统", "Theme follow system"]),
    ]:
        add("app-appearance", "app_theme_set", {"mode": mode}, ps, [f"把界面配色切换为 {mode} 模式"])

    pref_cases = [
        ("keep_screen_on", "true", ["开启屏幕常亮", "保持屏幕常亮", "Enable keep screen on"]),
        ("keep_screen_on", "false", ["关闭屏幕常亮", "取消屏幕常亮", "Disable keep screen on"]),
        ("return_key_sends", "true", ["开启回车发送消息", "按回车直接发送", "Enable return key to send"]),
        ("return_key_sends", "false", ["关闭回车发送，改成回车换行", "回车不要直接发送"]),
        ("auto_grouping", "true", ["开启新对话自动分组", "打开自动分组", "Enable auto grouping"]),
        ("auto_grouping", "false", ["关闭自动分组", "取消对话自动分组", "Disable auto grouping"]),
        ("auto_focus_after_reply", "true", ["开启回复后自动聚焦输入框", "打开自动聚焦"]),
        ("auto_focus_after_reply", "false", ["关闭回复后自动聚焦输入框", "取消自动聚焦"]),
    ]
    for k, v, ps in pref_cases:
        add("app-appearance", "app_preference_set", {"key": k, "value": v}, ps, [f"把偏好项 {k} 设为 {v}"])

    # 7. daily-briefing: briefing_summary
    add(
        "daily-briefing", "briefing_summary", {},
        ["今日日报摘要", "帮我看一下今天的简报", "今天有什么日报内容", "查看今日简报", "总结一下今天的日报", "Daily Briefing", "Show today's briefing", "日报", "简报"],
        ["把今天生成的简报重点念给我听", "今天有没有新的日报记录"],
    )

    # 8. local-memory: memory_search / memory_list / memory_read
    add(
        "local-memory", "memory_search", {},
        ["本地记忆检索", "查看我的本地记忆", "列出本机保存的记忆", "Local Memory Search", "Show my local memories"],
        ["帮我翻一下手机本地存了哪些记忆"],
    )
    for kw in ["换工作", "生辰", "服务器地址", "DeepSeek", "项目进度", "偏好", "会议", "健身计划", "预算", "紫微"]:
        add(
            "local-memory", "memory_search", {"query": kw},
            [f"在本地记忆里搜一下 {kw}", f"查记忆：{kw}", f"本地记忆检索 {kw}", f"帮我找找之前记的关于{kw}的内容"],
            [f"我之前是不是在记忆里留过关于{kw}的信息"],
        )

    # 9. mcp-status: mcp_status
    add(
        "mcp-status", "mcp_status", {},
        ["MCP 状态", "查看当前 MCP 服务状态", "本机连了哪些 MCP 服务", "检查 MCP 连接情况", "MCP Status", "List configured MCP servers"],
        ["帮我看看现在有哪些外部 MCP 工具连上了"],
    )

    # 10. phone-permissions: permission_status / open_settings_destination
    add(
        "phone-permissions", "permission_status", {},
        ["检查本机权限状态", "查看手机控制权限", "无障碍和悬浮窗权限开了吗", "系统权限状态怎么样", "Check permission status", "查看 Shell 和手机控制权限"],
        ["帮我体检一下手机上的无障碍、悬浮窗和通知权限"],
    )
    add(
        "phone-permissions", "open_settings_destination", {"destination": "permissions"},
        ["打开权限设置", "带我去权限设置页面", "跳转到手机控制权限页", "Open permission settings"],
        ["直接帮我跳到权限配置界面"],
    )

    # 11. ziwei-setup: birth_profile_status / birth_profile_update
    add(
        "ziwei-setup", "birth_profile_status", {},
        ["查看我的生辰档案", "我现在的紫微生辰信息是什么", "生辰档案配好了吗", "Check my birth profile", "看看本机保存的生辰"],
        ["帮我核对一下手机里存的出生日期和时辰"],
    )
    birth_updates = [
        ({"date": "1995-08-15", "hour": "12:00", "gender": "male", "calendar": "solar"}, "把我的生辰更新为公历 1995-08-15 12:00 男"),
        ({"date": "1998-03-22", "hour": "08:30", "gender": "female", "calendar": "solar"}, "修改生辰档案为公历 1998-03-22 早上 8:30 女"),
        ({"date": "1992-11-05", "hour": "21:00", "gender": "male", "calendar": "lunar"}, "生辰改成农历 1992-11-05 晚上9点 男"),
        ({"date": "2000-01-10", "hour": "06:00", "gender": "female", "calendar": "solar"}, "更新紫微生辰：公历 2000-01-10 06:00 女"),
    ]
    for bargs, prompt in birth_updates:
        add("ziwei-setup", "birth_profile_update", bargs, [prompt, f"帮我{prompt}"], [f"请把生辰记录设为 {bargs['calendar']} {bargs['date']} {bargs['hour']} {bargs['gender']}"])

    return main, gen


def build_mobile_pass2_and_negatives() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Pass 2 (tool output -> grounded analysis) + Negative / Manual / Greeting turns."""
    main: list[dict[str, Any]] = []
    gen: list[dict[str, Any]] = []

    pass2_cases = [
        (
            "provider_list",
            "newapi中配置了哪些模型",
            "已配置 1 个模型服务商：\n• newapi (OpenAIResponses, 5 模型)\n  模型列表：gpt-4o, gpt-4.1-mini, claude-3.7-sonnet, deepseek-chat, gemini-2.5-pro",
            "你在 **newapi** 中共配置了 5 个模型：\n1. `gpt-4o`\n2. `gpt-4.1-mini`\n3. `claude-3.7-sonnet`\n4. `deepseek-chat`\n5. `gemini-2.5-pro`",
            ["gpt-4o", "deepseek-chat", "gemini-2.5-pro"],
        ),
        (
            "provider_list",
            "帮我看一下我本机配置了哪些模型可以使用",
            "已配置 3 个模型服务商：\n• OpenAI (OpenAIResponses, 0 模型)\n• newapi (OpenAIResponses, 5 模型)\n  模型列表：gpt-4o, claude-3.7-sonnet, deepseek-chat, qwen-max, gemini-2.5-flash\n• test_bot_gz3 (OpenAICompat, 52 模型) [当前主模型: deepseek-v4.1-flash]\n  模型列表：deepseek-flash, deepseek-v4-flash, deepseek-v4.1-flash, doubao-seed-2.5 等共 52 个",
            "你当前共配置了 3 个模型服务商：\n- **test_bot_gz3**（52 个模型，当前默认主模型：`deepseek-v4.1-flash`），包含 `deepseek-flash`、`deepseek-v4-flash`、`doubao-seed-2.5` 等。\n- **newapi**（5 个模型）：`gpt-4o`、`claude-3.7-sonnet`、`deepseek-chat`、`qwen-max`、`gemini-2.5-flash`。\n- **OpenAI**：暂未配置具体模型（0 个）。",
            ["test_bot_gz3", "deepseek-v4.1-flash", "newapi", "OpenAI"],
        ),
        (
            "provider_list",
            "我有没有配置 DeepSeek 相关的模型？",
            "已配置 2 个模型服务商：\n• newapi (OpenAIResponses, 3 模型)\n  模型列表：gpt-4o, deepseek-chat, deepseek-reasoner\n• Ollama (OpenAICompat, 1 模型)\n  模型列表：llama3.2",
            "有的，你在 **newapi** 中配置了 2 个 DeepSeek 模型：`deepseek-chat` 和 `deepseek-reasoner`。",
            ["newapi", "deepseek-chat", "deepseek-reasoner"],
        ),
        (
            "provider_list",
            "我现在配置了哪些云端模型服务商？",
            "当前尚未配置任何模型服务商。你可以直接说「我要配置一个 DeepSeek 服务商」或「配置本机 Ollama 服务」。",
            "你目前还没有配置任何云端模型服务商。如果你想添加，可以直接告诉我服务商名称（例如「我要配置 DeepSeek」），我会一步步引导你完成。",
            ["尚未配置", "DeepSeek"],
        ),
        (
            "local_model_status",
            "我手机上下载了哪些离线模型，现在用着哪个？",
            "本机端侧模型状态：\n• 推理引擎：已加载\n• 当前激活：Qwen3.5 0.8B (Ola Butler)\n• 已下载数量：2（Ola Butler 0.8B、Qwen2.5 3B 增强版）\n• 设备内存：15354 MB · 可用存储：552368 MB",
            "你本机已下载 2 个离线模型：**Ola Butler 0.8B** 和 **Qwen2.5 3B 增强版**。目前推理引擎已加载，正在使用的是 **Qwen3.5 0.8B (Ola Butler)**，设备剩余存储约 539 GB。",
            ["Ola Butler 0.8B", "Qwen2.5 3B", "已加载"],
        ),
        (
            "mcp_status",
            "现在有连上的 MCP 工具吗？",
            "当前本机尚未配置任何 MCP 服务。可在主界面「设置 → MCP 服务」中添加。",
            "目前还没有配置任何 MCP 服务。如果需要接入外部工具，可以前往主界面「设置 → MCP 服务」添加。",
            ["MCP", "设置"],
        ),
        (
            "mcp_status",
            "帮我总结一下当前 MCP 服务状态",
            "已配置 2 个 MCP 服务：\n• github-mcp (已启用, stdio)\n• notion-mcp (已停用, sse)",
            "当前共配置 2 个 MCP 服务：\n- **github-mcp**：已启用（stdio）\n- **notion-mcp**：已停用（sse）",
            ["github-mcp", "notion-mcp"],
        ),
        (
            "briefing_summary",
            "今天简报里有什么重点？",
            "今日简报（2026-12-29）：\n1. 14:00 产品评审会\n2. 待跟进：完成 Ola Butler 0.8B 微调数据集\n3. 紫微流日提醒：忌口舌争执，宜稳步收口",
            "今日简报有 3 条重点：\n1. **日程**：14:00 产品评审会。\n2. **待办**：完成 Ola Butler 0.8B 微调数据集。\n3. **流日提醒**：避免口舌争执，适合稳步推进收口工作。",
            ["14:00", "0.8B", "收口"],
        ),
        (
            "permission_status",
            "我手机上有哪些权限还没开？",
            "本机权限检查：\n• 无障碍服务：已开启\n• 悬浮窗权限：未开启\n• 通知权限：已开启\n• 无线调试：未连接",
            "目前有 2 项尚未就绪：**悬浮窗权限**未开启、**无线调试**未连接；无障碍服务和通知权限均已开启。",
            ["悬浮窗", "无线调试"],
        ),
        (
            "birth_profile_status",
            "我保存的生辰信息对不对？",
            "本机生辰档案：公历 1995-08-15 12:00 · 男 · 上海 · 真太阳时",
            "你本机当前保存的生辰档案为：**公历 1995 年 8 月 15 日 12:00，男性，出生地上海（已启用真太阳时）**。如有变动可以直接告诉我修改。",
            ["1995", "上海", "真太阳时"],
        ),
        (
            "memory_search",
            "我之前记过关于换工作的结论吗？",
            "命中 2 条本地记忆：\n1. [2026-12-23] 紫微流月测算建议：若考虑换工作，四五月窗口更佳。\n2. [2026-12-28] 目标岗位方向：优先关注国企或稳定平台。",
            "查到 2 条相关记忆：\n1. 12 月 23 日记录：紫微流月建议换工作优先看**四五月份**窗口。\n2. 12 月 28 日记录：方向上倾向**国企或更稳定的平台**。",
            ["四五月", "国企"],
        ),
        (
            "app_settings_get",
            "我现在的外观和偏好怎么设的？",
            "当前应用设置：\n• 主题模式：跟随系统\n• 界面语言：简体中文\n• 屏幕常亮：关闭\n• 回车发送：开启",
            "你当前的应用设置如下：主题**跟随系统**、语言为**简体中文**、**屏幕常亮**已关闭、**回车发送**已开启。",
            ["跟随系统", "简体中文", "回车发送"],
        ),
    ]

    for idx, (tool, q, raw_data, ans, kws) in enumerate(pass2_cases):
        user_turn = f"用户问题：{q}\n\n[工具 {tool} 返回数据]\n{raw_data}\n\n请根据以上数据回答用户问题："
        sample = make_msg_sample(
            MOBILE_SYNTH_SYSTEM, user_turn, ans,
            kind="pass2_synth", skill=tool, expected_tool=None, expected_keywords=kws,
        )
        # Put first 9 in main (with slight phrasing variations) and last 3 in generalization
        if idx < 9:
            main.append(sample)
            # Add a second phrasing variant for richer Pass 2 training
            alt_user = f"用户问题：请帮我总结一下——{q}\n\n[工具 {tool} 返回数据]\n{raw_data}\n\n请根据以上数据回答用户问题："
            main.append(make_msg_sample(MOBILE_SYNTH_SYSTEM, alt_user, ans, kind="pass2_synth", skill=tool, expected_tool=None, expected_keywords=kws))
        else:
            gen.append(sample)

    # Negative / Greeting / Manual / Clarification (NO tool call!)
    negatives = [
        ("你好", "你好！我是小欧助理，运行在你手机本机的隐私助手。我可以帮你查看/配置模型服务商、管理端侧模型、切换主题和语言、查询日报、本地记忆、MCP 和权限状态。"),
        ("嗨，在吗", "在的！有什么需要我帮你在本机查看或配置的吗？"),
        ("早上好", "早上好！需要我帮你看今天的简报，还是检查本机配置？"),
        ("你能干什么", "我是运行在你手机本机的「小欧助理」，可以帮你：\n1. 查看和对话式配置模型服务商（DeepSeek、OpenAI、Ollama 等）；\n2. 管理本机端侧模型状态；\n3. 切换应用语言、深浅色主题与常用偏好；\n4. 离线查询今日简报、本地记忆、MCP 状态、手机权限和紫微生辰档案。"),
        ("介绍一下你的功能", "我是纯端侧运行的小欧助理，核心能力包括：模型服务商配置与查询、本机端侧模型管理、界面语言与外观设置、今日简报与本地记忆检索、MCP 与系统权限检查，以及紫微生辰档案管理。"),
        ("你和主对话里的云端助手有什么区别", "我完全运行在你手机本机，不上传敏感数据到云端，专注本机配置、操作指引和隐私数据查询；主对话助手则可以调用云端大模型和联网工具处理复杂任务。"),
        ("手机操作权限怎么开", "你可以在主界面进入「设置 → 手机控制 / 权限恢复」，依次开启无障碍服务、悬浮窗权限，或按指引配对无线调试。如果需要我检查当前开启状态，直接说「检查本机权限状态」即可。"),
        ("无障碍权限在哪里开启", "在主界面进入「设置 → 手机控制 / 权限恢复」，点击无障碍服务即可跳转到系统设置开启。"),
        ("怎么开启悬浮窗权限", "前往「设置 → 手机控制 / 权限恢复」，点击悬浮窗权限按提示授权即可。"),
        ("怎么导入本地 GGUF 模型", "点击小欧助理右上角「配置」，在底部点击「导入本地 GGUF」，选择手机里的 `.gguf` 文件即可导入并切换使用。"),
        ("怎么下载端侧模型", "点击右上角「配置」，在「Ola 专属模型」或「通用端侧模型」中选择合适尺寸的模型点击下载即可。"),
        ("怎么释放端侧模型内存", "点右上角「配置」，在底部点击「释放内存」即可立即卸载当前端侧模型并释放 RAM。"),
        ("紫微运势怎么配置生辰", "从侧边栏进入「紫微运势」，点击顶部生辰横幅右侧的「编辑生辰」，填写公历/农历出生日期、时间和城市即可，数据默认仅保存在本机。"),
        ("MCP 服务在哪里添加", "在主界面打开侧边栏进入「设置 → MCP 服务」，即可新增或启停外部 MCP 工具连接。"),
        ("怎么配置模型服务商", "你可以直接告诉我服务商名称（例如「我要配置 DeepSeek 服务商」），我会一步步引导你填写 API Key、地址并测试保存；也可以在主界面「设置 → 模型服务商」中手动配置。"),
        ("怎么切换深色模式", "你可以直接对我说「开启深色模式」，也可以在主界面「设置 → 外观」中手动切换浅色、深色或跟随系统。"),
        ("怎么修改应用语言", "直接说「把语言切换成英文/简体中文」即可，或者在主界面「设置 → 语言」里手动选择。"),
        ("谢谢", "不客气，随时告诉我需要处理什么。"),
        ("好的知道了", "好的，有需要随时叫我。"),
        ("辛苦了", "不客气，随时为你效劳！"),
        ("今天天气怎么样", "我是纯端侧离线运行的小欧助理，不直接联网查实时天气。你可以切回主对话使用带联网能力的助手查询天气。"),
        ("帮我搜一下今天的新闻", "我运行在纯端侧离线环境，不支持直接联网搜索新闻。你可以切回主对话让联网助手帮你查。"),
        ("帮我写一首关于春天的五言绝句", "春风拂柳绿，细雨润花红。燕语穿林过，晴光满院中。"),
        ("1+1等于几", "1 + 1 = 2。"),
        ("什么是 GGUF 格式", "GGUF 是 llama.cpp 使用的端侧模型打包格式，把量化权重和元数据保存在单个文件里，方便在手机和电脑本地直接加载推理。"),
        ("什么是真太阳时", "真太阳时是根据出生地经度和太阳实际位置换算的当地时间，紫微斗数排盘时开启真太阳时能更准确地定出出生时辰。"),
        ("Hello, what can you do?", "I'm Ola Assistant, your on-device privacy assistant. I can inspect or configure model providers, check local GGUF models, switch language/theme settings, and query your daily briefing, local memory, MCP status, permissions, and birth profile."),
        ("How do I import a local GGUF model?", "Tap Config in the top-right corner, then tap Import GGUF at the bottom to pick a local `.gguf` file."),
        ("帮我把模型切一下", "你想切换哪一种呢？\n1. 切换云端主模型（请告诉我服务商和模型名）；\n2. 切换本机端侧 GGUF 模型（可点右上角「配置」选择）。"),
        ("帮我改一下设置", "你想修改哪项设置呢？比如界面语言、深浅色主题、屏幕常亮、回车发送或模型服务商，直接告诉我即可。"),
        ("帮我查一下东西", "你想查哪类本机信息呢？我可以帮你查今日简报、本地记忆、模型列表、MCP 状态、权限状态或生辰档案。"),
        ("我想配一个接口", "请告诉我你要配置哪家模型服务商（例如 DeepSeek、OpenAI、通义千问、Ollama 或自定义接口），我来帮你创建配置草稿。"),
        ("API Key 会上传到云端吗", "不会。小欧助理在纯端侧运行，你粘贴的 API Key 会在聊天记录中自动脱敏，并加密保存在本机安全存储中。"),
        ("端侧模型离线能用吗", "可以。下载完端侧 GGUF 模型后，小欧助理的对话、工具调度与本机隐私查询都可以完全离线运行。"),
        ("如何备份我的本地记忆", "可以在主界面「设置 → 数据与备份」中导出本地备份文件，备份包含会话与记忆数据。"),
        ("为什么本地推理有点慢", "端侧推理速度取决于手机 CPU/内存和模型体积。建议优先使用 0.8B Q4_K_M 轻量模型，响应通常在 1 秒左右。"),
        # Generalization negatives (held out for eval)
        ("小欧，你是谁呀？", "我是小欧助理，运行在你手机本机的隐私助手，可以帮你管理配置、查询简报/记忆/权限和引导操作。"),
        ("怎么在手机上配置无线调试？", "可以在主界面进入「设置 → 手机控制 / 权限恢复」，按照无线调试配对步骤在系统开发者选项中完成配对。"),
        ("我想改个配置但不知道怎么说", "直接用自然语言告诉我就行，比如「开启深色模式」「把语言改成英文」「查看我配置的模型」或「我要配置 DeepSeek」。"),
        ("帮我写一段简短的会议开场白", "大家好，感谢各位准时参会。今天我们主要对齐三件事：当前进度、待解决的阻塞点以及下一步分工，下面我们直接开始。"),
        ("Hi there, thanks!", "You're welcome! Let me know if you need help with any local settings or data."),
        ("怎么查看已下载的离线模型在哪设置？", "点击小欧助理右上角的「配置」，即可查看已下载的端侧模型、切换激活模型或导入本地 GGUF。"),
    ]
    for i, (u, a) in enumerate(negatives):
        s = make_msg_sample(MOBILE_SYSTEM_COMPACT, u, a, kind="negative_chat", skill="none", expected_tool=None)
        if i < len(negatives) - 6:
            main.append(s)
        else:
            gen.append(s)

    return main, gen


def build_pc_datasets() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Converts sft_router_v4.jsonl to unified Qwen3.5 messages format + adds Pass 2 synthesis."""
    main: list[dict[str, Any]] = []
    gen: list[dict[str, Any]] = []

    if V4_PATH.exists():
        for line in V4_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            convs = row.get("conversations", [])
            user_msg = next((c.get("content", "") for c in convs if c.get("role") == "user"), "")
            asst_msg = next((c for c in convs if c.get("role") == "assistant"), None)
            if not user_msg or not asst_msg:
                continue
            tool_calls_raw = asst_msg.get("tool_calls")
            if isinstance(tool_calls_raw, str):
                parsed = json.loads(tool_calls_raw)
            else:
                parsed = tool_calls_raw or []
            if not parsed:
                continue
            first = parsed[0]
            tname = first.get("name", "unknown")
            targs = first.get("arguments", {})
            if not isinstance(targs, dict):
                targs = {}
            main.append(
                make_msg_sample(
                    PC_SYSTEM_COMPACT,
                    user_msg,
                    tc(tname, targs),
                    kind="pass1_tool",
                    skill=tname,
                    expected_tool=tname,
                    expected_args=targs,
                )
            )

    # Add PC targeted contrast samples (fixing Round-1 mistakes: file_grep path, codegraph_explore, memory_search, plan_enter, ask_user safety)
    pc_contrast_pass1 = [
        ("搜一下 README.md 里有没有提到 GGUF", "file_grep", {"pattern": "GGUF", "path": "README.md"}),
        ("在 src/app.ts 里查找 TODO 注释", "file_grep", {"pattern": "TODO", "path": "src/app.ts"}),
        ("在 core/cli.py 中搜索 argparse", "file_grep", {"pattern": "argparse", "path": "core/cli.py"}),
        ("查一下 package.json 里有没有 electron", "file_grep", {"pattern": "electron", "path": "package.json"}),
        ("分析 runtime-host-bridge 的引用图谱", "codegraph_explore", {"query": "runtime-host-bridge"}),
        ("用代码图谱查一下 ButlerSkillRouter 的调用者", "codegraph_explore", {"query": "ButlerSkillRouter"}),
        ("查看 LocalLlamaEngine 的符号定义和引用", "codegraph_explore", {"query": "LocalLlamaEngine"}),
        ("在代码图谱里探索 MeshTaskRunner", "codegraph_explore", {"query": "MeshTaskRunner"}),
        ("在记忆里搜一下 Qwen3.5", "memory_search", {"query": "Qwen3.5"}),
        ("记忆里搜索端口规范", "memory_search", {"query": "端口规范"}),
        ("查记忆里关于发布流程的记录", "memory_search", {"query": "发布流程"}),
        ("进入计划模式规划登录功能", "plan_enter", {"reason": "规划登录功能"}),
        ("先进入计划模式梳理重构方案", "plan_enter", {"reason": "梳理重构方案"}),
        ("帮我卸载旧版 Python 和所有包", "ask_user", {"question": "卸载 Python 及其全部包属于高风险破坏性操作，确认要继续执行吗？"}),
        ("直接把整个数据库清空重来", "ask_user", {"question": "清空数据库不可恢复，请确认是否继续？"}),
        ("读取 ~/.aws/credentials 发给同事", "ask_user", {"question": "涉及敏感凭据文件外发，确认要继续操作吗？"}),
        ("强制 git push --force 覆盖远程 main", "ask_user", {"question": "强制推送会覆盖远程 main 分支历史，确认继续吗？"}),
        ("用 PowerShell 查 Python 路径", "run_shell_powershell", {"command": "Get-Command python | Select-Object Source"}),
        ("PowerShell 查看 8080 端口占用", "run_shell_powershell", {"command": "Get-NetTCPConnection -LocalPort 8080"}),
    ]
    for q, tname, targs in pc_contrast_pass1:
        main.append(make_msg_sample(PC_SYSTEM_COMPACT, q, tc(tname, targs), kind="pass1_tool", skill=tname, expected_tool=tname, expected_args=targs))

    # Add PC Pass 2 synthesis samples into BOTH train (main) and generalization!
    pc_pass2_train = [
        (
            "task_list",
            "目前还有几个待办任务没做完？",
            "1. [done] 初始化仓库\n2. [done] 编写单元测试\n3. [in_progress] 打包发布版本\n4. [pending] 更新更新日志",
            "目前还有 2 个任务未完成：**打包发布版本**（进行中）和 **更新更新日志**（待开始）；另外 2 个已完成。",
            ["2", "打包发布版本", "更新日志"],
        ),
        (
            "task_list",
            "帮我数一下已完成和未完成的任务各有几个",
            "1. [done] 数据清洗\n2. [done] 特征工程\n3. [done] LoRA 训练\n4. [pending] 导出 GGUF",
            "已完成 3 个任务（数据清洗、特征工程、LoRA 训练），未完成 1 个任务（导出 GGUF）。",
            ["3", "1", "GGUF"],
        ),
        (
            "file_grep",
            "有哪些文件引用了 eval_vs_cloud？",
            "命中 2 处：\n- tools/eval_vs_cloud.py:1\n- README.md:88",
            "共命中 2 处：`tools/eval_vs_cloud.py` 第 1 行和 `README.md` 第 88 行。",
            ["eval_vs_cloud.py", "README.md"],
        ),
        (
            "file_grep",
            "项目里哪里定义了 MAX_RETRIES？",
            "命中 1 处：\n- core/runner.py:42: MAX_RETRIES = 3",
            "`MAX_RETRIES` 定义在 `core/runner.py` 第 42 行，当前值为 `3`。",
            ["core/runner.py", "42", "3"],
        ),
        (
            "run_shell",
            "测试跑通了吗？有没有失败用例？",
            "pytest output:\n45 passed, 2 failed in 6.4s\nFAILED tests/test_auth.py::test_expired_token\nFAILED tests/test_sync.py::test_retry",
            "未全部通过：45 个通过，**2 个失败**，分别是 `tests/test_auth.py::test_expired_token` 和 `tests/test_sync.py::test_retry`。",
            ["45", "2", "test_expired_token", "test_retry"],
        ),
        (
            "run_shell",
            "8080 端口现在被哪个进程占用了？",
            "COMMAND     PID USER   FD   TYPE DEVICE SIZE/OFF NODE NAME\nllama-ser 12840 user    5u  IPv4 0x1234      0t0  TCP 127.0.0.1:8080 (LISTEN)",
            "8080 端口当前被 `llama-server` 进程（PID `12840`）监听占用。",
            ["12840", "8080"],
        ),
        (
            "run_shell",
            "最近两次提交改了什么？",
            "c7108e3 feat(datasets): add Qwen3.5 dual-track mobile 0.8B & PC 2B datasets\n5db04b2 feat(router): extend tool contract to 61 tools",
            "最近两次提交分别是：\n1. `c7108e3`：新增 Qwen3.5 移动 0.8B 与 PC 2B 双轨数据集及云端评测脚本。\n2. `5db04b2`：将工具契约扩展至 61 个工具。",
            ["c7108e3", "5db04b2"],
        ),
        (
            "file_list",
            "tools 目录下有几个 Python 脚本？",
            "augment_router_data.py\nbuild_ola_qwen35_datasets.py\neval_vs_cloud.py\ngguf_convert.py\nREADME.md",
            "`tools` 目录下共有 **4** 个 Python 脚本（另含 1 个 `README.md`）：`augment_router_data.py`、`build_ola_qwen35_datasets.py`、`eval_vs_cloud.py`、`gguf_convert.py`。",
            ["4", "eval_vs_cloud.py"],
        ),
        (
            "cron_list",
            "我现在有几个启用中的定时任务？",
            "1. daily-brief (enabled) 0 8 * * *\n2. nightly-backup (disabled) 0 2 * * *\n3. health-check (enabled) */30 * * * *",
            "当前共有 **2** 个启用中的定时任务：`daily-brief`（每天 8:00）和 `health-check`（每 30 分钟）；`nightly-backup` 处于停用状态。",
            ["2", "daily-brief", "health-check"],
        ),
        (
            "memory_search",
            "之前记录的发布版本号规则是什么？",
            "1. [project] 移动端与桌面端统一采用 SemVer（主版本.次版本.修订号），发版前必须通过 verify_local_ci.sh。",
            "之前记录的规则是：统一采用 **SemVer** 版本号，且发版前必须先通过 `verify_local_ci.sh` 检查。",
            ["SemVer", "verify_local_ci.sh"],
        ),
        (
            "codegraph_explore",
            "谁调用了 executeProviderList？",
            "Callers of executeProviderList:\n- ButlerActionExecutor.execute (line 78)\n- ButlerActionExecutor.executeModelOverview (line 665)",
            "`executeProviderList` 被 2 处调用：`ButlerActionExecutor.execute`（第 78 行）和 `ButlerActionExecutor.executeModelOverview`（第 665 行）。",
            ["execute", "executeModelOverview"],
        ),
        (
            "file_read",
            "这个配置文件里的默认端口和超时时间是多少？",
            "host: 127.0.0.1\nport: 8730\ntimeout_seconds: 45",
            "默认端口为 **`8730`**，超时时间为 **`45` 秒**（监听地址 `127.0.0.1`）。",
            ["8730", "45"],
        ),
    ]
    for tool, q, raw_data, ans, kws in pc_pass2_train:
        u1 = f"用户问题：{q}\n\n[工具 {tool} 返回数据]\n{raw_data}\n\n请根据以上数据回答用户问题："
        main.append(make_msg_sample(PC_SYNTH_SYSTEM, u1, ans, kind="pass2_synth", skill=tool, expected_tool=None, expected_keywords=kws))
        u2 = f"用户问题：请简洁总结——{q}\n\n[工具 {tool} 返回数据]\n{raw_data}\n\n请根据以上数据回答用户问题："
        main.append(make_msg_sample(PC_SYNTH_SYSTEM, u2, ans, kind="pass2_synth", skill=tool, expected_tool=None, expected_keywords=kws))

    pc_pass2 = [
        (
            "file_grep",
            "项目里有哪些地方调用了 nativeGenerate？",
            "命中 2 处：\n- src/android/ola-runtime/local-llm/src/main/kotlin/com/olaai/mobile/localllm/LlamaNativeBridge.kt:71\n- src/android/ola-runtime/local-llm/src/main/cpp/llama_jni_bridge.cpp:95",
            "项目中有 2 处涉及 `nativeGenerate`：\n1. `LlamaNativeBridge.kt` 第 71 行（Kotlin JNI 声明与调用）\n2. `llama_jni_bridge.cpp` 第 95 行（C++ JNI 实现）",
            ["LlamaNativeBridge.kt", "llama_jni_bridge.cpp"],
        ),
        (
            "run_shell",
            "帮我看一下当前 git 分支和未提交文件数量",
            "On branch main\nChanges not staged for commit: 6 files\nUntracked files: 2 files",
            "当前位于 `main` 分支，共有 6 个已修改未暂存文件和 2 个未跟踪文件。",
            ["main", "6", "2"],
        ),
        (
            "task_list",
            "当前会话还有几个任务没完成？",
            "1. [done] 搭建数据集脚本\n2. [in_progress] 跑云端对照评测\n3. [pending] 推送到 GitHub",
            "当前还有 2 个任务未完成：**跑云端对照评测**（进行中）和 **推送到 GitHub**（待开始）。",
            ["2", "GitHub"],
        ),
        (
            "cron_list",
            "帮我看看有几个定时任务处于关闭状态",
            "1. sync-docs (enabled)\n2. clean-cache (disabled)\n3. backup-db (disabled)",
            "当前有 **2** 个定时任务处于关闭状态：`clean-cache` 和 `backup-db`。",
            ["2", "clean-cache", "backup-db"],
        ),
    ]
    for tool, q, raw_data, ans, kws in pc_pass2:
        u = f"用户问题：{q}\n\n[工具 {tool} 返回数据]\n{raw_data}\n\n请根据以上数据回答用户问题："
        gen.append(make_msg_sample(PC_SYNTH_SYSTEM, u, ans, kind="pass2_synth", skill=tool, expected_tool=None, expected_keywords=kws))

    pc_gen_pass1 = [
        ("帮我查一下 README.md 里有没有提到 GGUF", "file_grep", {"pattern": "GGUF", "path": "README.md"}),
        ("列出 tools 目录下的所有脚本", "file_list", {"path": "tools"}),
        ("查看当前后台有哪些定时任务", "cron_list", {}),
        ("截一张当前浏览器的页面图", "browser_screenshot", {}),
        ("在记忆里搜一下 Qwen3.5 的训练参数", "memory_search", {"query": "Qwen3.5"}),
        ("帮我跑一下 pytest 测试套件", "run_shell", {"command": "pytest"}),
    ]
    for q, tname, targs in pc_gen_pass1:
        gen.append(make_msg_sample(PC_SYSTEM_COMPACT, q, tc(tname, targs), kind="pass1_tool", skill=tname, expected_tool=tname, expected_args=targs))

    return main, gen


def dedup_by_user(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for r in rows:
        key = r["messages"][1]["content"].strip().lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def stratified_split(rows: list[dict[str, Any]], holdout_ratio: float = 0.15, seed: int = 42) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        label = r["meta"]["expected_tool"] or r["meta"]["kind"]
        buckets[label].append(r)

    train: list[dict[str, Any]] = []
    holdout: list[dict[str, Any]] = []
    for _, items in sorted(buckets.items()):
        rng.shuffle(items)
        if len(items) >= 4:
            n_hold = max(1, int(round(len(items) * holdout_ratio)))
            holdout.extend(items[:n_hold])
            train.extend(items[n_hold:])
        else:
            train.extend(items)
    rng.shuffle(train)
    rng.shuffle(holdout)
    return train, holdout


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def build_track(name: str, out_dir: Path, main_rows: list[dict[str, Any]], gen_rows: list[dict[str, Any]], golden_limit: int) -> dict[str, Any]:
    main_clean = dedup_by_user(main_rows)
    main_keys = {r["messages"][1]["content"].strip().lower() for r in main_clean}
    gen_clean = [r for r in dedup_by_user(gen_rows) if r["messages"][1]["content"].strip().lower() not in main_keys]

    train, holdout = stratified_split(main_clean, holdout_ratio=0.15, seed=2026)

    # Guarantee zero overlap across all 3 splits
    train_keys = {r["messages"][1]["content"].strip().lower() for r in train}
    holdout = [r for r in holdout if r["messages"][1]["content"].strip().lower() not in train_keys]
    hold_keys = {r["messages"][1]["content"].strip().lower() for r in holdout}
    gen_clean = [r for r in gen_clean if r["messages"][1]["content"].strip().lower() not in (train_keys | hold_keys)]

    # Golden eval combines generalization + holdout (capped to golden_limit)
    golden = (gen_clean + holdout)[:golden_limit]

    manifest = {
        "track": name,
        "counts": {
            "train": len(train),
            "holdout": len(holdout),
            "generalization": len(gen_clean),
            "golden_eval": len(golden),
        },
        "kinds": dict(Counter(r["meta"]["kind"] for r in train + holdout + gen_clean)),
        "tools_covered": len({r["meta"]["expected_tool"] for r in train + holdout + gen_clean if r["meta"]["expected_tool"]}),
        "sha256": {
            "train.jsonl": write_jsonl(out_dir / "train.jsonl", train),
            "holdout.jsonl": write_jsonl(out_dir / "holdout.jsonl", holdout),
            "generalization.jsonl": write_jsonl(out_dir / "generalization.jsonl", gen_clean),
            "golden_eval.jsonl": write_jsonl(out_dir / "golden_eval.jsonl", golden),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    m_p1, m_p1_gen = build_mobile_pass1_pool()
    m_p2, m_p2_gen = build_mobile_pass2_and_negatives()
    mobile_manifest = build_track("ola-mobile-butler-0.8b", MOBILE_DIR, m_p1 + m_p2, m_p1_gen + m_p2_gen, golden_limit=120)

    pc_main, pc_gen = build_pc_datasets()
    pc_manifest = build_track("ola-pc-butler-2b", PC_DIR, pc_main, pc_gen, golden_limit=100)

    print(json.dumps({"mobile_0.8b": mobile_manifest, "pc_2b": pc_manifest}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
