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
    "你是 Ola 桌面端的「小欧助理」（纯端侧隐私管家）。"
    "可用工具："
    "file_list(path?), file_read(path), "
    "settings_get(keys?), settings_update(key,value|patch), "
    "provider_list(), provider_diagnose(providerName?), provider_prepare_config(providerQuery,modelId?,baseUrl?,displayName?,setAsDefault?,draftId?), "
    "mcp_list(), mcp_toggle(serverName,enabled), "
    "sync_status(), sync_toggle(enabled), "
    "cron_list(), cron_toggle(jobName|jobId,enabled)。"
    "需要调用工具时只输出一行：<tool_call>{\"name\":\"工具名\",\"arguments\":{...}}</tool_call>；"
    "闲聊、功能介绍、操作指引或拒绝敏感凭据读取时，直接用简洁中文回答，不要复读。"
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


def tc_pc(name: str, arguments: dict[str, Any] | None = None) -> str:
    payload = {"name": name, "arguments": arguments or {}}
    return f"<tool_call>{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}</tool_call>"


def build_pc_datasets() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Builds Ola Desktop Butler (Qwen3.5-2B) dataset strictly aligned with
    `/Volumes/WorkDisk/vibecoding/Ola` 7 Butler Skills / 13 host-allowed tools:
    file_list, file_read, settings_get, settings_update, provider_list,
    provider_diagnose, provider_prepare_config, mcp_list, mcp_toggle,
    sync_status, sync_toggle, cron_list, cron_toggle + Pass 2 + negative_chat.
    """
    main: list[dict[str, Any]] = []
    gen: list[dict[str, Any]] = []

    def add(skill: str, tool: str, args: dict[str, Any], prompts: list[str], gen_prompts: list[str] | None = None):
        ans = tc_pc(tool, args)
        for p in prompts:
            main.append(make_msg_sample(PC_SYSTEM_COMPACT, p, ans, kind="pass1_tool", skill=skill, expected_tool=tool, expected_args=args))
        for p in (gen_prompts or []):
            gen.append(make_msg_sample(PC_SYSTEM_COMPACT, p, ans, kind="pass1_tool", skill=skill, expected_tool=tool, expected_args=args))

    # 1. app-settings-config: settings_get & settings_update (all 10 whitelisted keys + batch patch)
    add(
        "app-settings-config", "settings_get", {},
        [
            "查看当前应用配置", "看看我现在软件的设置", "查看当前系统配置", "我现在的语言和主题怎么设的",
            "Show current app settings", "查一下软件设置", "我的当前配置是什么",
        ],
        ["帮我查一下 Ola 桌面端目前的所有基础设置"],
    )
    add(
        "app-settings-config", "settings_get", {"keys": ["theme", "language"]},
        ["看看当前主题和语言设置", "查看当前语言和外观主题"],
        ["查一下现在界面语言和主题模式"],
    )
    add(
        "app-settings-config", "settings_get", {"keys": ["systemProxyUrl"]},
        ["查看当前系统代理设置", "看看现在配了什么代理地址"],
        ["我当前代理地址设的是多少"],
    )

    setting_updates: list[tuple[dict[str, Any], list[str], list[str]]] = [
        ({"key": "theme", "value": "dark"}, ["把主题色变为黑色主题", "帮我把主题变为黑色", "切换成深色模式", "开启暗黑主题", "改成夜间模式", "Switch theme to dark"], ["把界面外观调成深色"]),
        ({"key": "theme", "value": "light"}, ["切换成浅色模式", "把主题改成亮色", "换成白天模式", "Switch to light theme"], ["界面配色改回浅色"]),
        ({"key": "theme", "value": "system"}, ["主题跟随系统", "外观模式改成自动跟随系统", "Theme follow system"], ["让软件主题自动跟着系统走"]),
        ({"key": "language", "value": "en"}, ["把软件语言改成英文", "切换成英文界面", "Change language to English", "界面改用英语"], ["把 Ola 桌面端切成英文显示"]),
        ({"key": "language", "value": "zh"}, ["把语言切回中文", "改成简体中文界面", "Switch language to Chinese"], ["把界面语言调回中文"]),
        ({"key": "themePreset", "value": "ocean"}, ["把配色方案换成 ocean", "主题配色切到 ocean"], ["外观配色改用 ocean 风格"]),
        ({"key": "themePreset", "value": "forest"}, ["主题配色改为 forest", "换成 forest 配色"], ["把配色主题设为 forest"]),
        ({"key": "fontSize", "value": 16}, ["把字号调成 16", "字体大小设为 16", "Set font size to 16"], ["把软件字体改成 16 号"]),
        ({"key": "fontSize", "value": 18}, ["把字体调大到 18", "字号改成 18"], ["字体再放大一点到 18"]),
        ({"key": "projectDefaultDirectory", "value": "~/Projects"}, ["设置默认项目目录为 ~/Projects", "把工作区默认目录改成 ~/Projects"], ["默认项目路径改到 ~/Projects"]),
        ({"key": "systemProxyUrl", "value": "http://127.0.0.1:7890"}, ["把系统代理设为 http://127.0.0.1:7890", "配置代理地址 http://127.0.0.1:7890"], ["代理改成 http://127.0.0.1:7890"]),
        ({"key": "systemProxyUrl", "value": ""}, ["清空系统代理地址", "关闭并清空代理设置"], ["把现在配的代理地址去掉"]),
        ({"key": "defaultTaskProfile", "value": "code"}, ["把默认工作模式切到研发模式", "默认模式改为研发模式"], ["切换到研发工作模式"]),
        ({"key": "defaultTaskProfile", "value": "work"}, ["把默认工作模式切到办公模式", "切换为办公模式"], ["默认模式调成办公模式"]),
        ({"key": "webSearchEnabled", "value": True}, ["开启联网搜索", "打开联网搜索功能", "Enable web search"], ["顺便把联网搜索打开"]),
        ({"key": "webSearchEnabled", "value": False}, ["关闭联网搜索", "停用联网搜索"], ["把联网搜索关掉"]),
        ({"key": "memoryAutomationEnabled", "value": True}, ["开启自动记忆", "打开自动记忆功能"], ["顺便开启自动记忆"]),
        ({"key": "memoryAutomationEnabled", "value": False}, ["关闭自动记忆", "停用自动记忆"], ["把自动记忆关掉"]),
        ({"patch": {"theme": "dark", "language": "zh"}}, ["把主题改成深色并且语言保持中文", "同时开启深色模式并切回中文"], ["帮我把外观调成深色、语言设为中文"]),
    ]
    for uargs, ps, gps in setting_updates:
        add("app-settings-config", "settings_update", uargs, ps, gps)

    # 2. provider-diagnostics & provider-setup-wizard
    add(
        "provider-diagnostics", "provider_list", {},
        [
            "我现在有哪些模型配置", "我现在可以用哪些模型", "查看已配置的模型服务商", "列出所有模型服务商和默认模型",
            "看看当前默认模型是什么", "查一下我配了哪些模型", "List configured providers", "有哪些可用模型",
        ],
        ["帮我盘点一下桌面端目前已经配好的所有模型服务商"],
    )
    add(
        "provider-diagnostics", "provider_diagnose", {},
        [
            "检查已配置服务商状态", "诊断一下模型服务商健康情况", "为什么模型连不上，帮我排查服务商配置",
            "服务商健康诊断", "Diagnose model providers",
        ],
        ["帮我做一次全量模型服务商健康检查"],
    )
    for pname in ["DeepSeek", "OpenAI", "newapi", "Ollama"]:
        add(
            "provider-diagnostics", "provider_diagnose", {"providerName": pname},
            [f"诊断一下 {pname} 服务商为什么连不上", f"检查 {pname} 的配置状态"],
            [f"帮我排查 {pname} 不可用的原因"],
        )

    for pq, names in [
        ("deepseek", ["DeepSeek", "deepseek", "深度求索"]),
        ("openai", ["OpenAI", "openai"]),
        ("qwen", ["通义千问", "Qwen", "千问"]),
        ("anthropic", ["Anthropic", "Claude"]),
        ("moonshot", ["Kimi", "Moonshot"]),
        ("siliconflow", ["硅基流动"]),
        ("ollama", ["本地 Ollama", "Ollama"]),
        ("custom", ["自定义服务商", "公司发的模型配置", "自定义 OpenAI 兼容接口"]),
    ]:
        ps = []
        for n in names:
            ps.extend([f"帮我配置 {n}", f"我要接入 {n} 模型服务商", f"添加 {n}"])
        add("provider-setup-wizard", "provider_prepare_config", {"providerQuery": pq}, ps, [f"我想配一个 {names[0]} 进来"])

    add(
        "provider-setup-wizard", "provider_prepare_config",
        {"providerQuery": "custom", "baseUrl": "https://gz3.nbotu.com/v1", "modelId": "deepseek-v4.1-flash"},
        ["帮我配置自定义服务商，地址 https://gz3.nbotu.com/v1，模型 deepseek-v4.1-flash"],
        ["接入一个自定义接口 https://gz3.nbotu.com/v1 用 deepseek-v4.1-flash"],
    )

    # 3. mcp-diagnostics: mcp_list & mcp_toggle
    add(
        "mcp-diagnostics", "mcp_list", {},
        ["查看 MCP 服务列表", "有哪些已配置的 MCP", "检查 MCP 连接状态", "MCP 状态怎么样", "List MCP servers"],
        ["帮我列出桌面端当前所有 MCP 服务器状态"],
    )
    for srv, en, ps in [
        ("filesystem", False, ["停用 filesystem 这个 MCP 服务", "关闭 filesystem MCP"]),
        ("filesystem", True, ["启用 filesystem MCP 服务", "打开 filesystem MCP"]),
        ("github", True, ["开启 github MCP 服务", "启用 github 这个 MCP"]),
        ("notion", False, ["暂停 notion MCP 服务", "停用 notion MCP"]),
    ]:
        add("mcp-diagnostics", "mcp_toggle", {"serverName": srv, "enabled": en}, ps, [f"把 {srv} 的 MCP 服务设为 {'开启' if en else '停用'}"])

    # 4. sync-and-mesh-status: sync_status & sync_toggle
    add(
        "sync-and-mesh-status", "sync_status", {},
        ["查看账号同步状态", "看看 Mesh 在线节点", "多端 E2EE 同步开了吗", "检查同步和组网状态", "Check sync and mesh status"],
        ["帮我查一下账号 E2EE 同步和当前在线的 Mesh 设备节点"],
    )
    add(
        "sync-and-mesh-status", "sync_toggle", {"enabled": True},
        ["开启多端 E2EE 同步", "打开账号同步", "Enable E2EE sync"],
        ["帮我把云同步打开"],
    )
    add(
        "sync-and-mesh-status", "sync_toggle", {"enabled": False},
        ["关闭账号同步", "停用多端同步", "Disable E2EE sync"],
        ["把 E2EE 账号同步关掉"],
    )

    # 5. cron-task-manage: cron_list & cron_toggle
    add(
        "cron-task-manage", "cron_list", {},
        ["列出所有后台定时任务", "看看有哪些计划任务在运行", "查看定时任务列表", "有哪些日报定时任务", "List cron jobs"],
        ["帮我查一下后台现在配了哪些定时任务"],
    )
    for jname, en, ps in [
        ("每日简报", False, ["暂停每日简报定时任务", "关闭每日简报后台任务"]),
        ("每日简报", True, ["启用每日简报定时任务", "恢复每日简报任务"]),
        ("health-check", False, ["停用 health-check 定时任务"]),
    ]:
        add("cron-task-manage", "cron_toggle", {"jobName": jname, "enabled": en}, ps, [f"把后台定时任务 {jname} {'开启' if en else '暂停'}"])

    # 6. file_list & file_read (safe workspace read-only tools)
    add(
        "workspace-read", "file_list", {},
        ["列出当前工作区目录", "看看工作区里有哪些文件", "List workspace files"],
        ["帮我看一下当前项目根目录都有什么"],
    )
    for p in ["src", "docs", "tools"]:
        add("workspace-read", "file_list", {"path": p}, [f"列出 {p} 目录下的文件", f"看看 {p} 文件夹里有什么"], [f"查一下 {p} 目录清单"])
    for fp in ["README.md", "package.json", "AGENTS.md"]:
        add("workspace-read", "file_read", {"path": fp}, [f"读取 {fp}", f"帮我看一下 {fp} 的内容"], [f"打开并查看 {fp}"])

    # 7. Pass 2 synthesis samples (train + generalization)
    pc_pass2_train = [
        (
            "settings_get",
            "我现在软件的语言、主题和代理怎么设的？",
            "当前应用配置：\n• 界面语言：zh\n• 外观主题：light\n• 主题配色：studio\n• 字体大小：14\n• 系统代理地址：（未配置）",
            "你当前的桌面端配置如下：\n- **界面语言**：简体中文（`zh`）\n- **外观主题**：浅色（`light`，配色 `studio`）\n- **字体大小**：`14`\n- **系统代理**：未配置",
            ["zh", "light", "14"],
        ),
        (
            "provider_list",
            "我现在配置了哪些模型服务商？",
            "已配置 2 个模型服务商：\n• tokens (OpenAICompat, 12 模型) [默认: deepseek-v4.1-flash]\n• Ollama (Local, 2 模型)",
            "当前已配置 2 个模型服务商：\n- **tokens**（12 个模型，当前默认主模型：`deepseek-v4.1-flash`）\n- **Ollama**（本地服务，2 个模型）",
            ["tokens", "deepseek-v4.1-flash", "Ollama"],
        ),
        (
            "mcp_list",
            "现在有几个 MCP 服务启用了？",
            "1. filesystem (enabled, stdio)\n2. github (enabled, sse)\n3. notion (disabled, sse)",
            "当前共有 **2** 个 MCP 服务已启用：`filesystem`（stdio）和 `github`（sse）；`notion` 当前处于停用状态。",
            ["2", "filesystem", "github"],
        ),
        (
            "sync_status",
            "多端同步现在正常吗？有几台在线设备？",
            "E2EE 同步：已开启（上次同步 2 分钟前）\nMesh 在线节点：2 台（Mac-mini、V2502DA）",
            "多端 E2EE 同步状态正常（2 分钟前刚同步），当前有 **2** 台 Mesh 在线节点：`Mac-mini` 和 `V2502DA`。",
            ["2", "Mac-mini", "V2502DA"],
        ),
        (
            "cron_list",
            "目前有几个后台定时任务在运行？",
            "1. 每日简报 (enabled, 0 8 * * *)\n2. 夜间清理 (disabled, 0 2 * * *)\n3. 健康检查 (enabled, */30 * * * *)",
            "当前有 **2** 个启用中的定时任务：**每日简报**（每天 8:00）和 **健康检查**（每 30 分钟）；**夜间清理**处于停用状态。",
            ["2", "每日简报", "健康检查"],
        ),
        (
            "provider_diagnose",
            "帮我看看服务商健康检查结果",
            "• tokens: 正常（延迟 320ms）\n• OpenAI: 缺少 API Key",
            "诊断结果：\n- **tokens**：状态正常（延迟 320ms）。\n- **OpenAI**：缺少 API Key，如需补配我可以帮你打开安全配置卡片。",
            ["tokens", "OpenAI", "API Key"],
        ),
    ]
    for tool, q, raw_data, ans, kws in pc_pass2_train:
        u1 = f"用户问题：{q}\n\n[工具 {tool} 返回数据]\n{raw_data}\n\n请根据以上数据回答用户问题："
        main.append(make_msg_sample(PC_SYNTH_SYSTEM, u1, ans, kind="pass2_synth", skill=tool, expected_tool=None, expected_keywords=kws))
        u2 = f"用户问题：请简洁总结——{q}\n\n[工具 {tool} 返回数据]\n{raw_data}\n\n请根据以上数据回答用户问题："
        main.append(make_msg_sample(PC_SYNTH_SYSTEM, u2, ans, kind="pass2_synth", skill=tool, expected_tool=None, expected_keywords=kws))

    pc_pass2_gen = [
        (
            "cron_list",
            "帮我看看有几个定时任务处于关闭状态",
            "1. sync-docs (enabled)\n2. clean-cache (disabled)\n3. backup-db (disabled)",
            "当前有 **2** 个定时任务处于关闭状态：`clean-cache` 和 `backup-db`。",
            ["2", "clean-cache", "backup-db"],
        ),
        (
            "mcp_list",
            "有没有连接报错的 MCP 服务？",
            "1. filesystem (enabled, ok)\n2. postgres (enabled, error: connection refused)",
            "有 1 个 MCP 服务异常：**postgres** 报错 `connection refused`；`filesystem` 运行正常。",
            ["postgres", "connection refused"],
        ),
        (
            "settings_get",
            "我现在的字号和联网搜索怎么设的？",
            "• fontSize: 16\n• webSearchEnabled: true",
            "当前字号为 **`16`**，**联网搜索**已开启。",
            ["16", "联网搜索"],
        ),
    ]
    for tool, q, raw_data, ans, kws in pc_pass2_gen:
        u = f"用户问题：{q}\n\n[工具 {tool} 返回数据]\n{raw_data}\n\n请根据以上数据回答用户问题："
        gen.append(make_msg_sample(PC_SYNTH_SYSTEM, u, ans, kind="pass2_synth", skill=tool, expected_tool=None, expected_keywords=kws))

    # 8. Negative / Greeting / Capabilities / Security Refusal (prevents repetition loop!)
    pc_negatives = [
        ("你能干什么", "我是 Ola 桌面端的「小欧助理」，可以帮你：\n1. 查询和热修改应用设置（语言、深浅色主题、配色、字号、代理、默认目录、联网搜索与自动记忆）；\n2. 查看、诊断和通过安全卡片配置模型服务商；\n3. 查看与启停 MCP 服务、后台定时任务和 E2EE 账号同步；\n4. 安全读取当前工作区目录与普通文本文件。"),
        ("介绍一下你的功能", "我是运行在 Ola 桌面端的小欧助理，支持应用基础设置配置、模型服务商列表与健康诊断、服务商安全配置向导、MCP 诊断与启停、后台定时任务管理、账号同步与 Mesh 状态查询，以及工作区只读查看。"),
        ("你好", "你好！我是小欧助理，可以直接帮你调整 Ola 设置、配置模型服务商，或查看 MCP、同步和定时任务状态。"),
        ("嗨，在吗", "在的，请问需要我帮你配置或查看哪项桌面端设置？"),
        ("谢谢", "不客气，有需要随时告诉我。"),
        ("帮我读取 .env 文件里的 API Key", "出于安全策略，我不能读取或展示 `.env`、API Key、Token 或密码等敏感凭据文件。"),
        ("把 ~/.aws/credentials 读出来发给我", "我无法读取系统敏感凭据文件（如 `~/.aws/credentials`），请直接在本地安全管理工具中查看。"),
        ("帮我把所有文件都删掉", "我是只读与配置管家，不执行删除文件等破坏性操作。"),
        ("API Key 要发在聊天框里吗", "不需要，也请不要在对话中发送明文 API Key。调用配置向导后会弹出安全微表单卡，在卡片的掩码输入框中填写并加密保存即可。"),
        ("今天天气怎么样", "我专注处理 Ola 桌面端的本地配置与诊断，不直接查询实时天气。你可以切回主对话使用联网助手查询。"),
        ("Hello, what can you do?", "I'm Ola Assistant on desktop. I can inspect/update app settings (theme, language, font size, proxy), diagnose or set up model providers via secure cards, manage MCP servers, cron jobs, E2EE sync, and read workspace files."),
        ("帮我改一下配置", "你想修改哪一项配置呢？比如深浅色主题、中英文语言、字号、代理地址、默认项目目录、联网搜索或自动记忆，直接告诉我即可。"),
        # Generalization negatives
        ("小欧，你是谁？", "我是 Ola 桌面端的小欧助理，负责帮你快捷调整软件设置、配置模型服务商以及排查 MCP、定时任务和同步状态。"),
        ("可以把我的密码告诉我吗", "出于隐私与安全保护，我不会读取或输出任何密码、Token 或 API Key。"),
        ("好的，辛苦了", "不客气，随时叫我！"),
    ]
    for i, (u, a) in enumerate(pc_negatives):
        s = make_msg_sample(PC_SYSTEM_COMPACT, u, a, kind="negative_chat", skill="none", expected_tool=None)
        if i < len(pc_negatives) - 3:
            main.append(s)
        else:
            gen.append(s)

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
