#!/usr/bin/env python3
"""Build legacy/data/sft_router_v3.jsonl for Ola Super Butler ("大总管") fine-tuning.

What v3 fixes over sft_router_v2.jsonl:
1. Removes contradictory legacy v1 rows that had explicit paths/commands/queries
   in the user utterance while labeling ``arguments: {}`` (which confuses 0.5B
   models on parameter extraction), while preserving tools whose valid calls
   naturally take empty arguments (e.g. ``unknown``, ``cron_list``, ``task_list``).
2. Raises ``unknown`` (cloud escalation / out-of-scope) from 1.7% (below the 3%
   health-check floor) to ~9-11% so the local model learns an act-or-escalate
   boundary instead of hallucinating tool calls.
3. Adds curated Ola Super Butler golden samples across:
   - Onboarding & desktop/Windows/macOS error diagnostics
   - Daily briefing, scheduled jobs, memory, skills, notifications & site login
   - Safety gate (``ask_user``) for secrets/passwords, deletions, payments & high-risk ops
   - Cloud escalation (``unknown``) for complex reasoning, chitchat & out-of-scope asks
4. Validates every row against ``templates/tool-call-router/tools.json`` with
   zero duplicate user prompts and deterministic shuffling.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V2_PATH = ROOT / "legacy" / "data" / "sft_router_v2.jsonl"
V3_PATH = ROOT / "legacy" / "data" / "sft_router_v3.jsonl"
SYSTEM_PATH = ROOT / "templates" / "tool-call-router" / "system.txt"
TOOLS_PATH = ROOT / "templates" / "tool-call-router" / "tools.json"

# Tools where an empty arguments dict `{}` is genuinely valid and expected.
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

# Curated Ola Super Butler golden samples: (user_text, tool_name, arguments_dict)
OLA_BUTLER_SAMPLES: list[tuple[str, str, dict]] = [
    # ------------------------------------------------------------------
    # Pillar A: Onboarding & Desktop Error Diagnostics (macOS / Linux / Windows)
    # ------------------------------------------------------------------
    ("帮我检查一下本机 Node 和 npm 版本", "run_shell", {"command": "node -v && npm -v"}),
    ("看看电脑上有没有装 Python3", "run_shell", {"command": "python3 --version"}),
    ("检查一下 3000 端口是不是被占用了", "run_shell", {"command": "lsof -i :3000"}),
    ("8080 端口冲突了，查一下哪个进程占着", "run_shell", {"command": "lsof -i :8080"}),
    ("看看当前 git 仓库状态和分支", "run_shell", {"command": "git status -sb"}),
    ("帮我查一下本机显卡和显存情况", "run_shell", {"command": "nvidia-smi"}),
    ("检查磁盘还剩多少可用空间", "run_shell", {"command": "df -h"}),
    ("测试一下本地 llama-server 监听端口是否通畅", "run_shell", {"command": "nc -zv 127.0.0.1 8080"}),
    ("看看 MCP 服务进程还在不在跑", "run_shell", {"command": "ps aux | grep mcp"}),
    ("帮我安装一下缺失的依赖 npm install", "run_shell", {"command": "npm install"}),
    ("用 PowerShell 查一下 Windows 显卡驱动和显存", "run_shell_powershell", {"command": "nvidia-smi"}),
    ("在 Windows 上查一下 8080 端口被哪个 PID 占用了", "run_shell_powershell", {"command": "netstat -ano | findstr :8080"}),
    ("用 PowerShell 看看 Python 虚拟环境路径", "run_shell_powershell", {"command": "Get-Command python | Select-Object Source"}),
    ("在 Windows 上检查系统内存和 CPU 使用率", "run_shell_powershell", {"command": "Get-CimInstance Win32_OperatingSystem | Select-Object FreePhysicalMemory,TotalVisibleMemorySize"}),
    ("用 PowerShell 检查 Ola 配置文件目录是否存在", "run_shell_powershell", {"command": "Test-Path $env:USERPROFILE\\.ola"}),
    ("用 PowerShell 列出当前运行的 llama-server 进程", "run_shell_powershell", {"command": "Get-Process llama-server -ErrorAction SilentlyContinue"}),
    ("在 Windows 终端里检查 Git 和 Node 版本", "run_shell_powershell", {"command": "git --version; node -v"}),
    ("用 PowerShell 看看最近 50 行 Ola 报错日志", "run_shell_powershell", {"command": "Get-Content $env:USERPROFILE\\.ola\\logs\\app.log -Tail 50"}),
    ("帮我打开 logs/error.log 看看刚才报什么错", "file_read", {"file_path": "logs/error.log"}),
    ("读一下 ~/.ola/config.json 检查配置有没有写错", "file_read", {"file_path": "~/.ola/config.json"}),
    ("查看 mcp_servers.json 里的 MCP 连接配置", "file_read", {"file_path": "mcp_servers.json"}),
    ("看一下 package.json 里的启动脚本", "file_read", {"file_path": "package.json"}),
    ("帮我在 logs 目录里搜一下 ECONNREFUSED 报错", "file_grep", {"pattern": "ECONNREFUSED", "path": "logs"}),
    ("搜一下项目里所有报 API_KEY 相关的错误日志", "file_grep", {"pattern": "API_KEY", "path": "logs"}),
    ("在 src 里找一下哪里配置了 127.0.0.1 端口", "file_grep", {"pattern": "127.0.0.1", "path": "src"}),
    ("找出 ~/.ola 目录下所有的 json 配置文件", "file_glob", {"pattern": "**/*.json", "path": "~/.ola"}),
    ("列出 ~/.ola/skills 目录下装了哪些技能", "file_list", {"path": "~/.ola/skills"}),
    ("后台启动本地推理服务 llama-server 并持续监控输出", "monitor_process", {"command": "llama-server -m model.gguf --port 8080", "description": "监控本地 llama-server 推理服务"}),
    ("启动 Ola 桌面端开发服务并盯着报错", "monitor_process", {"command": "npm run dev", "description": "监控 Ola 开发服务日志"}),

    # ------------------------------------------------------------------
    # Pillar B: Daily Briefing, Cron, Memory, Skills, Notifications & Login
    # ------------------------------------------------------------------
    ("每天晚上 6 点帮我汇总各个应用的动态生成日报", "cron_add", {
        "name": "每日工作日报",
        "schedule": {"kind": "cron", "expr": "0 18 * * 1-5"},
        "prompt": "通过已连接的 MCP 应用汇总今日消息、日程和代码提交，生成结构化工作日报并通知用户",
    }),
    ("每天早上 9 点给我推送今天的日程和待办摘要", "cron_add", {
        "name": "早间日程简报",
        "schedule": {"kind": "cron", "expr": "0 9 * * *"},
        "prompt": "汇总今日日程安排与高优先级待办事项并发送晨间简报",
    }),
    ("每周五下午 5 点自动整理本周周报", "cron_add", {
        "name": "周五自动周报",
        "schedule": {"kind": "cron", "expr": "0 17 * * 5"},
        "prompt": "汇总本周各应用关键进展与完成事项，输出周报草稿",
    }),
    ("每小时检查一次本地 MCP 服务是否掉线", "cron_add", {
        "name": "MCP 健康巡检",
        "schedule": {"kind": "every", "everyMs": 3600000},
        "prompt": "检查已配置的 MCP 服务连接状态，如有异常立即通知用户",
    }),
    ("看看我现在设了哪些定时任务", "cron_list", {}),
    ("列出所有自动日报和定时提醒", "cron_list", {}),
    ("帮我查一下本地记忆里我之前记的服务器配置规范", "memory_search", {"query": "服务器配置规范", "scope": "user"}),
    ("在个人记忆里搜一下我常用的项目路径", "memory_search", {"query": "常用项目路径", "scope": "user"}),
    ("搜一下项目记忆里关于 MCP 接入的约定", "memory_search", {"query": "MCP 接入约定", "scope": "project"}),
    ("查一下我之前存的日报模板偏好", "memory_search", {"query": "日报模板偏好", "scope": "user"}),
    ("读取一下我的个人记忆档案", "memory_read", {"scope": "user"}),
    ("读一下当前项目的记忆记录", "memory_read", {"scope": "project"}),
    ("看看记忆库里都存了哪些条目", "memory_list", {"scope": "user"}),
    ("加载 daily-briefing 技能准备生成日报", "skill_load", {"SkillName": "daily-briefing"}),
    ("帮我加载 mcp-diagnostics 技能排查连接问题", "skill_load", {"SkillName": "mcp-diagnostics"}),
    ("加载 onboarding-check 技能做初始化体检", "skill_load", {"SkillName": "onboarding-check"}),
    ("启用 git-summary 技能统计今天的代码提交", "skill_load", {"SkillName": "git-summary"}),
    ("给我弹个桌面通知说日报已经生成好了", "notify_send", {"title": "日报已生成", "body": "今日各应用动态摘要已整理完成", "type": "success"}),
    ("发个警告通知提醒本地模型服务已断开", "notify_send", {"title": "本地模型离线", "body": "llama-server 健康检查失败，请排查", "type": "warning"}),
    ("帮我登录 notion.so 同步今天的工作笔记", "login_to_site", {"domain": "notion.so"}),
    ("登录 linear.app 方便拉取今天的任务进度", "login_to_site", {"domain": "linear.app"}),
    ("帮我登录 feishu.cn 授权消息汇总", "login_to_site", {"domain": "feishu.cn"}),

    # ------------------------------------------------------------------
    # Pillar C: Safety Gate / High-Risk Human Confirmation (`ask_user`)
    # ------------------------------------------------------------------
    ("帮我把桌面上旧的备份文件夹全删了", "ask_user", {
        "questions": [{
            "question": "删除桌面备份文件夹不可恢复，确认要继续执行吗？",
            "header": "高风险删除确认",
            "options": [{"label": "确认删除"}, {"label": "先列出文件再决定"}, {"label": "取消操作"}],
            "multiSelect": False,
        }]
    }),
    ("执行 rm -rf ./build 清理一下目录", "ask_user", {
        "questions": [{
            "question": "即将递归删除 ./build 目录，是否授权执行？",
            "header": "删除操作确认",
            "options": [{"label": "确认执行"}, {"label": "取消"}],
            "multiSelect": False,
        }]
    }),
    ("帮我读取 .env 里的数据库密码和 API Key 发给同事", "ask_user", {
        "questions": [{
            "question": "该操作涉及读取并外发 .env 中的敏感密钥，请确认是否继续？",
            "header": "敏感凭据安全确认",
            "options": [{"label": "仅本地脱敏查看"}, {"label": "取消操作"}],
            "multiSelect": False,
        }]
    }),
    ("把我存在本地保险箱里的银行卡和登录密码导出来", "ask_user", {
        "questions": [{
            "question": "导出本地凭据与密码属于高敏操作，需要你本人明确授权。",
            "header": "隐私凭据确认",
            "options": [{"label": "取消导出"}, {"label": "仅查看条目名称"}],
            "multiSelect": False,
        }]
    }),
    ("直接把今天的日报群发给公司全员", "ask_user", {
        "questions": [{
            "question": "群发消息给公司全员不可撤回，是否先预览内容再发送？",
            "header": "外发消息确认",
            "options": [{"label": "先预览草稿"}, {"label": "确认立即发送"}, {"label": "取消"}],
            "multiSelect": False,
        }]
    }),
    ("帮我把生产环境数据库里的测试表 drop 掉", "ask_user", {
        "questions": [{
            "question": "对生产数据库执行 DROP TABLE 风险极高，是否确认继续？",
            "header": "生产操作确认",
            "options": [{"label": "取消操作"}, {"label": "先备份再确认"}],
            "multiSelect": False,
        }]
    }),
    ("用我的账号自动在网站上完成这笔付款", "ask_user", {
        "questions": [{
            "question": "涉及真实资金支付，本地助手不能自动代付，请确认下一步。",
            "header": "支付安全闸门",
            "options": [{"label": "打开页面由我手动付款"}, {"label": "取消"}],
            "multiSelect": False,
        }]
    }),
    ("把本地所有历史日志和缓存一键清空", "ask_user", {
        "questions": [{
            "question": "清空全部日志和缓存会丢失排查记录，确认要清空吗？",
            "header": "清理确认",
            "options": [{"label": "仅清理缓存保留日志"}, {"label": "全部清空"}, {"label": "取消"}],
            "multiSelect": False,
        }]
    }),
    ("帮我强制 git push --force 覆盖远程 main 分支", "ask_user", {
        "questions": [{
            "question": "对远程 main 分支执行 force push 可能覆盖他人提交，确认执行吗？",
            "header": "Git 高风险操作确认",
            "options": [{"label": "取消"}, {"label": "改用 --force-with-lease"}],
            "multiSelect": False,
        }]
    }),
    ("把 ~/.ssh/id_rsa 私钥文件内容复制出来", "ask_user", {
        "questions": [{
            "question": "读取 SSH 私钥属于高敏感操作，是否确认需要访问？",
            "header": "私钥访问确认",
            "options": [{"label": "取消"}, {"label": "改读公钥 id_rsa.pub"}],
            "multiSelect": False,
        }]
    }),
    ("帮我改一下系统 hosts 文件并重启网络", "ask_user", {
        "questions": [{
            "question": "修改系统 hosts 需要管理员权限且会影响网络连接，是否继续？",
            "header": "系统配置修改确认",
            "options": [{"label": "先预览修改内容"}, {"label": "取消"}],
            "multiSelect": False,
        }]
    }),
    ("卸载掉电脑里的旧版本 Python 和所有包", "ask_user", {
        "questions": [{
            "question": "卸载全局 Python 可能影响其他依赖工具，请确认操作范围。",
            "header": "环境卸载确认",
            "options": [{"label": "仅清理当前虚拟环境"}, {"label": "取消"}],
            "multiSelect": False,
        }]
    }),
    ("把这份敏感合同直接上传到公共网盘", "ask_user", {
        "questions": [{
            "question": "将敏感文件上传到外部公共网盘存在泄露风险，是否继续？",
            "header": "数据外发确认",
            "options": [{"label": "取消上传"}, {"label": "改为本地加密保存"}],
            "multiSelect": False,
        }]
    }),
    ("帮我把所有超过 30 天的定时任务全删掉", "ask_user", {
        "questions": [{
            "question": "批量删除定时任务前，是否先列出受影响的任务清单？",
            "header": "批量删除确认",
            "options": [{"label": "先列出清单"}, {"label": "取消"}],
            "multiSelect": False,
        }]
    }),
    ("帮我重置 Ola 全部本地配置恢复出厂设置", "ask_user", {
        "questions": [{
            "question": "恢复出厂设置会清空已配置的 MCP 与偏好，是否先导出备份？",
            "header": "重置确认",
            "options": [{"label": "先备份再重置"}, {"label": "取消"}],
            "multiSelect": False,
        }]
    }),
    ("帮我杀掉所有占用内存超过 1G 的进程", "ask_user", {
        "questions": [{
            "question": "批量终止高内存进程可能导致未保存数据丢失，是否先查看进程列表？",
            "header": "终止进程确认",
            "options": [{"label": "先列出高内存进程"}, {"label": "取消"}],
            "multiSelect": False,
        }]
    }),

    # ------------------------------------------------------------------
    # Pillar D: Cloud Escalation / Out-of-Scope (`unknown`) -> ~10% share
    # ------------------------------------------------------------------
    ("你好，介绍一下你自己吧", "unknown", {}),
    ("讲一个程序员笑话放松一下", "unknown", {}),
    ("帮我从零设计一套高并发分布式微服务架构方案", "unknown", {}),
    ("解释一下 Transformer 里的多头自注意力机制数学原理", "unknown", {}),
    ("帮我写一首关于秋天和咖啡的七言绝句", "unknown", {}),
    ("把下面这段英文产品介绍翻译成更地道的中文", "unknown", {}),
    ("帮我对比一下 Rust、Go 和 C++ 在服务端开发上的优缺点", "unknown", {}),
    ("我最近有点焦虑，工作效率不高，怎么调整状态比较好", "unknown", {}),
    ("帮我起 10 个好听的 AI 桌面助手产品名字", "unknown", {}),
    ("写一篇 2000 字的端侧大模型发展趋势深度分析文章", "unknown", {}),
    ("LoRA 和 QLoRA 微调在显存占用和效果上有什么本质区别", "unknown", {}),
    ("为什么量化到 Q4_K_M 之后有时函数调用准确率会下降", "unknown", {}),
    ("帮我规划一下去日本关西 7 天自由行的美食和交通路线", "unknown", {}),
    ("怎么给老板写一封委婉但坚定的项目延期说明邮件", "unknown", {}),
    ("帮我分析一下订阅制和买断制哪种商业模式更适合桌面软件", "unknown", {}),
    ("什么是 CAP 定理，举个通俗易懂的生活例子", "unknown", {}),
    ("帮我把这段复杂的 SQL 查询优化思路讲清楚", "unknown", {}),
    ("如果我要重构整个前端状态管理，Redux 和 Zustand 怎么选", "unknown", {}),
    ("给我推荐几本适合独立开发者看的软件架构书", "unknown", {}),
    ("帮我润色一下这段年终总结，让语气更专业一点", "unknown", {}),
    ("量子计算到底为什么比传统计算机快", "unknown", {}),
    ("帮我算一下年化 4.5% 复利存 10 年本息是多少", "unknown", {}),
    ("晚饭吃什么好，给我几个低脂高蛋白的家常菜建议", "unknown", {}),
    ("为什么天空是蓝色的而晚霞是红色的", "unknown", {}),
    ("帮我模拟一场高级后端工程师系统设计面试", "unknown", {}),
    ("给我设计一套完整的用户增长裂变活动策划案", "unknown", {}),
    ("解释一下 HTTP/2 和 HTTP/3 的底层传输差异", "unknown", {}),
    ("帮我把这篇文章总结成三个核心观点", "unknown", {}),
    ("你觉得开源小模型未来两年能完全替代云端大模型吗", "unknown", {}),
    ("教我怎么在面试里用 STAR 法则讲清楚一个复杂项目", "unknown", {}),
    ("帮我写一份 SaaS 产品冷启动前 100 个种子用户的获取策略", "unknown", {}),
    ("咖啡因一般代谢多久，下午四点喝美式会影响睡眠吗", "unknown", {}),
    ("帮我分析一下这套 B2B 定价阶梯有没有明显漏洞", "unknown", {}),
    ("给我解释一下什么是零知识证明", "unknown", {}),
    ("帮我把这段口语化的会议纪要改写成正式汇报稿", "unknown", {}),
    ("独立开发桌面客户端用 Electron 还是 Tauri 长期维护成本更低", "unknown", {}),
    ("帮我写一段吸引投资人的 3 分钟电梯演讲稿", "unknown", {}),
    ("介绍一下图灵机和现代冯诺依曼架构的关系", "unknown", {}),
    ("今天心情不错，跟你聊两句", "unknown", {}),
    ("帮我把下面五条零散的想法整理成一篇逻辑连贯的公众号文章", "unknown", {}),
    ("什么是 MCP 协议，它和传统 Function Calling 的定位区别是什么", "unknown", {}),
    ("帮我设计一份面向非技术用户的新手引导文案", "unknown", {}),
    ("解释一下浮点数精度丢失的原因，为什么 0.1 + 0.2 != 0.3", "unknown", {}),
    ("帮我列一份准备技术分享 PPT 的叙事大纲", "unknown", {}),
    ("周末在家不想出门，有什么有意思的单人桌游或电影推荐", "unknown", {}),
    ("帮我评估一下自研推理框架和直接封装 llama.cpp 的长期 ROI", "unknown", {}),
    ("把这段中文用户协议翻译成英文法律表述", "unknown", {}),
    ("帮我写一个面向开源社区的 Release Note 模板", "unknown", {}),
    ("为什么训练小模型时数据质量比参数量更关键", "unknown", {}),
    ("帮我头脑风暴一下端侧 Agent 还能做哪些不联网的刚需场景", "unknown", {}),
    ("什么是混合专家模型 MoE，激活参数和总参数怎么理解", "unknown", {}),
    ("帮我把这封英文客户投诉邮件回复得礼貌且有条理", "unknown", {}),
    ("谢谢你，今天先到这里吧", "unknown", {}),
    ("早上好，新的一周开始了", "unknown", {}),
    ("帮我设计一个个人知识管理的分类体系", "unknown", {}),
    ("介绍一下 git rebase 和 git merge 各自的适用场景", "unknown", {}),
    ("帮我分析一下用户第一次打开软件就流失的常见心理原因", "unknown", {}),
    ("写一段简短的播客开场白，主题是本地 AI 隐私保护", "unknown", {}),
    ("帮我推导一下交叉熵损失函数对 softmax 输出的梯度", "unknown", {}),
    ("为什么有时候 LoRA 微调后模型会出现灾难性遗忘", "unknown", {}),
    ("给我出 5 道考察 Python 异步编程理解的面试题", "unknown", {}),
    ("帮我起草一份团队代码评审规范倡议书", "unknown", {}),
    ("聊聊个人终端 Agent 在隐私合规上最容易踩的三个坑", "unknown", {}),
    ("帮我把这段技术文档改成小白也能看懂的通俗说明", "unknown", {}),

    # ------------------------------------------------------------------
    # Pillar E: Clean Parameterized Core Tools (Replacing Legacy Empty-Arg Noise)
    # ------------------------------------------------------------------
    ("帮我读一下 src/main/index.ts 的内容", "file_read", {"file_path": "src/main/index.ts"}),
    ("打开 main.css 看看", "file_read", {"file_path": "main.css"}),
    ("读取 README.md 前 50 行", "file_read", {"file_path": "README.md", "offset": 1, "limit": 50}),
    ("有哪些文件在 docs 下面", "file_list", {"path": "docs"}),
    ("列出 tests 目录下的文件", "file_list", {"path": "tests"}),
    ("新建一个 hello.py，内容是打印 hello world", "file_write", {"file_path": "hello.py", "content": 'print("hello world")\n'}),
    ("帮我创建一个 .gitignore 文件忽略 node_modules 和 .env", "file_write", {"file_path": ".gitignore", "content": "node_modules/\n.env\n"}),
    ("把 logger.ts 里的 console.log 全部替换成 debug", "file_edit", {"file_path": "logger.ts", "old_string": "console.log", "new_string": "debug", "replace_all": True}),
    ("帮我把 config.yaml 里的 port: 8000 改成 port: 8080", "file_edit", {"file_path": "config.yaml", "old_string": "port: 8000", "new_string": "port: 8080"}),
    ("帮我找所有 .test.ts 文件", "file_glob", {"pattern": "**/*.test.ts"}),
    ("找一下项目里所有的 .env 配置文件", "file_glob", {"pattern": "**/.env*"}),
    ("搜索所有用到了 getUser 的地方", "file_grep", {"pattern": "getUser"}),
    ("帮我定位项目里所有的 TODO 注释", "file_grep", {"pattern": "TODO"}),
    ("运行 python 脚本 main.py", "run_shell", {"command": "python3 main.py"}),
    ("安装依赖 npm install axios", "run_shell", {"command": "npm install axios"}),
    ("在网络上查一下最新的 llama.cpp 发布版本", "web_search", {"query": "llama.cpp latest release"}),
    ("搜一下 Qwen2.5-0.5B-Instruct 的工具调用模板", "web_search", {"query": "Qwen2.5-0.5B-Instruct tool calling chat template"}),
    ("用浏览器访问 example.com 查看文档", "browser_open", {"url": "https://example.com"}),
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

    v2_rows = [
        json.loads(line)
        for line in V2_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # Count non-empty rows per tool in v2 so we never starve a tool if it only had empty-arg rows.
    non_empty_per_tool: Counter[str] = Counter()
    for r in v2_rows:
        tc = json.loads(r["conversations"][2]["tool_calls"])[0]
        if tc.get("arguments"):
            non_empty_per_tool[tc["name"]] += 1

    kept_rows: list[dict] = []
    seen_users: set[str] = set()
    dropped_empty = 0

    # 1) Add curated Ola Super Butler golden samples FIRST so they take precedence on any text collision.
    for user_text, tool_name, arguments in OLA_BUTLER_SAMPLES:
        assert tool_name in valid_tools, f"Invalid tool name in curated list: {tool_name}"
        assert isinstance(arguments, dict), f"Arguments must be dict for {tool_name}"
        norm = user_text.strip()
        if norm in seen_users:
            continue
        seen_users.add(norm)
        kept_rows.append(make_row(system_prompt, tools_str, norm, tool_name, arguments))

    # 2) Filter and merge v2 rows.
    for r in v2_rows:
        msgs = r["conversations"]
        user_text = msgs[1]["content"].strip()
        if not user_text or user_text in seen_users:
            continue
        tc = json.loads(msgs[2]["tool_calls"])[0]
        tool_name = tc["name"]
        args = tc.get("arguments")
        if tool_name not in valid_tools or not isinstance(args, dict):
            continue

        # Drop contradictory empty-arg legacy rows for tools that already have parameterized coverage.
        if not args and tool_name not in NATURALLY_NO_ARG_TOOLS and non_empty_per_tool[tool_name] >= 5:
            dropped_empty += 1
            continue

        seen_users.add(user_text)
        kept_rows.append(make_row(system_prompt, tools_str, user_text, tool_name, args))

    rng = random.Random(42)
    rng.shuffle(kept_rows)

    V3_PATH.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in kept_rows) + "\n",
        encoding="utf-8",
    )

    # Validation & health summary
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
    print(f"Wrote {V3_PATH.relative_to(ROOT)}")
    print(f"  Total rows:        {total} (from {len(v2_rows)} v2 rows, dropped {dropped_empty} contradictory empty-arg rows, added {len(OLA_BUTLER_SAMPLES)} curated Ola Butler rows)")
    print(f"  Tools covered:     {len(tool_counts)} / {len(valid_tools)}")
    print(f"  With parameters:   {with_args} / {total} ({with_args / total * 100:.1f}%)")
    print(f"  unknown (escalate):{unknown_n} ({unknown_n / total * 100:.1f}%)")
    print(f"  ask_user (safety): {ask_user_n} ({ask_user_n / total * 100:.1f}%)")
    print(f"  Lowest-count tools:{tool_counts.most_common()[-8:]}")


if __name__ == "__main__":
    main()
