"""把 OLA_INTENT_CATALOG.md + OLA_INTENT_TRAINING_DATA.md 转成 MiniMind SFT 训练数据 sft_router.jsonl。

数据来源（两份配套文件）：
- OLA_INTENT_CATALOG.md         : 45 个功能的 tools schema（附录 A，顺序 = 本文档顺序，unknown 放最后）
- OLA_INTENT_TRAINING_DATA.md   : 每个功能的触发变体(≥12) + 参数样例(≥4) + unknown(14)

输出: {"conversations": [...]} 每行一条，assistant 用 tool_calls 字段。
展开规则（标准 §4）：
- 每条触发变体  -> arguments={}
- 每条参数样例  -> arguments=样例里的 params
- 每条 unknown  -> arguments={}
"""
import json, os

OUT = r"D:\llm\minimind\dataset\sft_router.jsonl"

# ============================================================
# 1. tools schema（来自 OLA_INTENT_CATALOG.md 附录 A，顺序保持，unknown 放最后）
#    每项 function 用与附录完全一致的 name/description/parameters。
# ============================================================
TOOLS = [
    {"type": "function", "function": {"name": "file_read", "description": "读取工作区某个文件的完整内容或指定区段。只读不写。", "parameters": {"type": "object", "properties": {"file_path": {"type": "string", "description": "目标文件路径（绝对或相对工作区）"}, "offset": {"type": "integer", "description": "从第几行开始读（1 基）"}, "limit": {"type": "integer", "description": "读多少行"}}, "required": ["file_path"]}}},
    {"type": "function", "function": {"name": "file_list", "description": "列出某个目录下的文件和子目录。", "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "要列出的目录"}, "ignore": {"type": "array", "items": {"type": "string"}, "description": "glob 忽略项"}, "hidden": {"type": "boolean", "description": "是否含隐藏文件"}, "respectGitignore": {"type": "boolean", "description": "是否遵循 .gitignore"}}, "required": []}}},
    {"type": "function", "function": {"name": "file_write", "description": "新建文件或整体覆盖写入已有文件。整体覆盖，不是局部替换。", "parameters": {"type": "object", "properties": {"file_path": {"type": "string", "description": "目标文件路径"}, "content": {"type": "string", "description": "要写入的完整内容"}}, "required": ["file_path", "content"]}}},
    {"type": "function", "function": {"name": "file_edit", "description": "在文件内做精确字符串替换，把 old_string 改成 new_string。针对已有内容局部修改，区别于 file_write 的整体覆盖。", "parameters": {"type": "object", "properties": {"file_path": {"type": "string", "description": "目标文件路径"}, "old_string": {"type": "string", "description": "要被替换的原文"}, "new_string": {"type": "string", "description": "替换成的内容"}, "replace_all": {"type": "boolean", "description": "是否全文替换所有匹配"}}, "required": ["file_path", "old_string", "new_string"]}}},
    {"type": "function", "function": {"name": "file_glob", "description": "按文件名 glob 通配符查找文件路径。按文件名匹配，不搜内容。", "parameters": {"type": "object", "properties": {"pattern": {"type": "string", "description": "glob 通配符，如 **/*.tsx"}, "path": {"type": "string", "description": "限定搜索目录"}, "maxDepth": {"type": "integer", "description": "最大目录深度"}}, "required": ["pattern"]}}},
    {"type": "function", "function": {"name": "file_grep", "description": "用正则搜索文件内容，返回命中文件/行/文本。搜的是本地项目代码内容；搜互联网信息用 web_search。", "parameters": {"type": "object", "properties": {"pattern": {"type": "string", "description": "要搜索的正则"}, "path": {"type": "string", "description": "搜索目录"}, "glob": {"type": "string", "description": "文件 glob 过滤"}, "output_mode": {"type": "string", "description": "files_with_matches/content/count"}}, "required": ["pattern"]}}},
    {"type": "function", "function": {"name": "notebook_edit", "description": "按 index 或 cell_id 编辑/插入/删除 Jupyter notebook 单元格。", "parameters": {"type": "object", "properties": {"notebook_path": {"type": "string"}, "cell_index": {"type": "integer"}, "cell_id": {"type": "string"}, "mode": {"type": "string", "description": "replace/insert/delete"}, "new_source": {"type": "string"}, "cell_type": {"type": "string", "description": "code/markdown/raw"}}, "required": []}}},
    {"type": "function", "function": {"name": "run_shell", "description": "在当前工作区执行一条 shell 命令，如 git/npm/node/python。", "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "要执行的命令"}, "timeout": {"type": "integer", "description": "超时毫秒数"}, "run_in_background": {"type": "boolean", "description": "是否后台运行"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "run_shell_powershell", "description": "通过 Windows PowerShell 执行命令，仅 Windows 平台。", "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "PowerShell 命令"}, "timeout": {"type": "integer"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "monitor_process", "description": "把命令放后台运行并持续监控其输出。", "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "description": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "web_search", "description": "用搜索引擎在互联网上查资料/新闻/文档/概念。搜的是互联网，不是本地代码。", "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "搜索关键词"}, "maxResults": {"type": "integer", "description": "返回条数"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "web_fetch", "description": "抓取一个或多个 URL 的页面正文，转 markdown/text/html。", "parameters": {"type": "object", "properties": {"url": {"type": "string"}, "urls": {"type": "array", "items": {"type": "string"}}, "format": {"type": "string", "description": "markdown/text/html"}}, "required": []}}},
    {"type": "function", "function": {"name": "browser_open", "description": "在内置浏览器打开 URL，或前进/后退/刷新。浏览器操作入口。", "parameters": {"type": "object", "properties": {"url": {"type": "string"}, "action": {"type": "string", "description": "goto/back/forward/refresh"}}, "required": []}}},
    {"type": "function", "function": {"name": "browser_inspect", "description": "返回当前页面所有可点击/可输入元素的 CSS 选择器。点击前先调用。", "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {"name": "browser_read", "description": "把当前页面正文转成 markdown/html，可限定区块。读文字用，截图用 browser_screenshot。", "parameters": {"type": "object", "properties": {"selector": {"type": "string"}, "type": {"type": "string", "description": "markdown/html"}}, "required": []}}},
    {"type": "function", "function": {"name": "browser_screenshot", "description": "截取当前浏览器视口为 PNG。看画面用，读文字用 browser_read。", "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {"name": "browser_click", "description": "点击当前页面某个元素（CSS 选择器或文本匹配）。", "parameters": {"type": "object", "properties": {"selector": {"type": "string"}}, "required": ["selector"]}}},
    {"type": "function", "function": {"name": "browser_type", "description": "向页面输入框输入文字，可回车提交。输入文字用，点按钮用 browser_click。", "parameters": {"type": "object", "properties": {"selector": {"type": "string"}, "text": {"type": "string"}, "clear": {"type": "boolean"}, "submit": {"type": "boolean"}}, "required": ["selector", "text"]}}},
    {"type": "function", "function": {"name": "browser_scroll", "description": "上下滚动当前页面。", "parameters": {"type": "object", "properties": {"direction": {"type": "string", "description": "down/up"}, "amount": {"type": "integer"}}, "required": []}}},
    {"type": "function", "function": {"name": "task_create", "description": "为当前会话创建一条任务，跟踪多步工作进度。", "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "activeForm": {"type": "string"}}, "required": ["title"]}}},
    {"type": "function", "function": {"name": "task_get", "description": "按 taskId 查询任务详情。", "parameters": {"type": "object", "properties": {"taskId": {"type": "string"}}, "required": ["taskId"]}}},
    {"type": "function", "function": {"name": "task_update", "description": "更新任务状态/标题/负责人/依赖。", "parameters": {"type": "object", "properties": {"taskId": {"type": "string"}, "status": {"type": "string", "description": "pending/in_progress/completed 等"}, "title": {"type": "string"}}, "required": ["taskId"]}}},
    {"type": "function", "function": {"name": "task_list", "description": "列出当前会话全部任务。", "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {"name": "goal_get", "description": "读取当前会话目标及 token 预算。", "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {"name": "goal_create", "description": "仅在用户或系统明确要求设定目标时创建，不得从普通任务推断。", "parameters": {"type": "object", "properties": {"objective": {"type": "string"}, "token_budget": {"type": "number"}}, "required": ["objective"]}}},
    {"type": "function", "function": {"name": "goal_update", "description": "标记目标为 complete 或 blocked。", "parameters": {"type": "object", "properties": {"status": {"type": "string", "description": "complete/blocked"}}, "required": ["status"]}}},
    {"type": "function", "function": {"name": "plan_enter", "description": "进入计划模式，先探索代码库再写实现计划。", "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": []}}},
    {"type": "function", "function": {"name": "plan_exit", "description": "写完计划后退出计划模式，等待用户评审。", "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {"name": "cron_add", "description": "新建后台定时 Agent 任务，支持 at/every/cron 三种调度。", "parameters": {"type": "object", "properties": {"name": {"type": "string"}, "schedule": {"type": "object", "description": "含 kind 及 at/every/expr"}, "prompt": {"type": "string"}}, "required": ["name", "schedule", "prompt"]}}},
    {"type": "function", "function": {"name": "cron_update", "description": "更新已有定时任务的调度/指令/启用状态。", "parameters": {"type": "object", "properties": {"jobId": {"type": "string"}, "patch": {"type": "object"}}, "required": ["jobId", "patch"]}}},
    {"type": "function", "function": {"name": "cron_remove", "description": "删除一个定时任务。", "parameters": {"type": "object", "properties": {"jobId": {"type": "string"}}, "required": ["jobId"]}}},
    {"type": "function", "function": {"name": "cron_list", "description": "列出所有定时任务。", "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {"name": "notify_send", "description": "发送桌面 toast 通知。", "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "body": {"type": "string"}, "type": {"type": "string", "description": "info/success/warning/error"}, "duration": {"type": "integer"}}, "required": ["title", "body"]}}},
    {"type": "function", "function": {"name": "memory_list", "description": "列出全局/项目记忆根。", "parameters": {"type": "object", "properties": {"scope": {"type": "string", "description": "global/project/both"}}, "required": []}}},
    {"type": "function", "function": {"name": "memory_read", "description": "读取指定作用域记忆文件。", "parameters": {"type": "object", "properties": {"scope": {"type": "string"}, "file": {"type": "string"}}, "required": []}}},
    {"type": "function", "function": {"name": "memory_search", "description": "在 Ola 记忆库按关键词搜索，区别于搜项目代码的 file_grep。", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "scope": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "task_delegate", "description": "把多步独立任务委派给子代理。", "parameters": {"type": "object", "properties": {"description": {"type": "string"}, "prompt": {"type": "string"}, "subagent_type": {"type": "string"}}, "required": ["description", "prompt"]}}},
    {"type": "function", "function": {"name": "team_create", "description": "创建 Agent 团队。", "parameters": {"type": "object", "properties": {"team_name": {"type": "string"}}, "required": ["team_name"]}}},
    {"type": "function", "function": {"name": "team_message", "description": "向团队发送消息。", "parameters": {"type": "object", "properties": {"message": {"type": "string"}}, "required": ["message"]}}},
    {"type": "function", "function": {"name": "team_status", "description": "查看团队运行快照与状态。", "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {"name": "team_delete", "description": "删除一个团队。", "parameters": {"type": "object", "properties": {"team_name": {"type": "string"}}, "required": ["team_name"]}}},
    {"type": "function", "function": {"name": "team_task_create", "description": "给团队创建任务。", "parameters": {"type": "object", "properties": {"team_name": {"type": "string"}}, "required": ["team_name"]}}},
    {"type": "function", "function": {"name": "team_task_update", "description": "更新团队任务状态。", "parameters": {"type": "object", "properties": {"team_name": {"type": "string"}}, "required": ["team_name"]}}},
    {"type": "function", "function": {"name": "canvas_operate", "description": "查看或修改节点画布（增/删/连线）。", "parameters": {"type": "object", "properties": {"action": {"type": "string", "description": "inspect/add_node/update_node/delete_nodes/connect/disconnect"}, "kind": {"type": "string"}, "title": {"type": "string"}, "content": {"type": "string"}, "source": {"type": "string"}, "target": {"type": "string"}}, "required": ["action"]}}},
    {"type": "function", "function": {"name": "video_generate", "description": "创建异步视频生成任务。", "parameters": {"type": "object", "properties": {"prompt": {"type": "string"}, "providerId": {"type": "string"}, "model": {"type": "string"}, "aspectRatio": {"type": "string"}, "durationSeconds": {"type": "integer"}, "resolution": {"type": "string"}}, "required": ["prompt"]}}},
    {"type": "function", "function": {"name": "skill_load", "description": "按名称加载已安装技能的指令，仅当请求明确匹配某技能时用。", "parameters": {"type": "object", "properties": {"SkillName": {"type": "string"}}, "required": ["SkillName"]}}},
    {"type": "function", "function": {"name": "codegraph_explore", "description": "在代码图谱里查询符号的定义/引用/调用者。", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "projectPath": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "login_to_site", "description": "用存储的凭据登录指定域名。", "parameters": {"type": "object", "properties": {"domain": {"type": "string"}, "purpose": {"type": "string"}}, "required": ["domain"]}}},
    {"type": "function", "function": {"name": "widget_show", "description": "在回复内联展示可视化组件/图表/仪表盘。", "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "loading_messages": {"type": "array", "items": {"type": "string"}}, "widget_code": {"type": "string"}}, "required": ["title", "loading_messages", "widget_code"]}}},
    {"type": "function", "function": {"name": "ask_user", "description": "向用户提问以澄清需求/收集偏好/请求决策。", "parameters": {"type": "object", "properties": {"questions": {"type": "array", "description": "1-4 个问题"}}, "required": ["questions"]}}},
    {"type": "function", "function": {"name": "unknown", "description": "用户请求不属于任何已定义功能时返回。宁可多拒绝，不误触发。", "parameters": {"type": "object", "properties": {}, "required": []}}},
]

# ============================================================
# 2. 训练数据（来自 OLA_INTENT_TRAINING_DATA.md）
#    intent -> {"phrases": [...], "samples": [(user, params), ...]}
# ============================================================
FEATURES = {
    "file_read": {
        "phrases": ["帮我读一下 src/main/index.ts 的内容", "打开 main.css 看看", "读取 package.json", "把这个文件的内容贴出来", "看看 utils.ts 里写了什么", "读取 C:\\Users\\me\\config.json", "这个文件里是什么？", "帮我打开 README.md", "看一下 tsconfig 文件", "把 main.rs 读出来", "这个路径下的文件内容是什么", "读 src/lib/tools/index.ts", "把 .env 文件内容读出来"],
        "samples": [("帮我读一下 src/main/index.ts", {"file_path": "src/main/index.ts"}), ("从第 50 行开始读 logger.ts", {"file_path": "logger.ts", "offset": 50}), ("打开 package.json，只看前 30 行", {"file_path": "package.json", "limit": 30}), ("读取 config.json", {"file_path": "config.json"})],
    },
    "file_list": {
        "phrases": ["这个目录下有哪些文件", "列出 src 文件夹的内容", "看看当前目录结构", "有哪些文件在 docs 下面", "列出项目根目录", "把 src/components 下的东西列出来", "这个目录里有什么", "帮我看看 build 目录", "列出 tests 目录下的文件", "当前目录下都有什么", "忽略 node_modules 列出根目录", "列出 src/runtime 下的内容"],
        "samples": [("列出 src 文件夹的内容", {"path": "src"}), ("忽略 node_modules 列出根目录", {"path": ".", "ignore": ["node_modules"]}), ("列出 docs 目录", {"path": "docs"}), ("看看当前目录结构", {})],
    },
    "file_write": {
        "phrases": ["新建一个 hello.py，内容是打印 hello world", "帮我创建一个 .gitignore 文件", "把这段代码保存到 config.json", "写一个 README 文件", "新建 docs/notes.md", "帮我生成一份 requirements.txt", "创建 src/app.ts 这个文件", "把以下内容写进 Dockerfile", "新建一个测试脚本 test.sh", "帮我建一个 deploy.yml 文件", "在项目根目录创建一个 index.html", "写一个新文件 utils/format.ts", "把这段 JSON 存成 settings.json"],
        "samples": [("新建 hello.py，内容打印 hello world", {"file_path": "hello.py", "content": "print(\"hello world\")"}), ("帮我创建 .gitignore 文件", {"file_path": ".gitignore"}), ("生成 requirements.txt", {"file_path": "requirements.txt"}), ("新建 docs/notes.md 并写入会议纪要", {"file_path": "docs/notes.md", "content": "会议纪要"})],
    },
    "file_edit": {
        "phrases": ["把 config.json 里的 version 改成 2.0.0", "把 logger.ts 里的 'console.log' 全部替换成 'debug'", "修改 index.tsx，把 import React 那行改掉", "把 main.css 里的红色改成蓝色", "把 README 里这句话换成另一句", "把 utils.ts 中的函数名 rename 一下", "把 package.json 的 name 字段改一下", "替换掉文件里的旧版权信息", "把 tsconfig.json 里的 strict 改成 false", "把 app.ts 里的错误提示文案改一改", "把注释里的 TODO 全删掉", "修改 Dockerfile 里的基础镜像版本"],
        "samples": [("把 config.json 里的 version 改成 2.0.0", {"file_path": "config.json", "old_string": "\"version\": \"1.0.0\"", "new_string": "\"version\": \"2.0.0\""}), ("把 console.log 全部替换成 debug", {"file_path": "logger.ts", "old_string": "console.log", "new_string": "debug", "replace_all": True}), ("把 import React 那行改掉", {"file_path": "index.tsx", "old_string": "import React from 'react'", "new_string": "import * as React from 'react'"}), ("把 README 里那行标题换掉", {"file_path": "README.md", "old_string": "# Ola", "new_string": "# Ola Desktop"})],
    },
    "file_glob": {
        "phrases": ["项目里有哪些 .tsx 文件", "帮我找所有 .js 配置文件", "找一下所有 .test.ts 文件", "有没有 .env 文件", "列出所有以 .md 结尾的文件", "项目里有多少个 .json 文件", "帮我找 logo.png", "搜一下所有 .scss 文件", "这个仓库里有哪些 .py 文件", "找所有含 'store' 的文件名", "列出 web 目录下的 .html 文件", "帮我找 tsconfig 开头的文件"],
        "samples": [("项目里有哪些 .tsx 文件", {"pattern": "**/*.tsx"}), ("找 logo.png", {"pattern": "**/logo.png"}), ("在 src 目录找 .json 文件", {"pattern": "**/*.json", "path": "src"}), ("列出所有 .md 文件", {"pattern": "**/*.md"})],
    },
    "file_grep": {
        "phrases": ["搜索所有用到了 getUser 的地方", "这个项目里哪里有 fetch 请求", "帮我定位所有 TODO 注释", "grep 一下 authToken 出现在哪里", "搜索代码里所有 import 了 React 的行", "这个 repo 里哪些地方抛了异常", "搜一下 'error' 关键字出现在哪些文件", "找出所有调用 saveUser 的地方", "搜索正则在文件里的所有出现位置", "帮我查 log 函数都被谁调用了", "搜索所有 console.error", "找出 API 调用的所有地方"],
        "samples": [("搜索所有用到 getUser 的地方", {"pattern": "getUser"}), ("grep authToken 出现在哪里", {"pattern": "authToken", "output_mode": "content"}), ("在 src 目录搜 TODO", {"pattern": "TODO", "path": "src"}), ("找出所有 console.error", {"pattern": "console\\.error"})],
    },
    "notebook_edit": {
        "phrases": ["在 notebook 的第 3 个单元格里加一段代码", "帮我把 notebook 里第 2 个 cell 改成 markdown", "在 notebook 末尾插入一个新代码单元格", "删掉 notebook 里的第 4 个单元格", "把 analysis.ipynb 的第 5 个 cell 的代码改一下", "在 notebook 里第 1 个 cell 前插入说明", "帮我更新 notebook 某个单元格的内容", "把 train.ipynb 的单元格改成 markdown 格式"],
        "samples": [("把 notebook 第 2 个 cell 改成 markdown", {"notebook_path": "analysis.ipynb", "cell_index": 1, "cell_type": "markdown"}), ("在 notebook 末尾插入新代码单元格", {"notebook_path": "analysis.ipynb", "mode": "insert", "cell_type": "code"}), ("删掉 notebook 第 4 个单元格", {"notebook_path": "analysis.ipynb", "cell_index": 3, "mode": "delete"})],
    },
    "run_shell": {
        "phrases": ["帮我执行 npm install", "跑一下 npm run test", "运行 python 脚本 main.py", "安装依赖 npm install axios", "git status 看一下当前状态", "帮我执行 npm run build", "运行测试用例", "执行 pwd 命令", "帮我跑一下这个 shell 脚本", "npm run dev 启动开发服务器", "执行 node -v 看看版本", "帮我运行 npm run lint", "把 git 仓库克隆下来"],
        "samples": [("帮我执行 npm install", {"command": "npm install"}), ("跑一下 npm run test", {"command": "npm run test"}), ("运行 python main.py", {"command": "python main.py"}), ("执行 git status", {"command": "git status"})],
    },
    "run_shell_powershell": {
        "phrases": ["用 PowerShell 执行 Get-Process", "跑一下 powershell 命令 dir", "用 PowerShell 看看系统进程", "执行 powershell 的 Get-ChildItem", "用 PowerShell 查询环境变量", "跑 PowerShell 命令查服务状态"],
        "samples": [("用 PowerShell 执行 Get-Process", {"command": "Get-Process"}), ("用 PowerShell 查询环境变量", {"command": "Get-ChildItem Env:"})],
    },
    "monitor_process": {
        "phrases": ["在后台跑这个服务器并监控日志", "帮我后台启动 dev server 并盯着输出", "监控 npm run dev 的输出", "后台运行这个长任务", "启动一个后台进程并跟踪它的日志"],
        "samples": [("后台启动 dev server 并监控", {"command": "npm run dev", "description": "监控 dev server"})],
    },
    "web_search": {
        "phrases": ["帮我搜索一下什么是 transformer", "在网络上查一下最新的 react 版本", "搜一下今天有什么科技新闻", "找一下 Ola 的官方文档", "帮我搜 Node.js 的安装教程", "搜索一下 CSS flexbox 用法", "查一下 TypeScript 泛型的写法", "帮我搜搜 2026 年 AI 最新动态", "google 一下 remote work 政策", "帮我查一下 electron-builder 配置说明", "搜索 vite 的插件推荐", "帮我找找 React 19 的新特性", "搜一下如何优化 webpack 打包"],
        "samples": [("帮我搜索什么是 transformer", {"query": "什么是 transformer"}), ("搜索 Node.js 安装教程，返回 10 条", {"query": "Node.js 安装教程", "maxResults": 10}), ("查一下 Ola 官方文档", {"query": "Ola 官方文档"}), ("搜一下 React 19 新特性", {"query": "React 19 新特性"})],
    },
    "web_fetch": {
        "phrases": ["帮我抓取 https://react.dev 的内容", "读一下这个网页 https://nodejs.org/en", "把这个 URL 的内容转成 markdown", "抓取 https://vitejs.dev 页面正文", "帮我看看 https://github.com 这个页面", "抓取这几个网页的内容", "把 https://example.com 正文读出来"],
        "samples": [("帮我抓取 https://react.dev 的内容", {"url": "https://react.dev"}), ("把这个 URL 内容转成 markdown", {"url": "https://nodejs.org", "format": "markdown"}), ("抓取这两个网页", {"urls": ["https://a.com", "https://b.com"]})],
    },
    "browser_open": {
        "phrases": ["帮我打开 https://github.com", "用浏览器访问 localhost:3000", "打开这个网址 https://example.com", "在浏览器里打开项目首页", "打开浏览器并访问 google.com", "刷新当前页面", "浏览器后退一步", "在浏览器里跳转到前一个页面", "打开 http://localhost:8080", "用浏览器打开文档站", "导航到 https://vitejs.dev", "打开浏览器查看这个链接"],
        "samples": [("帮我打开 https://github.com", {"url": "https://github.com"}), ("打开 localhost:3000", {"url": "http://localhost:3000"}), ("刷新当前页面", {"action": "refresh"})],
    },
    "browser_inspect": {
        "phrases": ["看看当前页面上有哪些按钮和输入框", "获取页面上所有可点击的元素", "当前页面有什么可以点的", "列出页面的所有链接和按钮", "检查一下这个页面有哪些交互元素"],
        "samples": [("看看当前页面上有哪些按钮", {})],
    },
    "browser_read": {
        "phrases": ["把当前页面内容转成 markdown 读给我", "提取这个页面的正文", "把页面文字内容读出来", "读取当前网页的正文部分", "把这个网页的内容整理成文本"],
        "samples": [("把当前页面转成 markdown", {}), ("提取页面 main 区块的内容", {"selector": "main"})],
    },
    "browser_screenshot": {
        "phrases": ["给当前页面截个图", "截图看看页面长什么样", "帮我截一张当前页面的图", "看看页面现在的样子，截图给我"],
        "samples": [("给当前页面截个图", {})],
    },
    "browser_click": {
        "phrases": ["点击页面上那个登录按钮", "点一下 '提交' 按钮", "帮我点击页面上的这个链接", "点那个 '确认' 按钮", "点击当前页面的第一个按钮"],
        "samples": [("点击那个登录按钮", {"selector": "text=Sign In"}), ("点提交按钮", {"selector": "text=Submit"})],
    },
    "browser_type": {
        "phrases": ["在搜索框里输入 hello 并回车", "往用户名输入框填 'admin'", "在这个输入框里输入文字", "在登录框输入密码然后提交", "往搜索栏输入关键词"],
        "samples": [("在搜索框输入 hello 并回车", {"selector": "input[name=search]", "text": "hello", "submit": True}), ("往用户名框填 admin", {"selector": "input[name=username]", "text": "admin"})],
    },
    "browser_scroll": {
        "phrases": ["往下滚动页面", "向上滚一下", "滚动页面看下面的内容", "往下滚 500 像素"],
        "samples": [("往下滚动页面", {"direction": "down"}), ("往下滚 500 像素", {"direction": "down", "amount": 500})],
    },
    "task_create": {
        "phrases": ["把这个工作拆成任务跟踪起来", "建一个任务：修复登录 bug", "创建一个 task 记录当前进度", "把 '编写文档' 作为一个任务", "帮我开一个任务来跟踪这个多步工作"],
        "samples": [("建一个任务修复登录 bug", {"title": "修复登录 bug"}), ("开个任务跟踪编写文档", {"title": "编写文档"})],
    },
    "task_get": {
        "phrases": ["查一下这个任务的状态", "这个任务的详情是什么", "task-123 的状态如何", "看看这个任务现在什么情况"],
        "samples": [("查一下这个任务的状态", {"taskId": "task-123"})],
    },
    "task_update": {
        "phrases": ["把这个任务标记为完成", "把任务改为进行中", "更新这个任务的标题", "把 task-123 标成已完成", "把这个任务标记为 blocked"],
        "samples": [("把任务标记为完成", {"taskId": "task-123", "status": "completed"}), ("把任务改为进行中", {"taskId": "task-123", "status": "in_progress"})],
    },
    "task_list": {
        "phrases": ["列出当前所有任务", "有哪些任务在做", "看一下现在的任务列表", "把当前的任务都列出来"],
        "samples": [("列出当前所有任务", {})],
    },
    "goal_get": {
        "phrases": ["当前的目标是什么", "看看我现在这个目标", "查一下当前 session 的 goal", "现在有什么活跃目标吗"],
        "samples": [("当前的目标是什么", {})],
    },
    "goal_create": {
        "phrases": ["请把这个设为一个目标：完成登录功能", "设定一个目标，给 5000 token 预算", "把我这个需求作为一个正式目标", "建立一个 goal：优化性能"],
        "samples": [("把这个设为目标：完成登录功能", {"objective": "完成登录功能"}), ("设个目标并给 5000 token 预算", {"objective": "完成登录功能", "token_budget": 5000})],
    },
    "goal_update": {
        "phrases": ["这个目标已经达成了，标记完成", "把当前目标标记为 blocked", "目标完成了", "这个目标遇到阻塞"],
        "samples": [("这个目标已完成", {"status": "complete"}), ("目标被阻塞了", {"status": "blocked"})],
    },
    "plan_enter": {
        "phrases": ["先进入计划模式规划一下", "帮我做个实现计划", "在写代码前先制定计划", "进入 plan 模式", "先规划再动手"],
        "samples": [("进入计划模式规划登录功能", {"reason": "add-user-authentication"})],
    },
    "plan_exit": {
        "phrases": ["计划写好了，退出计划模式", "提交这个计划给用户评审", "计划完成，可以评审了"],
        "samples": [("计划写好了，退出计划模式", {})],
    },
    "cron_add": {
        "phrases": ["10 分钟后提醒我喝水", "每天上午 9 点跑一次构建检查", "每 30 分钟执行一次监控任务", "每周一早上 9 点给我发日报", "安排一个定时任务：每小时检查日志", "30 秒后执行一次这个脚本", "帮我设置每 15 分钟运行一次的任务", "定个闹钟式的任务"],
        "samples": [("10 分钟后提醒我喝水", {"name": "喝水提醒", "schedule": {"kind": "at", "at": "+10m"}, "prompt": "提醒用户喝水"}), ("每天上午 9 点跑构建检查", {"name": "构建检查", "schedule": {"kind": "cron", "expr": "0 9 * * *"}, "prompt": "运行 npm run build 并报告结果"}), ("每 30 分钟执行一次监控", {"name": "日志监控", "schedule": {"kind": "every", "every": 1800000}, "prompt": "检查应用日志"})],
    },
    "cron_update": {
        "phrases": ["把 cron-abc123 改成每小时执行", "修改这个定时任务的提示词", "把那个提醒任务暂停", "更新 cron-abc123 的调度时间"],
        "samples": [("把 cron-abc123 改成每小时执行", {"jobId": "cron-abc123", "patch": {"schedule": {"kind": "every", "every": 3600000}}})],
    },
    "cron_remove": {
        "phrases": ["删掉 cron-abc123 这个任务", "取消那个定时提醒", "把 '喝水提醒' 任务删了", "移除这个 cron 任务"],
        "samples": [("删掉 cron-abc123", {"jobId": "cron-abc123"})],
    },
    "cron_list": {
        "phrases": ["列出所有定时任务", "有哪些 cron 任务在跑", "看看我设置的定时任务", "列出所有后台任务"],
        "samples": [("列出所有定时任务", {})],
    },
    "notify_send": {
        "phrases": ["弹一个通知告诉我任务完成了", "给我发个桌面通知，内容说构建成功", "发一条成功通知", "弹通知提示：更新完成"],
        "samples": [("发个通知说任务完成了", {"title": "任务完成", "body": "构建成功", "type": "success"}), ("弹条警告通知", {"title": "注意", "body": "磁盘空间不足", "type": "warning"})],
    },
    "memory_list": {
        "phrases": ["列出我的记忆库", "有哪些记忆根", "看看记忆都存在哪", "列出全局和项目记忆"],
        "samples": [("列出我的记忆库", {}), ("列出项目记忆", {"scope": "project"})],
    },
    "memory_read": {
        "phrases": ["读取我的记忆总结", "看看记忆里记了什么", "读一下项目记忆", "读取全局记忆文件"],
        "samples": [("读取我的记忆总结", {}), ("读一下项目记忆", {"scope": "project"})],
    },
    "memory_search": {
        "phrases": ["在我的记忆里搜一下 '用户偏好'", "搜记忆里关于部署的记录", "记忆里有没有关于登录的信息", "在项目记忆里查 'token'"],
        "samples": [("在记忆里搜用户偏好", {"query": "用户偏好"}), ("在项目记忆里查 token", {"query": "token", "scope": "project"})],
    },
    "task_delegate": {
        "phrases": ["用子代理去研究这个问题", "委派一个子代理搜索代码库", "让子代理去写这份报告", "派个 agent 做独立调研"],
        "samples": [("委派子代理研究这个问题", {"description": "研究代码库", "prompt": "找出所有 fetch 调用并总结"})],
    },
    "team_create": {
        "phrases": ["创建一个团队", "建一个 team 叫 dev", "新建一个协作团队"],
        "samples": [("建一个 team 叫 dev", {"team_name": "dev"})],
    },
    "team_message": {
        "phrases": ["给团队发条消息", "向 team 广播一下这个进展", "发消息告诉团队任务完成"],
        "samples": [("给团队发消息说任务完成", {"message": "任务完成"})],
    },
    "team_status": {
        "phrases": ["团队现在什么状态", "看看团队运行情况", "查一下 team 的状态"],
        "samples": [("看看团队运行情况", {})],
    },
    "team_delete": {
        "phrases": ["把 dev 团队删掉", "删除这个 team", "解散那个团队"],
        "samples": [("把 dev 团队删掉", {"team_name": "dev"})],
    },
    "team_task_create": {
        "phrases": ["给团队建一个任务", "给 dev 团队分配个任务", "为团队创建新任务"],
        "samples": [("给 dev 团队建个任务", {"team_name": "dev"})],
    },
    "team_task_update": {
        "phrases": ["把团队这个任务标记完成", "更新团队任务状态"],
        "samples": [("把团队任务标记完成", {"team_name": "dev"})],
    },
    "canvas_operate": {
        "phrases": ["在画布上新增一个节点", "看看当前画布有什么节点", "连接画布上的两个节点", "在画布上加一个文字节点", "把画布上那个节点删了"],
        "samples": [("看看当前画布", {"action": "inspect"}), ("在画布加一个文字节点", {"action": "add_node", "kind": "text", "title": "说明", "content": "这是说明"})],
    },
    "video_generate": {
        "phrases": ["生成一个海浪的视频", "帮我做一个 10 秒的产品宣传视频", "生成一段 16:9 的动画视频", "做一个城市夜景的视频"],
        "samples": [("生成一个海浪的视频", {"prompt": "海浪拍打海岸"}), ("做个 10 秒 16:9 宣传视频", {"prompt": "产品宣传动画", "durationSeconds": 10, "aspectRatio": "16:9"})],
    },
    "skill_load": {
        "phrases": ["加载 plugin-builder 技能", "用一下 repo-init 这个 skill", "调用 skills-creator 技能", "请加载 'algorithmic-art' 技能"],
        "samples": [("加载 plugin-builder 技能", {"SkillName": "plugin-builder"})],
    },
    "codegraph_explore": {
        "phrases": ["查一下这个函数被谁调用了", "看看 getUser 的定义和引用", "探索代码图谱里 saveUser 的调用关系", "查一下这个符号的相关文件"],
        "samples": [("查 getUser 被谁调用", {"query": "getUser"})],
    },
    "login_to_site": {
        "phrases": ["帮我登录 github.com", "登录一下 gitee 账号", "帮我登进这个网站", "用存的账号登录 example.com"],
        "samples": [("帮我登录 github.com", {"domain": "github.com"})],
    },
    "widget_show": {
        "phrases": ["帮我画个流程图", "用图表展示这个数据", "做一个架构图", "给个仪表盘展示指标", "画一个柱状图"],
        "samples": [("帮我画个架构图", {"title": "arch_diagram", "loading_messages": ["正在绘制架构图"], "widget_code": "<svg>...</svg>"})],
    },
    "ask_user": {
        "phrases": ["问你一个问题：用哪个库", "需要你做个选择", "问一下用户想用 A 还是 B", "我想确认下你的偏好", "请问你要哪种方案"],
        "samples": [("问用户想用 A 还是 B", {"questions": [{"question": "用哪个库？", "header": "Library", "options": [{"label": "A"}, {"label": "B"}], "multiSelect": False}]})],
    },
}

# unknown 兜底（Part B 末尾）
UNKNOWN_PHRASES = [
    "今天天气如何", "帮我写一首关于大海的诗", "给我讲个笑话", "你觉得人生的意义是什么",
    "帮我翻译这段英文", "播放一首歌", "早上好", "你叫什么名字",
    "帮我算一下 3 的平方根", "推荐一家好餐厅", "现在几点了", "给我发个红包",
    "帮我预测明天的股票", "讲一下三国历史",
]

def main():
    # MiniMind 64M cannot reliably process the full 51-tool JSON schema (~6.7k tokens).
    # Keep the complete ordered intent catalog, but use compact descriptions; training and
    # inference must consume this exact same tools list.
    tools = [
        {"type": "function", "function": {
            "name": item["function"]["name"],
            "description": item["function"]["description"].split("。", 1)[0][:48],
        }}
        for item in TOOLS
    ]
    rows = []
    system = {"role": "system", "content": "你是 Ola 桌面终端的意图路由模型。根据用户的请求，从提供的工具中选择最合适的一个，返回工具调用。如果用户请求不属于任何工具，返回 unknown 工具。", "tools": json.dumps(tools, ensure_ascii=False)}

    for intent, f in FEATURES.items():
        # If an utterance has an explicit parameter sample, keep that richer label
        # rather than also training the exact same utterance with empty arguments.
        sample_phrases = {phrase for phrase, _ in f["samples"]}
        for phrase in f["phrases"]:
            if phrase in sample_phrases:
                continue
            conv = [system,
                    {"role": "user", "content": phrase},
                    {"role": "assistant", "content": "", "tool_calls": json.dumps([{"name": intent, "arguments": {}}], ensure_ascii=False)}]
            rows.append({"conversations": conv})
        for phrase, params in f["samples"]:
            conv = [system,
                    {"role": "user", "content": phrase},
                    {"role": "assistant", "content": "", "tool_calls": json.dumps([{"name": intent, "arguments": params}], ensure_ascii=False)}]
            rows.append({"conversations": conv})

    for phrase in UNKNOWN_PHRASES:
        conv = [system,
                {"role": "user", "content": phrase},
                {"role": "assistant", "content": "", "tool_calls": json.dumps([{"name": "unknown", "arguments": {}}], ensure_ascii=False)}]
        rows.append({"conversations": conv})

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    total = len(rows)
    per = {i: sum(1 for r in rows if r["conversations"][-1]["tool_calls"].find(f'"{i}"') >= 0) for i in list(FEATURES) + ["unknown"]}
    print(f"tools 数量: {len(tools)} (含 unknown)")
    print(f"功能数量: {len(FEATURES)}")
    print(f"总样本数: {total}")
    for i, c in per.items():
        print(f"  {i}: {c}")

if __name__ == "__main__":
    main()
