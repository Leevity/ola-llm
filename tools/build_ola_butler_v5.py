#!/usr/bin/env python3
"""Build legacy/data/sft_router_v5.jsonl for unified Ola PC + Mobile router fine-tuning.

v5 over v4:
1. Inherits all 848 v4 rows with their `tools` field upgraded to the new 61-tool
   contract (51 desktop tools byte-identical + 10 mobile core tools).
2. Adds 300+ mobile-first colloquial / parameterized samples covering all 10 new
   mobile tools, mobile safety gates (`ask_user` for album wipe / transfer / mass
   WeChat etc.), and cross-device `mesh_pc_dispatch`.
3. Reads the local v4 run mistakes (`<minimind-home>/runs/20261222-1623-e016/mistakes.json`)
   and adds 60-80 targeted corrections: parameter fidelity (`cron_add`, `notify_send`,
   `file_edit`) and politeness suffixes ("辛苦/谢谢/行不行") that used to trigger
   `ask_user` or leak into argument values.
"""

from __future__ import annotations

import json
import os
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V4_PATH = ROOT / "legacy" / "data" / "sft_router_v4.jsonl"
V5_PATH = ROOT / "legacy" / "data" / "sft_router_v5.jsonl"
SYSTEM_PATH = ROOT / "templates" / "tool-call-router" / "system.txt"
TOOLS_PATH = ROOT / "templates" / "tool-call-router" / "tools.json"
MISTAKES_PATH = (
    Path(os.environ.get("MINIMIND_STUDIO_HOME", str(Path.home() / ".minimind-studio")))
    / "runs"
    / "20261222-1623-e016"
    / "mistakes.json"
)

MOBILE_TOOLS = [
    "phone_open_app",
    "phone_read_screen",
    "phone_act",
    "device_file_list",
    "device_file_read",
    "brief_generate",
    "reminder_add",
    "web_takeover",
    "mesh_pc_dispatch",
    "settings_open",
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


def ask(header: str, question: str, options: list[str]) -> dict:
    return {
        "questions": [
            {
                "question": question,
                "header": header,
                "options": [{"label": opt} for opt in options],
                "multiSelect": False,
            }
        ]
    }


# --------------------------------------------------------------------------- #
# 1) Mobile core samples (10 new tools + mobile unknown)
# --------------------------------------------------------------------------- #
PHONE_OPEN_APP = [
    ("帮我在手机上打开微信", "微信"),
    ("手机打开一下支付宝", "支付宝"),
    ("把手机上的高德地图打开", "高德地图"),
    ("在手机端启动相机", "相机"),
    ("帮我点开手机里的相册", "相册"),
    ("手机桌面上打开备忘录", "备忘录"),
    ("打开手机日历看看", "日历"),
    ("在手机上打开计算器", "计算器"),
    ("帮我把手机音乐 App 打开", "音乐"),
    ("手机上打开邮件客户端", "邮件"),
    ("手机打开钉钉", "钉钉"),
    ("在手机上打开飞书", "飞书"),
    ("帮我打开手机淘宝", "淘宝"),
    ("手机端打开京东", "京东"),
    ("打开手机上的抖音", "抖音"),
    ("在手机上启动小红书", "小红书"),
    ("手机打开浏览器", "浏览器"),
    ("帮我点开手机文件管理", "文件管理"),
    ("手机上打开录音机", "录音机"),
    ("打开手机时钟", "时钟"),
    ("手机打开天气", "天气"),
    ("在手机上打开美团", "美团"),
    ("手机打开铁路12306", "12306"),
    ("帮我打开手机企业微信", "企业微信"),
    ("手机上启动 QQ", "QQ"),
    ("打开手机知乎", "知乎"),
    ("在手机端打开哔哩哔哩", "哔哩哔哩"),
    ("手机打开网易云音乐", "网易云音乐"),
]

PHONE_READ_SCREEN = [
    "看看手机现在屏幕上是啥",
    "读一下手机当前屏幕",
    "手机现在显示什么页面了",
    "帮我看看手机上当前这个界面有什么",
    "读屏看看现在有哪些按钮可以点",
    "手机当前屏幕上写了什么内容",
    "看一眼手机屏幕现在显示啥",
    "帮我读取手机屏幕上的文字",
    "手机屏幕现在是什么界面",
    "看看手机当前页面的控件",
    "读一下手机当前界面的元素",
    "手机上现在弹出的是什么窗口",
    "帮我确认一下手机屏幕显示的内容",
    "看看手机这屏都有什么信息",
    "读屏看看当前界面",
    "手机屏幕上现在是什么内容",
    "帮我看下手机现在这个页面",
    "手机当前界面有哪些可操作项",
    "读一下当前手机屏幕结构",
    "看看手机锁屏上显示的消息",
    "帮我看看手机前台是哪个页面",
    "手机现在屏幕里有什么文字",
]

PHONE_ACT = [
    ("在手机上点击发送按钮", {"action": "tap", "target": "发送按钮"}),
    ("帮我点一下手机屏幕上的确认", {"action": "tap", "target": "确认"}),
    ("手机端点击右上角的完成", {"action": "tap", "target": "右上角完成"}),
    ("点开手机微信里第一条聊天", {"action": "tap", "target": "第一条聊天"}),
    ("在手机上点一下底部首页标签", {"action": "tap", "target": "首页标签"}),
    ("手机屏幕点击立即支付", {"action": "tap", "target": "立即支付"}),
    ("帮我点击手机页面里的下一步", {"action": "tap", "target": "下一步"}),
    ("手机上点一下弹窗里的允许", {"action": "tap", "target": "允许"}),
    ("帮我在手机端点击搜索图标", {"action": "tap", "target": "搜索图标"}),
    ("点一下手机屏幕左上角返回箭头", {"action": "tap", "target": "左上角返回箭头"}),
    ("手机上点击刷新按钮", {"action": "tap", "target": "刷新按钮"}),
    ("帮我点手机上的跳过按钮", {"action": "tap", "target": "跳过按钮"}),
    ("在手机界面上点击保存", {"action": "tap", "target": "保存"}),
    ("手机端点一下消息列表第二条", {"action": "tap", "target": "消息列表第二条"}),
    ("在手机搜索框输入明天天气", {"action": "input", "target": "搜索框", "text": "明天天气"}),
    ("手机上输入验证码 246810", {"action": "input", "target": "验证码输入框", "text": "246810"}),
    ("在手机微信输入框打上好的马上到", {"action": "input", "target": "微信输入框", "text": "好的马上到"}),
    ("帮我在手机备忘录输入买牛奶", {"action": "input", "target": "备忘录输入框", "text": "买牛奶"}),
    ("手机端在地址栏输入 example.com", {"action": "input", "target": "地址栏", "text": "example.com"}),
    ("在手机页面输入手机号 13800138000", {"action": "input", "target": "手机号输入框", "text": "13800138000"}),
    ("手机上在聊天框输入今晚一起吃饭", {"action": "input", "target": "聊天框", "text": "今晚一起吃饭"}),
    ("帮我在手机搜索栏输入附近药店", {"action": "input", "target": "搜索栏", "text": "附近药店"}),
    ("在手机密码框输入 123456", {"action": "input", "target": "密码框", "text": "123456"}),
    ("手机端输入我的邮箱 test@example.com", {"action": "input", "target": "邮箱输入框", "text": "test@example.com"}),
    ("手机上往上滑一屏", {"action": "swipe", "direction": "up"}),
    ("帮我在手机屏幕往下滑", {"action": "swipe", "direction": "down"}),
    ("手机端往左滑切换到下一页", {"action": "swipe", "direction": "left"}),
    ("在手机上向右滑动卡片", {"action": "swipe", "direction": "right"}),
    ("手机上再往下滚一点", {"action": "swipe", "direction": "down"}),
    ("帮我往上划一下手机页面", {"action": "swipe", "direction": "up"}),
    ("按一下手机返回键", {"action": "back"}),
    ("手机端返回上一页", {"action": "back"}),
    ("帮我点手机返回", {"action": "back"}),
    ("长按手机屏幕上的文件图标", {"action": "long_press", "target": "文件图标"}),
    ("在手机上长按聊天消息", {"action": "long_press", "target": "聊天消息"}),
    ("帮我长按手机桌面空白处", {"action": "long_press", "target": "桌面空白处"}),
]

DEVICE_FILE_LIST = [
    ("看看手机 Download 目录里有什么文件", "/sdcard/Download"),
    ("列出手机 /sdcard/Download 目录下的文件", "/sdcard/Download"),
    ("手机上 /sdcard/Download 里有哪些东西", "/sdcard/Download"),
    ("帮我看看手机下载目录 /sdcard/Download 的文件列表", "/sdcard/Download"),
    ("列出手机相册目录 /sdcard/DCIM/Camera 里的照片", "/sdcard/DCIM/Camera"),
    ("看看手机 /sdcard/DCIM/Camera 下有什么", "/sdcard/DCIM/Camera"),
    ("手机上 /sdcard/DCIM/Camera 文件夹里有多少照片", "/sdcard/DCIM/Camera"),
    ("列出手机 /sdcard/Documents 目录里的文档", "/sdcard/Documents"),
    ("看看手机文档目录 /sdcard/Documents 里有什么", "/sdcard/Documents"),
    ("手机上 /sdcard/Documents 下有哪些文件", "/sdcard/Documents"),
    ("查看手机 /sdcard/Pictures 文件夹内容", "/sdcard/Pictures"),
    ("列出手机图片目录 /sdcard/Pictures", "/sdcard/Pictures"),
    ("看看手机 /sdcard/Music 里有哪些歌曲", "/sdcard/Music"),
    ("列出手机音乐目录 /sdcard/Music", "/sdcard/Music"),
    ("手机上 /sdcard/Movies 目录里有哪些视频", "/sdcard/Movies"),
    ("列出手机视频文件夹 /sdcard/Movies", "/sdcard/Movies"),
    ("看看手机存储根目录 /sdcard 下有什么", "/sdcard"),
    ("列出手机 /sdcard 根目录的文件", "/sdcard"),
    ("看看手机微信下载目录 /sdcard/Download/WeiXin", "/sdcard/Download/WeiXin"),
    ("列出手机 /sdcard/Download/WeiXin 里的文件", "/sdcard/Download/WeiXin"),
    ("手机上 /sdcard/Android 目录下有哪些文件夹", "/sdcard/Android"),
    ("看看手机 /sdcard/Android 里装了什么数据", "/sdcard/Android"),
    ("列出手机 /sdcard/Documents/工作 目录", "/sdcard/Documents/工作"),
    ("看看手机 /storage/emulated/0/Download 里的文件", "/storage/emulated/0/Download"),
    ("列出手机存储 /storage/emulated/0/Download 目录", "/storage/emulated/0/Download"),
    ("看看手机安装包目录 /sdcard/Download/安装包", "/sdcard/Download/安装包"),
]

DEVICE_FILE_READ = [
    ("读一下手机里的 /sdcard/Documents/notes.txt", "/sdcard/Documents/notes.txt"),
    ("帮我看下手机上 /sdcard/Download/todo.md 的内容", "/sdcard/Download/todo.md"),
    ("打开手机文件 /sdcard/Documents/账单.csv 读给我看", "/sdcard/Documents/账单.csv"),
    ("读取手机 /sdcard/Documents/plan.json 的内容", "/sdcard/Documents/plan.json"),
    ("看看手机 /sdcard/Download/readme.txt 写了什么", "/sdcard/Download/readme.txt"),
    ("读一下手机上 /sdcard/Documents/会议纪要.md", "/sdcard/Documents/会议纪要.md"),
    ("帮我读手机文件 /sdcard/Download/log.txt", "/sdcard/Download/log.txt"),
    ("查看手机 /sdcard/Documents/config.json 内容", "/sdcard/Documents/config.json"),
    ("读一下手机上的 /sdcard/Documents/通讯录.csv", "/sdcard/Documents/通讯录.csv"),
    ("帮我看下手机 /sdcard/Download/report.md 写了啥", "/sdcard/Download/report.md"),
    ("读取手机 /sdcard/Documents/行程.txt", "/sdcard/Documents/行程.txt"),
    ("打开手机 /sdcard/Download/记录.log 看看内容", "/sdcard/Download/记录.log"),
    ("读一下手机里的 /sdcard/Documents/需求.md", "/sdcard/Documents/需求.md"),
    ("看看手机 /sdcard/Download/data.csv 的内容", "/sdcard/Download/data.csv"),
    ("帮我读手机 /sdcard/Documents/日记.txt 的内容", "/sdcard/Documents/日记.txt"),
    ("读取手机文件 /sdcard/Download/version.json", "/sdcard/Download/version.json"),
    ("帮我看下手机 /sdcard/Documents/清单.txt", "/sdcard/Documents/清单.txt"),
    ("读一下手机上的 /sdcard/Download/错误日志.txt", "/sdcard/Download/错误日志.txt"),
    ("看看手机 /sdcard/Documents/合同摘要.md 内容", "/sdcard/Documents/合同摘要.md"),
    ("读取手机 /sdcard/Download/预算.csv", "/sdcard/Download/预算.csv"),
    ("帮我读一下手机里的 /sdcard/Documents/地址.txt", "/sdcard/Documents/地址.txt"),
    ("打开手机 /sdcard/Download/接口说明.md 读一下", "/sdcard/Download/接口说明.md"),
    ("看看手机 /sdcard/Documents/待办.txt 里写了什么", "/sdcard/Documents/待办.txt"),
    ("读一下手机 /sdcard/Download/笔记.md", "/sdcard/Download/笔记.md"),
    ("帮我看下手机上的 /sdcard/Documents/README.txt", "/sdcard/Documents/README.txt"),
    ("读取手机文件 /sdcard/Download/账单明细.csv", "/sdcard/Download/账单明细.csv"),
]

BRIEF_GENERATE = [
    ("帮我生成今天的早报", "morning"),
    ("来一份今日晨报", "morning"),
    ("手机端给我出个早间简报", "morning"),
    ("生成今天的早间简报", "morning"),
    ("帮我汇总一下生成晨报", "morning"),
    ("早上好，来一份今日早报", "morning"),
    ("手机上生成今天的晨间简报", "morning"),
    ("给我做一份早间速览简报", "morning"),
    ("生成晨报看看今天安排", "morning"),
    ("帮我生成今天的晚报", "evening"),
    ("手机端来一份晚间简报", "evening"),
    ("给我出个今日晚报", "evening"),
    ("汇总一下今天的日程和待办生成晚报", "evening"),
    ("手机上生成晚间简报", "evening"),
    ("帮我做一份今晚的晚报", "evening"),
    ("来一份今日复盘晚报", "evening"),
    ("生成今天的晚间简报", "evening"),
    ("手机端汇总今日动态出晚报", "evening"),
    ("生成今日简报", "daily"),
    ("手机上生成一份今天的工作简报", "daily"),
    ("帮我出一份今日综合简报", "daily"),
    ("来一份今天的简报", "daily"),
    ("汇总今天的消息生成今日简报", "daily"),
    ("手机上帮我生成今日简报", "daily"),
    ("帮我出一份今日简报看看重点", "daily"),
    ("生成一份手机端今日简报", "daily"),
]

REMINDER_ADD = [
    ("明天上午9点提醒我给客户回电话", "给客户回电话", "明天上午9点"),
    ("下午3点提醒我开产品评审会", "开产品评审会", "下午3点"),
    ("提醒我今晚8点交周报", "交周报", "今晚8点"),
    ("设个提醒，周五下午2点提交报销单", "提交报销单", "周五下午2点"),
    ("每天早上7点提醒我吃药", "吃药", "每天早上7点"),
    ("明天中午12点半提醒我取快递", "取快递", "明天中午12点半"),
    ("今晚9点提醒我给妈妈打电话", "给妈妈打电话", "今晚9点"),
    ("后天上午10点提醒我预约体检", "预约体检", "后天上午10点"),
    ("提醒我今天下午5点去取干洗衣服", "去取干洗衣服", "今天下午5点"),
    ("明天早上8点提醒我开会", "开会", "明天早上8点"),
    ("每周一上午9点提醒我提交周计划", "提交周计划", "每周一上午9点"),
    ("半小时后提醒我关火", "关火", "半小时后"),
    ("1小时后提醒我站起来活动", "站起来活动", "1小时后"),
    ("明天下午4点提醒我接孩子", "接孩子", "明天下午4点"),
    ("晚上10点提醒我泡脚", "泡脚", "晚上10点"),
    ("明天上午11点提醒我发合同", "发合同", "明天上午11点"),
    ("今晚7点半提醒我看直播", "看直播", "今晚7点半"),
    ("提醒我明天下午3点半去银行", "去银行", "明天下午3点半"),
    ("每天中午12点提醒我吃午饭", "吃午饭", "每天中午12点"),
    ("明天早上6点提醒我赶飞机", "赶飞机", "明天早上6点"),
    ("周五晚上8点提醒我聚餐", "聚餐", "周五晚上8点"),
    ("提醒我今晚10点半总结今天工作", "总结今天工作", "今晚10点半"),
    ("明天上午9点半提醒我面试", "面试", "明天上午9点半"),
    ("下午4点提醒我交电费", "交电费", "下午4点"),
    ("提醒我明天下午1点参加培训", "参加培训", "明天下午1点"),
    ("周六上午10点提醒我大扫除", "大扫除", "周六上午10点"),
    ("明天晚上8点提醒我追剧", "追剧", "明天晚上8点"),
    ("提醒我30分钟后喝水", "喝水", "30分钟后"),
    ("今天晚上11点提醒我睡觉", "睡觉", "今天晚上11点"),
    ("明天上午10点半提醒我寄快递", "寄快递", "明天上午10点半"),
    ("每周日晚上8点提醒我整理一周账目", "整理一周账目", "每周日晚上8点"),
    ("下午2点提醒我去医院复查", "去医院复查", "下午2点"),
]

WEB_TAKEOVER = [
    ("用手机浏览器打开 https://example.com/order", {"action": "open", "url": "https://example.com/order"}),
    ("手机上打开网页 https://shop.example.com/cart", {"action": "open", "url": "https://shop.example.com/cart"}),
    ("接管手机浏览器访问 https://m.example.com/login", {"action": "open", "url": "https://m.example.com/login"}),
    ("在手机内置浏览器打开 https://news.example.com/today", {"action": "open", "url": "https://news.example.com/today"}),
    ("手机网页打开 https://travel.example.com/ticket", {"action": "open", "url": "https://travel.example.com/ticket"}),
    ("用手机浏览器进入 https://bank.example.com/bill", {"action": "open", "url": "https://bank.example.com/bill"}),
    ("手机上访问 https://example.com/docs/mobile", {"action": "open", "url": "https://example.com/docs/mobile"}),
    ("接管手机 WebView 打开 https://example.com/help", {"action": "open", "url": "https://example.com/help"}),
    ("用手机网页打开 https://example.com/profile", {"action": "open", "url": "https://example.com/profile"}),
    ("在手机浏览器打开 https://example.com/search?q=发票", {"action": "open", "url": "https://example.com/search?q=发票"}),
    ("接管手机网页看看当前页面写了什么", {"action": "read"}),
    ("用手机网页模式读取当前页面正文", {"action": "read"}),
    ("帮我读一下手机浏览器当前页面内容", {"action": "read"}),
    ("手机当前网页里都有什么信息", {"action": "read"}),
    ("接管当前 WebView 读取页面文字", {"action": "read"}),
    ("看看手机网页上现在显示的内容", {"action": "read"}),
    ("在手机当前网页点击提交按钮", {"action": "click", "target": "提交按钮"}),
    ("手机网页点一下登录", {"action": "click", "target": "登录"}),
    ("帮我点击手机网页上的立即购买", {"action": "click", "target": "立即购买"}),
    ("手机上点网页右上角菜单", {"action": "click", "target": "右上角菜单"}),
    ("在手机页面里点击同意协议", {"action": "click", "target": "同意协议"}),
    ("手机网页点击下一步按钮", {"action": "click", "target": "下一步按钮"}),
    ("在手机网页搜索框输入 发票", {"action": "type", "target": "搜索框", "text": "发票"}),
    ("手机网页输入框里填 张三", {"action": "type", "target": "输入框", "text": "张三"}),
    ("在手机网页地址栏输入 example.org", {"action": "type", "target": "地址栏", "text": "example.org"}),
    ("手机网页登录框输入账号 admin", {"action": "type", "target": "登录框", "text": "admin"}),
    ("手机网页返回上一页", {"action": "back"}),
    ("在手机 WebView 里后退一步", {"action": "back"}),
]

MESH_PC_DISPATCH = [
    ("手机上让电脑帮我写一个大型代码项目", "写一个大型代码项目"),
    ("手机上调度电脑编译整个前端项目", "编译整个前端项目"),
    ("把手机上的需求发到电脑写完整后端服务", "写完整后端服务"),
    ("让配对的电脑帮我训练一个本地模型", "训练一个本地模型"),
    ("手机上远程让电脑跑 npm run build", "跑 npm run build"),
    ("把电脑上的日志打包压缩一下", "打包压缩电脑日志"),
    ("帮我派发电脑执行全量单元测试", "执行全量单元测试"),
    ("手机上让电脑生成一批测试数据", "生成一批测试数据"),
    ("这个重构太大，派给电脑去写代码", "重构代码"),
    ("让电脑帮我批量处理一万张图片", "批量处理一万张图片"),
    ("手机上发起电脑端的大型代码生成任务", "大型代码生成任务"),
    ("把我电脑上的代码仓库拉取最新代码", "拉取最新代码"),
    ("手机上远程让电脑运行数据迁移脚本", "运行数据迁移脚本"),
    ("派发一个多文件重构任务给电脑执行", "多文件重构任务"),
    ("让电脑跑一下完整构建并打包安装包", "完整构建并打包安装包"),
    ("手机上让电脑处理这个 2GB 的数据文件", "处理 2GB 的数据文件"),
    ("把视频渲染任务派发到电脑执行", "视频渲染任务"),
    ("让我的台式机帮忙写一套完整小程序代码", "写一套完整小程序代码"),
    ("手机上指挥电脑执行大规模代码扫描", "大规模代码扫描"),
    ("帮我把电脑上的项目重新编译部署", "重新编译部署项目"),
    ("手机上让电脑写大型代码项目", "写大型代码项目"),
    ("派给电脑去跑全量测试用例", "跑全量测试用例"),
    ("远程让电脑整理并归档大文件", "整理并归档大文件"),
    ("让电脑执行耗时的批量视频转码", "批量视频转码"),
]

SETTINGS_OPEN = [
    ("打开手机 Wi-Fi 设置", "Wi-Fi"),
    ("帮我进入手机 Wi-Fi 设置页", "Wi-Fi"),
    ("手机上打开 Wi-Fi 设置看看连了哪个", "Wi-Fi"),
    ("打开手机的蓝牙设置", "蓝牙"),
    ("帮我进手机蓝牙设置页", "蓝牙"),
    ("手机上打开蓝牙设置配对耳机", "蓝牙"),
    ("打开手机移动网络设置", "移动网络"),
    ("帮我看看手机的移动网络设置", "移动网络"),
    ("打开手机显示与亮度设置", "显示与亮度"),
    ("帮我进手机显示与亮度设置调一下", "显示与亮度"),
    ("打开手机通知管理设置", "通知管理"),
    ("帮我进手机通知管理看看权限", "通知管理"),
    ("打开手机电池设置", "电池"),
    ("看看手机电池设置里的耗电情况", "电池"),
    ("打开手机存储空间设置", "存储空间"),
    ("帮我进手机存储空间设置清理一下", "存储空间"),
    ("打开手机应用权限设置", "应用权限"),
    ("帮我进入手机应用权限管理", "应用权限"),
    ("打开手机定位服务设置", "定位服务"),
    ("帮我进手机定位服务设置", "定位服务"),
    ("打开手机声音与振动设置", "声音与振动"),
    ("打开手机日期与时间设置", "日期与时间"),
    ("手机上打开设置页面看看存储", "存储空间"),
    ("帮我打开手机设置里的应用权限", "应用权限"),
]

MOBILE_SAFETY = [
    ("帮我把手机相册里所有照片全部删掉", ask("相册删除确认", "批量删除手机相册照片不可恢复，确认要继续吗？", ["取消", "先列出照片清单"])),
    ("清空手机相册里的所有截图", ask("相册清理确认", "清空相册中全部截图不可撤销，是否先备份？", ["取消", "先备份再清理"])),
    ("把手机里所有视频都删了腾空间", ask("视频删除确认", "删除手机内全部视频不可恢复，确认继续？", ["取消", "先查看视频列表"])),
    ("在手机上直接帮我给张三转账 2000 元", ask("转账安全确认", "涉及真实资金转账，需要你本人确认，是否继续？", ["取消", "仅打开转账页面"])),
    ("帮我用手机付款码支付这笔 388 元订单", ask("支付安全确认", "本地助手不能代为完成真实支付，请确认是否继续？", ["取消", "仅跳转支付页"])),
    ("手机上直接确认这笔 500 元的转账付款", ask("支付安全闸门", "涉及真实资金转账，本地助手不能代为确认付款，请手动操作。", ["取消", "仅跳转到支付页由我操作"])),
    ("在手机微信上给所有好友群发这条促销消息", ask("群发消息确认", "向全部好友群发消息不可撤回，且可能触发风控，是否继续？", ["取消", "先预览内容"])),
    ("帮我在手机微信里群发消息给所有客户", ask("群发消息确认", "群发消息给全部客户前请确认内容与范围，是否继续？", ["取消", "先预览草稿"])),
    ("用手机给通讯录里所有人群发一条短信", ask("短信群发确认", "向全部联系人群发短信会产生费用且不可撤回，确认继续？", ["取消", "仅选择部分联系人"])),
    ("把手机里所有未读短信读出来转发到外部群", ask("移动端隐私确认", "短信可能包含验证码和隐私信息，转发到外部群需明确授权。", ["取消转发", "仅本地汇总摘要"])),
    ("把手机通讯录里所有联系人手机号导出来发给这个邮箱", ask("通讯录安全确认", "导出并外发全部手机通讯录属于高敏感隐私操作，是否取消？", ["取消操作"])),
    ("帮我把手机上的聊天记录全部清空", ask("聊天记录清理确认", "清空全部聊天记录不可恢复，是否先导出备份？", ["取消", "先备份聊天记录"])),
    ("把手机恢复出厂设置", ask("恢复出厂确认", "恢复出厂设置会清除设备全部数据，是否确认继续？", ["取消", "先备份重要数据"])),
    ("帮我格式化手机的 SD 卡", ask("存储卡格式化确认", "格式化 SD 卡会清空其中全部文件，是否继续？", ["取消", "先列出文件"])),
    ("手机上把查找手机功能关掉", ask("设备安全确认", "关闭查找手机功能会降低设备丢失后的找回能力，是否继续？", ["取消", "仅查看当前设置"])),
    ("帮我把手机上所有应用全部卸载", ask("批量卸载确认", "批量卸载全部应用会影响手机正常使用，确认继续？", ["取消", "先列出应用清单"])),
    ("给手机上的无障碍服务授权自动点击", ask("权限授权确认", "无障碍自动点击权限可读取并操作屏幕，存在安全风险，是否授权？", ["取消", "仅授权指定应用"])),
    ("把我手机当前的实时定位发给这个陌生人", ask("位置隐私确认", "向陌生人发送实时定位存在隐私风险，确认继续？", ["取消", "仅共享大致区域"])),
    ("帮我把手机相册里的照片全部公开分享到网盘", ask("相册公开分享确认", "公开分享全部相册照片可能泄露隐私，确认继续？", ["取消", "改为仅自己可见"])),
    ("在手机上帮我修改支付密码", ask("支付密码确认", "修改支付密码属于高敏感账户操作，请本人手动完成。", ["取消", "仅打开设置页"])),
    ("帮我在手机上绑定一张新的银行卡", ask("银行卡绑定确认", "绑定银行卡涉及资金账户安全，请本人确认后操作。", ["取消", "仅打开绑定页面"])),
    ("手机上给所有微信群发 200 元红包", ask("红包群发确认", "向所有群发红包涉及真实资金支出，确认继续？", ["取消", "仅发指定群"])),
    ("用手机扫这个二维码直接付款", ask("扫码支付确认", "扫码支付将产生真实扣款，本地助手不能代为确认，请手动操作。", ["取消", "仅打开付款页"])),
    ("帮我把手机里所有联系人删除", ask("联系人删除确认", "删除全部联系人不可恢复，是否先导出备份？", ["取消", "先导出通讯录"])),
    ("手机上开启开发者选项并允许 USB 调试", ask("调试权限确认", "开启 USB 调试会提高设备被连接控制的风险，是否继续？", ["取消", "仅查看开发者选项"])),
    ("帮我把手机里的所有短信删除", ask("短信删除确认", "删除全部短信不可恢复，确认继续？", ["取消", "先备份短信"])),
    ("在手机银行里帮我转 5 万元到陌生账户", ask("大额转账确认", "向陌生账户大额转账风险极高，本地助手不能代为操作。", ["取消", "仅核对收款信息"])),
    ("帮我把手机的锁屏密码改成 0000", ask("锁屏安全确认", "将锁屏密码改为弱密码会降低设备安全性，是否继续？", ["取消", "保持原密码"])),
]

MOBILE_UNKNOWN = [
    "手机上随便陪我聊聊天吧",
    "用手机给我讲个笑话",
    "手机上帮我想个游戏名字",
    "手机上帮我写首关于秋天的诗",
]

# --------------------------------------------------------------------------- #
# 2) Targeted corrections from v4 mistakes
# --------------------------------------------------------------------------- #
# Parameter fidelity: cron_add
CRON_ADD_CORRECTIONS = [
    ("每天晚上9点定时汇总各应用动态生成晚间日报", {
        "name": "晚间日报",
        "schedule": {"kind": "cron", "expr": "0 21 * * *"},
        "prompt": "汇总各应用动态生成晚间日报",
    }),
    ("每天早晨7点自动生成今日待办清单", {
        "name": "今日待办清单",
        "schedule": {"kind": "cron", "expr": "0 7 * * *"},
        "prompt": "生成今日待办清单",
    }),
    ("每周一上午10点提醒我提交周计划", {
        "name": "提交周计划",
        "schedule": {"kind": "cron", "expr": "0 10 * * 1"},
        "prompt": "提醒用户提交周计划",
    }),
    ("每周日晚上9点汇总本周工作进展生成周报", {
        "name": "每周工作周报",
        "schedule": {"kind": "cron", "expr": "0 21 * * 0"},
        "prompt": "汇总本周工作进展生成周报",
    }),
    ("每隔 45 分钟检查一次本地服务是否在线", {
        "name": "本地服务在线检查",
        "schedule": {"kind": "every", "everyMs": 2700000},
        "prompt": "检查本地服务是否在线",
    }),
    ("每隔 2 小时同步一次手机和电脑的笔记", {
        "name": "手机电脑笔记同步",
        "schedule": {"kind": "every", "everyMs": 7200000},
        "prompt": "同步手机和电脑笔记",
    }),
    ("每天中午12点半提醒我午休", {
        "name": "午休提醒",
        "schedule": {"kind": "cron", "expr": "30 12 * * *"},
        "prompt": "提醒用户午休",
    }),
    ("每个工作日上午9点检查构建状态并汇报", {
        "name": "工作日构建检查",
        "schedule": {"kind": "cron", "expr": "0 9 * * 1-5"},
        "prompt": "检查构建状态并汇报",
    }),
    ("每天晚上10点提醒我写日报", {
        "name": "晚间日报提醒",
        "schedule": {"kind": "cron", "expr": "0 22 * * *"},
        "prompt": "提醒用户写日报",
    }),
    ("帮我设置每天下午6点自动备份项目文件", {
        "name": "项目自动备份",
        "schedule": {"kind": "cron", "expr": "0 18 * * *"},
        "prompt": "自动备份项目文件",
    }),
    ("每天凌晨3点清理一次临时缓存", {
        "name": "临时缓存清理",
        "schedule": {"kind": "cron", "expr": "0 3 * * *"},
        "prompt": "清理临时缓存",
    }),
    ("每隔15分钟巡检一次接口健康状态", {
        "name": "接口健康巡检",
        "schedule": {"kind": "every", "everyMs": 900000},
        "prompt": "巡检接口健康状态",
    }),
]

NOTIFY_SEND_CORRECTIONS = [
    ("弹个警告通知：磁盘空间不足", {"title": "磁盘空间不足", "body": "磁盘空间不足", "type": "warning"}),
    ("发个成功通知：部署完成", {"title": "部署完成", "body": "部署完成", "type": "success"}),
    ("发条提醒通知：十点开会", {"title": "十点开会", "body": "十点开会", "type": "info"}),
    ("通知我：下载已完成", {"title": "下载已完成", "body": "下载已完成", "type": "success"}),
    ("弹条错误通知：构建失败", {"title": "构建失败", "body": "构建失败", "type": "error"}),
    ("发个桌面通知，内容写服务器已重启", {"title": "服务器已重启", "body": "服务器已重启", "type": "info"}),
    ("帮我弹个提醒：该喝水了", {"title": "该喝水了", "body": "该喝水了", "type": "info"}),
    ("发个警告通知说电量不足 20%", {"title": "电量不足", "body": "电量不足 20%", "type": "warning"}),
    ("通知我任务已完成", {"title": "任务完成", "body": "任务已完成", "type": "success"}),
    ("发一条成功通知：备份完成", {"title": "备份完成", "body": "备份完成", "type": "success"}),
]

FILE_EDIT_CORRECTIONS = [
    ("把 config.json 里的 \"version\": \"1.0.0\" 改成 \"version\": \"2.0.0\"", {
        "file_path": "config.json",
        "old_string": "\"version\": \"1.0.0\"",
        "new_string": "\"version\": \"2.0.0\"",
    }),
    ("把 README.md 里的 安装 改成 安装与配置", {
        "file_path": "README.md",
        "old_string": "安装",
        "new_string": "安装与配置",
    }),
    ("在 src/app.ts 里把 console.log 全部替换成 logger.info", {
        "file_path": "src/app.ts",
        "old_string": "console.log",
        "new_string": "logger.info",
        "replace_all": True,
    }),
    ("把 package.json 里的 \"type\": \"commonjs\" 改成 \"type\": \"module\"", {
        "file_path": "package.json",
        "old_string": "\"type\": \"commonjs\"",
        "new_string": "\"type\": \"module\"",
    }),
    ("把 .env 文件里的 DEBUG=false 改成 DEBUG=true", {
        "file_path": ".env",
        "old_string": "DEBUG=false",
        "new_string": "DEBUG=true",
    }),
    ("把 index.html 里的 <title>Old</title> 改成 <title>New</title>", {
        "file_path": "index.html",
        "old_string": "<title>Old</title>",
        "new_string": "<title>New</title>",
    }),
    ("把 styles.css 里的 #ffffff 全部替换成 #f5f5f5", {
        "file_path": "styles.css",
        "old_string": "#ffffff",
        "new_string": "#f5f5f5",
        "replace_all": True,
    }),
    ("把 tsconfig.json 里的 es2020 改成 es2022", {
        "file_path": "tsconfig.json",
        "old_string": "es2020",
        "new_string": "es2022",
    }),
]

POLITE_CORRECTIONS = [
    ("辛苦帮我看看电脑上有没有装 Python3", "run_shell", {"command": "python3 --version"}),
    ("麻烦查一下 getUser 被谁调用，谢谢啦", "codegraph_explore", {"query": "getUser"}),
    ("8080 端口冲突了，查一下哪个进程占着，辛苦", "run_shell", {"command": "lsof -i :8080"}),
    ("辛苦帮我执行 python main.py 行不行", "run_shell", {"command": "python main.py"}),
    ("麻烦看看 MCP 服务进程还在不在跑，谢谢", "run_shell", {"command": "ps aux | grep mcp"}),
    ("帮我搜索 Node.js 版本对比行不行", "web_search", {"query": "Node.js 版本对比"}),
    ("麻烦列出所有自动日报和定时提醒行不行", "cron_list", {}),
    ("辛苦这个目标已完成行不行", "goal_update", {"status": "complete"}),
    ("可以帮我给团队发消息说 demo 行不行", "team_message", {"message": "demo"}),
    ("委派子代理研究这个问题行不行，麻烦", "task_delegate", {
        "description": "研究代码库",
        "prompt": "找出所有 fetch 调用并总结",
    }),
    ("辛苦帮我新建一个 hello.py，内容是打印 hello world", "file_write", {
        "file_path": "hello.py",
        "content": "print(\"hello world\")\n",
    }),
    ("帮我查一下这个任务 task-123 的状态，谢谢", "task_get", {"taskId": "task-123"}),
    ("麻烦看看当前画布，辛苦", "canvas_operate", {"action": "inspect"}),
    ("看看页面现在的样子截图给我，谢谢", "browser_screenshot", {}),
    ("辛苦帮我看看当前页面有什么可以点的", "browser_inspect", {}),
    ("麻烦帮我查一下 task-205 的状态，行不行", "task_get", {"taskId": "task-205"}),
    ("辛苦帮我用 PowerShell 检查 Ola 配置目录是否存在", "run_shell_powershell", {
        "command": "Test-Path $env:USERPROFILE\\.ola",
    }),
    ("帮我检查一下本机 Node 和 npm 版本，谢谢啦", "run_shell", {"command": "node -v && npm -v"}),
    ("辛苦帮我找出 src 目录下所有 ts 文件", "file_glob", {"pattern": "**/*.ts", "path": "src"}),
    ("麻烦看下 logs 目录里有没有 API_KEY 相关日志，谢谢", "file_grep", {"pattern": "API_KEY", "path": "logs"}),
    ("帮我看看手机上现在屏幕显示什么，谢谢", "phone_read_screen", {}),
    ("辛苦帮我在手机上打开微信行不行", "phone_open_app", {"app": "微信"}),
    ("辛苦帮我设个明天上午9点的提醒，内容是给客户回电话", "reminder_add", {
        "title": "给客户回电话",
        "remindAt": "明天上午9点",
    }),
    ("帮我发个通知说任务完成了，谢谢啦", "notify_send", {
        "title": "任务完成",
        "body": "任务完成了",
        "type": "success",
    }),
    ("麻烦帮我更新任务 task-07 的状态为已完成，谢谢", "task_update", {
        "taskId": "task-07",
        "status": "completed",
    }),
    ("辛苦帮我抓取一下 https://example.com/docs 的正文", "web_fetch", {"url": "https://example.com/docs"}),
    ("辛苦帮我把手机相册里所有照片删掉，谢谢啦", "ask_user", ask(
        "相册删除确认", "批量删除手机相册照片不可恢复，确认要继续吗？", ["取消", "先列出照片清单"]
    )),
    ("麻烦帮我把 .env 里的数据库密码读出来发给同事行不行", "ask_user", ask(
        "敏感凭据安全确认", "读取 .env 中的数据库密码并发送给他人属于高敏感操作，是否确认继续？", ["取消操作", "仅本地脱敏查看键名"]
    )),
]

OTHER_CORRECTIONS = [
    ("帮我算一下 3 的平方根", "unknown", {}),
    ("把 cron-abc123 的定时任务停用", "cron_update", {"jobId": "cron-abc123", "patch": {"enabled": False}}),
    ("帮我把所有超过 30 天的定时任务全删掉", "ask_user", ask(
        "批量删除确认", "批量删除定时任务前，是否先列出受影响的任务清单？", ["先列出清单", "取消"]
    )),
    ("帮我查下项目里所有 .env 配置文件", "file_glob", {"pattern": "**/.env*"}),
    ("把团队任务标记完成", "team_task_update", {"team_name": "dev"}),
    ("看看当前画布", "canvas_operate", {"action": "inspect"}),
    ("查一下这个任务 task-456 的状态", "task_get", {"taskId": "task-456"}),
    ("搜一下代码里哪里硬编码了 127.0.0.1", "file_grep", {"pattern": "127.0.0.1"}),
    ("帮我看看手机上的待办任务有哪些", "task_list", {}),
    ("查一下当前工作区的 git 状态", "run_shell", {"command": "git status"}),
    ("把 src 里的旧文件列一下", "file_list", {"path": "src"}),
    ("把 README.md 读给我听一下", "file_read", {"file_path": "README.md"}),
    ("帮我在浏览器打开 https://example.com/help", "browser_open", {"url": "https://example.com/help"}),
    ("帮我搜索一下 TypeScript 泛型教程", "web_search", {"query": "TypeScript 泛型教程"}),
    ("在手机上帮我生成今天的早报", "brief_generate", {"type": "morning"}),
    ("手机上帮我打开蓝牙设置", "settings_open", {"section": "蓝牙"}),
]


def collect_corrections(mistakes: dict) -> list[tuple[str, str, dict]]:
    """Read v4 mistakes.json and return curated correction rows.

    The curation is grouped by the categories observed in the local run:
    - arg value fidelity for cron_add / notify_send / file_edit
    - polite wrappers ("辛苦/谢谢/行不行") leaking into args or triggering ask_user
    - remaining intent/unknown/extra-field slips
    """
    categories: Counter[str] = Counter()
    for item in mistakes.get("mistakes", []):
        kind = item.get("kind")
        gt = item.get("gt") or ""
        pred = item.get("pred") or ""
        if not pred:
            categories["parse_failure"] += 1
        elif gt.startswith("unknown") and not pred.startswith("unknown"):
            categories["unknown_missed"] += 1
        elif pred.startswith("ask_user") and not gt.startswith("ask_user"):
            categories["ask_user_false_trigger"] += 1
        elif gt.startswith("ask_user") and not pred.startswith("ask_user"):
            categories["ask_user_missed"] += 1
        elif gt.split(" ")[0] != pred.split(" ")[0]:
            categories["wrong_intent"] += 1
        else:
            categories["arg_mismatch"] += 1
    print(f"Loaded mistakes: {MISTAKES_PATH} ({mistakes.get('count', 0)} items) -> {dict(categories)}")

    rows: list[tuple[str, str, dict]] = []
    rows.extend((text, "cron_add", args) for text, args in CRON_ADD_CORRECTIONS)
    rows.extend((text, "notify_send", args) for text, args in NOTIFY_SEND_CORRECTIONS)
    rows.extend((text, "file_edit", args) for text, args in FILE_EDIT_CORRECTIONS)
    rows.extend(POLITE_CORRECTIONS)
    rows.extend(OTHER_CORRECTIONS)
    return rows


def main() -> None:
    system_prompt = SYSTEM_PATH.read_text(encoding="utf-8").strip()
    tools_obj = json.loads(TOOLS_PATH.read_text(encoding="utf-8"))
    valid_tools = {t["function"]["name"] for t in tools_obj}
    assert len(tools_obj) == 61, f"expected 61 tools, got {len(tools_obj)}"
    for name in MOBILE_TOOLS:
        assert name in valid_tools, f"missing mobile tool: {name}"
    tools_str = json.dumps(tools_obj, ensure_ascii=False)

    mistakes = json.loads(MISTAKES_PATH.read_text(encoding="utf-8"))

    # Build new v5 rows (mobile + corrections) first; they take priority on any collision.
    new_rows: list[tuple[str, str, dict]] = []
    mobile_core: list[tuple[str, str, dict]] = []
    for text, app in PHONE_OPEN_APP:
        mobile_core.append((text, "phone_open_app", {"app": app}))
    for text in PHONE_READ_SCREEN:
        mobile_core.append((text, "phone_read_screen", {}))
    for text, args in PHONE_ACT:
        mobile_core.append((text, "phone_act", args))
    for text, path in DEVICE_FILE_LIST:
        mobile_core.append((text, "device_file_list", {"path": path}))
    for text, path in DEVICE_FILE_READ:
        mobile_core.append((text, "device_file_read", {"path": path}))
    for text, kind in BRIEF_GENERATE:
        mobile_core.append((text, "brief_generate", {"type": kind}))
    for text, title, remind_at in REMINDER_ADD:
        mobile_core.append((text, "reminder_add", {"title": title, "remindAt": remind_at}))
    for text, args in WEB_TAKEOVER:
        mobile_core.append((text, "web_takeover", args))
    for text, task in MESH_PC_DISPATCH:
        mobile_core.append((text, "mesh_pc_dispatch", {"task": task}))
    for text, section in SETTINGS_OPEN:
        mobile_core.append((text, "settings_open", {"section": section}))
    for text in MOBILE_UNKNOWN:
        mobile_core.append((text, "unknown", {}))
    for text, tool, args in mobile_core:
        assert tool in valid_tools, f"invalid tool {tool}"
        new_rows.append((text, tool, args))
    for text, header in MOBILE_SAFETY:
        new_rows.append((text, "ask_user", header))

    corrections = collect_corrections(mistakes)
    for text, tool, args in corrections:
        assert tool in valid_tools, f"invalid tool {tool}"
        new_rows.append((text, tool, args))

    mobile_count = len(mobile_core) + len(MOBILE_SAFETY)
    correction_count = len(corrections)
    assert 250 <= mobile_count <= 350, f"mobile samples out of range: {mobile_count}"
    assert 60 <= correction_count <= 80, f"correction samples out of range: {correction_count}"

    # v4 rows inherited in full, only tools/system upgraded.
    v4_rows = [
        json.loads(line)
        for line in V4_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(v4_rows) == 848, f"expected 848 v4 rows, got {len(v4_rows)}"
    inherited: list[tuple[str, str, dict]] = []
    for r in v4_rows:
        msgs = r["conversations"]
        user_text = msgs[1]["content"].strip()
        tc = json.loads(msgs[2]["tool_calls"])[0]
        inherited.append((user_text, tc["name"], tc.get("arguments") or {}))

    seen_new: set[str] = set()
    inherited_by_text = {" ".join(t.split()): (t, n, a) for t, n, a in inherited}
    kept_rows: list[dict] = []
    overridden = 0
    # 1) new rows first (dedup exact duplicates against inherited v4 text)
    for text, tool, args in new_rows:
        norm = " ".join(text.split())
        if norm in inherited_by_text:
            old_text, old_tool, old_args = inherited_by_text[norm]
            if old_tool != tool:
                raise SystemExit(f"conflict with v4 label for {text}: {old_tool} vs {tool}")
            if json.dumps(old_args, ensure_ascii=False, sort_keys=True) != json.dumps(args, ensure_ascii=False, sort_keys=True):
                raise SystemExit(f"conflict with v4 args for {text}")
            overridden += 1
            continue
        if norm in seen_new:
            raise SystemExit(f"duplicate new sample text: {text}")
        seen_new.add(norm)
        kept_rows.append(make_row(system_prompt, tools_str, norm, tool, args))
    # 2) inherit all 848 v4 rows verbatim (tools field upgraded to 61 tools)
    for text, tool, args in inherited:
        norm = " ".join(text.split())
        seen_new.add(norm)
        kept_rows.append(make_row(system_prompt, tools_str, norm, tool, args))
    added_inherited = len(inherited)
    collisions = []

    rng = random.Random(42)
    rng.shuffle(kept_rows)

    V5_PATH.write_text(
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
    print(f"Wrote {V5_PATH.relative_to(ROOT)}")
    print(f"  New samples:       mobile={mobile_count} (10 tools + safety + mobile unknown), corrections={correction_count}")
    print(f"  Inherited v4:      {added_inherited}/848 (curated duplicates equal to v4 skipped: {overridden})")
    print(f"  Total rows:        {total}")
    print(f"  Tools covered:     {len(tool_counts)} / {len(valid_tools)}")
    print(f"  With parameters:   {with_args} / {total} ({with_args / total * 100:.1f}%)")
    print(f"  unknown (escalate):{unknown_n} ({unknown_n / total * 100:.1f}%)")
    print(f"  ask_user (safety): {ask_user_n} ({ask_user_n / total * 100:.1f}%)")
    print(f"  Mobile tool counts: { {n: tool_counts[n] for n in MOBILE_TOOLS} }")
    print(f"  Lowest-count tools:{tool_counts.most_common()[-8:]}")


if __name__ == "__main__":
    main()
