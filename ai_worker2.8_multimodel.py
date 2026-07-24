#!/usr/bin/env python3
"""
多模型 AI Agent 工作台 — PyQt5 WebView 渲染版（持久会话 • 记忆版 • 支持附件上传）
• Playwright 后台维持一个浏览器页面，保留对话历史
• QWebEngineView (Chromium) 原生渲染答案，含 MathJax/KaTeX 公式支持
• 实时抓取并显示模型网站可见的思考过程与答案 DOM，不再等待整段生成完成
• 普通聊天与 Agent 多轮模型调用均支持流式显示；mode='full' 可返回思考文本
• 登录状态持久化，首次登录后无需再登录
• mode='text' 调用时返回清洗文本 + Markdown 代码块列表
• 支持上传文件（点击 📎 按钮，支持多选，按钮始终可见）
• AI 调用工具/上传文件需用户授权，弹窗提供“允许AI更改 / 直接执行”
• 支持多轮工具调用（组合拳），AI 回答中有工具调用则执行，无则结束
• 模块化架构：AuthManager / ToolExecutor / AgentEngine 三层分离
• 修复 Agent 模式提交卡死：使用 queue + Event 替代 run_coroutine_threadsafe
• 修复 Agent 上下文丢失：对话历史跨轮次累积
• 修复发送后一直转圈：session 循环周期性唤醒事件循环 + agent 超时保护
• 修复跨线程 UI 操作导致堆损坏：QTimer 无 parent + pyqtSignal 跨线程通信
• 工具授权提供“允许AI更改 / 直接执行”双分支，避免含糊的允许/拒绝语义
• Ultra 模式增强：xhigh reasoning effort + dynamic workflow orchestration + adversarial verification
• 设置中心集中管理路径、提示词、思考档位、等待时间、确认/修正开关与检查命令
• 生成代码后执行真实语法/运行检查，回传退出码与控制台输出，并支持 UI 截图复核
• Agent 支持 NEED_USER_INPUT 跨消息澄清，下一条用户输入可继续原任务
• Agent 改为增量提示：工具后仅发送工具结果，不再重复原问题与完整历史
• PASS/NO 改为隐藏的一次性机器协议，格式异常直接熔断而非循环
• image 模式使用模型级/语义级 DOM 抓取，并支持纯图片或 Canvas 回答

需要安装: pip install PyQt5 PyQtWebEngine playwright

# v2.8 改进: logging 模块、shlex.quote防注入、动态轮询、历史截断、4个新提供商、搜索框、进度条、docstring
"""
import asyncio
import datetime
import logging

import os
import sys
import threading
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.FileHandler("ai_worker.log", encoding="utf-8"), logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger("ai_worker")

# 全局异常钩子 — 捕获未处理异常并记录到日志
def _global_excepthook(exc_type, exc_value, exc_traceback):
    log.critical("未捕获异常", exc_info=(exc_type, exc_value, exc_traceback))

def _thread_excepthook(args):
    log.critical("线程未捕获异常: %s", args.exc_value, exc_info=args.exc_info)

sys.excepthook = _global_excepthook
threading.excepthook = _thread_excepthook

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
import queue as queue_mod
import re
import threading
import time
import platform
import subprocess
import concurrent.futures
import copy
import shlex
from pathlib import Path
from PyQt5.QtCore import Qt, QTimer, QUrl, pyqtSignal
from PyQt5.QtGui import QFont, QColor, QPainter, QPainterPath, QPen, QLinearGradient, QRadialGradient, QBrush
from PyQt5.QtWebEngineWidgets import QWebEngineView, QWebEnginePage, QWebEngineProfile
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLineEdit, QPushButton, QProgressBar, QToolBar, QAction,
    QMessageBox, QFileDialog, QLabel, QSlider, QTextEdit, QDockWidget, QDialog,
    QFrame, QSizePolicy, QTabWidget, QFormLayout, QSpinBox, QCheckBox,
    QComboBox, QDialogButtonBox, QGroupBox, QPlainTextEdit, QScrollArea,
    QListWidget, QListWidgetItem, QAbstractItemView
)
from playwright.async_api import async_playwright
import json
import numpy as np

_hidden_window = None

if platform.system() == "Windows":
    SW_HIDE = 0
    SW_SHOWNORMAL = 1
else:
    SW_HIDE = None
    SW_SHOWNORMAL = None


def normalize_indent(code: str) -> str:
    """将代码每行缩进修正到最近的4的倍数，距离相同往下取整"""
    result = []
    for line in code.split('\n'):
        stripped = line.lstrip()
        if not stripped:
            result.append('')
            continue
        leading = line[:len(line) - len(stripped)]
        spaces = len(leading.replace('\t', '    '))
        if spaces > 0:
            q, r = divmod(spaces, 4)
            new_spaces = q * 4 if r <= 2 else (q + 1) * 4
        else:
            new_spaces = 0
        result.append(' ' * new_spaces + stripped)
    return '\n'.join(result)


def clean_text(text: str) -> str:
    """清洗纯文本：去除首尾空白，压缩连续空行，合并短行（可选）"""
    lines = text.splitlines()
    cleaned = []
    for line in lines:
        line = line.rstrip()
        # 跳过 UI 按钮标签（DeepSeek 界面复制/下载按钮）
        if line.strip() in ("复制", "下载", "编辑", "删除", "分享", "Copy", "Download"):
            continue
        if line.strip():
            cleaned.append(line)
        else:
            if cleaned and cleaned[-1] != "":
                cleaned.append("")
    result = []
    prev_empty = False
    for line in cleaned:
        if line == "":
            if not prev_empty:
                result.append("")
                prev_empty = True
        else:
            result.append(line)
            prev_empty = False
    merged = []
    i = 0
    while i < len(result):
        is_indented = result[i] and (result[i][0] == ' ' or result[i][0] == '\t')
        if not is_indented and len(result[i]) < 20 and i + 1 < len(result) and result[i + 1] != "":
            merged.append(result[i] + " " + result[i + 1])
            i += 2
        else:
            merged.append(result[i])
            i += 1
    return "\n".join(merged).strip()


# ════════ 配置中心 ════════
APP_DIR = os.path.dirname(os.path.abspath(__file__))
SETTINGS_FILE = os.path.join(APP_DIR, "ai_worker_settings.json")
USER_DATA_DIR = "./chrome_profile"       # 向后兼容默认值；运行时优先读取 AppSettings
DEEPSEEK_URL = "https://chat.deepseek.com/"

DEFAULT_SETTINGS = {
    "paths": {
        "user_data_dir": "./chrome_profile",
        "agent_config_file": "./agent.json",
        "agent_work_dir": "./Agent_work",
        "screenshot_dir": "./Agent_work/screenshots",
        "history_file": "./ai_worker_history.json"
    },
    "network": {
        "deepseek_url": "https://chat.deepseek.com/",
        "headless": True,
        "force_deep_think": True,
        "provider": "deepseek",
        "model": "pro",
        "providers": {
            "deepseek": {
                "label": "DeepSeek 网页版",
                "url": "https://chat.deepseek.com/",
                "input_selectors": [
                    "textarea[placeholder*='发送消息']",
                    "textarea",
                    "[contenteditable='true']"
                ],
                "answer_selectors": [
                    ".ds-markdown",
                    "[data-message-author-role='assistant'] [class*='markdown']",
                    "[data-message-author-role='assistant']",
                    "[data-role='assistant'] [class*='markdown']",
                    "[data-role='assistant']",
                    "[class*='assistant'] [class*='markdown']",
                    "[class*='assistant-message']",
                    "[class*='answer'] [class*='markdown']"
                ],
                "stop_selectors": [
                    "button:has-text('停止生成')", "button:has-text('停止')",
                    "[data-testid='stop-generation']", "[data-testid*='stop']",
                    ".stop-generation-btn", "button[aria-label*='停止生成']",
                    "button[aria-label*='Stop generating']"
                ],
                "send_selectors": [
                    "button[aria-label*='发送']", "button[aria-label*='Send']",
                    "button:has(svg[class*='send'])", "div[class*='input'] button:last-child"
                ],
                "upload_button_selectors": [
                    "button:has-text('上传')", "button:has-text('附件')", "button:has-text('📎')",
                    "[aria-label*='上传']", "[aria-label*='附件']", "[aria-label*='upload']"
                ],
                "model_button_selectors": [
                    "button[aria-haspopup='listbox']", "[role='combobox']",
                    "button:has-text('DeepSeek')", "button:has-text('模型')",
                    "[aria-label*='模型']", "[aria-label*='model']"
                ],
                "models": {
                    "flash": {"label": "快速模式（flash）", "deep_think": False, "vision": False,
                              "activation_texts": ["快速模式", "Flash"]},
                    "pro": {"label": "专家模式（pro）", "deep_think": True, "vision": False,
                            "activation_texts": ["专家模式", "Pro", "深度思考", "DeepThink"]},
                    "image": {"label": "识图模式（image）", "deep_think": False, "vision": True,
                              "activation_texts": ["识图模式", "Image", "图片理解", "视觉"],
                              "answer_selectors": [
                                  ".ds-markdown",
                                  "[data-message-author-role='assistant']",
                                  "[data-role='assistant']",
                                  "[class*='assistant-message']",
                                  "[class*='assistant'] [class*='content']",
                                  "[class*='answer']"
                              ]}
                }
            },
            "qwen": {
                "label": "Qwen Chat",
                "url": "https://chat.qwen.ai/",
                "input_selectors": ["textarea", "[contenteditable='true']"],
                "answer_selectors": [".qwen-markdown", "[class*='markdown']", "[data-role='assistant']"],
                "stop_selectors": ["button[aria-label*='Stop']", "button:has-text('停止')", "[data-testid*='stop']"],
                "send_selectors": ["button[aria-label*='Send']", "button[aria-label*='发送']", "button[type='submit']"],
                "upload_button_selectors": ["[aria-label*='upload']", "[aria-label*='上传']", "button:has-text('附件')"],
                "models": {
                    "default": {"label": "Qwen 默认模型", "deep_think": False, "vision": True,
                                "activation_texts": []}
                }
            },
            "kimi": {
                "label": "Kimi",
                "url": "https://www.kimi.com/",
                "input_selectors": ["textarea", "[contenteditable='true']"],
                "answer_selectors": [".markdown", "[class*='markdown']", "[data-role='assistant']"],
                "stop_selectors": ["button[aria-label*='Stop']", "button:has-text('停止')", "[class*='stop']"],
                "send_selectors": ["button[aria-label*='Send']", "button[aria-label*='发送']", "button[type='submit']"],
                "upload_button_selectors": ["[aria-label*='upload']", "[aria-label*='上传']", "button:has-text('附件')"],
                "models": {
                    "default": {"label": "Kimi 默认模型", "deep_think": False, "vision": True,
                                "activation_texts": []}
                }
            },
            "doubao": {
                "label": "豆包",
                "url": "https://www.doubao.com/chat/",
                "input_selectors": ["textarea", "[contenteditable='true']", "div[class*='input']"],
                "answer_selectors": ["[class*='markdown']", "[data-role='assistant']", "[class*='message-content']"],
                "stop_selectors": ["button:has-text('停止')", "button[aria-label*='stop']", "[class*='stop']"],
                "send_selectors": ["button[aria-label*='发送']", "button[type='submit']", "button:has(svg)"],
                "upload_button_selectors": ["[aria-label*='上传']", "[aria-label*='附件']", "button:has-text('📎')"],
                "model_button_selectors": ["[role='combobox']", "button:has-text('模型')", "button:has-text('豆包')"],
                "models": {
                    "default": {"label": "豆包默认模型", "deep_think": False, "vision": True,
                                "activation_texts": []},
                    "deepthink": {"label": "深度思考模式", "deep_think": True, "vision": False,
                                  "activation_texts": ["深度思考", "DeepThink"]}
                }
            },
            "yiyan": {
                "label": "文心一言",
                "url": "https://yiyan.baidu.com/",
                "input_selectors": ["textarea", "[contenteditable='true']", "div[class*='input']"],
                "answer_selectors": ["[class*='markdown']", "[data-role='assistant']", "[class*='answer']", "[class*='content']"],
                "stop_selectors": ["button:has-text('停止')", "button[aria-label*='stop']", "[class*='stop']"],
                "send_selectors": ["button[aria-label*='发送']", "button[type='submit']", "button:has(svg)"],
                "upload_button_selectors": ["[aria-label*='上传']", "[aria-label*='附件']"],
                "model_button_selectors": ["[role='combobox']", "button:has-text('模型')", "button:has-text('一言')"],
                "models": {
                    "default": {"label": "文心一言默认", "deep_think": False, "vision": True,
                                "activation_texts": []},
                    "turbo": {"label": "Turbo 快速模式", "deep_think": False, "vision": False,
                              "activation_texts": ["Turbo", "快速"]}
                }
            },
            "chatglm": {
                "label": "智谱清言",
                "url": "https://chatglm.cn/",
                "input_selectors": ["textarea", "[contenteditable='true']", "div[class*='input']"],
                "answer_selectors": ["[class*='markdown']", "[data-role='assistant']", "[class*='message']"],
                "stop_selectors": ["button:has-text('停止')", "button[aria-label*='stop']", "[class*='stop']"],
                "send_selectors": ["button[aria-label*='发送']", "button[type='submit']", "button:has(svg)"],
                "upload_button_selectors": ["[aria-label*='上传']", "[aria-label*='附件']"],
                "model_button_selectors": ["[role='combobox']", "button:has-text('模型')", "button:has-text('清言')"],
                "models": {
                    "default": {"label": "GLM 默认模型", "deep_think": False, "vision": True,
                                "activation_texts": []},
                    "glm4": {"label": "GLM-4", "deep_think": False, "vision": True,
                             "activation_texts": ["GLM-4", "glm4"]}
                }
            },
            "yuanbao": {
                "label": "腾讯元宝",
                "url": "https://yuanbao.tencent.com/chat/",
                "input_selectors": ["textarea", "[contenteditable='true']", "div[class*='input']"],
                "answer_selectors": ["[class*='markdown']", "[data-role='assistant']", "[class*='message']"],
                "stop_selectors": ["button:has-text('停止')", "button[aria-label*='stop']", "[class*='stop']"],
                "send_selectors": ["button[aria-label*='发送']", "button[type='submit']", "button:has(svg)"],
                "upload_button_selectors": ["[aria-label*='上传']", "[aria-label*='附件']"],
                "model_button_selectors": ["[role='combobox']", "button:has-text('模型')", "button:has-text('元宝')"],
                "models": {
                    "default": {"label": "元宝默认模型", "deep_think": False, "vision": True,
                                "activation_texts": []},
                    "deepseek": {"label": "DeepSeek 模型", "deep_think": False, "vision": False,
                                 "activation_texts": ["DeepSeek", "deepseek"]}
                }
            }
        }
    },
    "ui": {
        "theme": "dark",
        "default_depth": "medium",
        "auto_scroll_during_generation": True,
        "collapse_agent_call_after_finish": True,
        "collapse_thinking_after_finish": True,
        "thinking_max_height": 240,
        "render_raw_html": True,
        "history_sidebar_visible": True
    },
    "timeouts": {
        "tool_seconds": 60,
        "agent_request_seconds": 600,
        "agent_total_seconds": 600,
        "page_navigation_ms": 60000,
        "input_visible_ms": 30000,
        "upload_wait_ms": 3000,
        "stream_poll_ms": 200,
        "stream_fast_poll_ms": 100,
        "stream_stable_checks": 7,
        "final_verify_wait_ms": 550,
        "final_dom_wait_ms": 300,
        "screenshot_delay_seconds": 1
    },
    "agent": {
        "base_prompt": "你是一个 Agent，可使用工具完成任务。",
        "project_context": "项目：E:\\\\语音助手，代码在 AIs/ 下。",
        "confirm_task_finish_with_ai": True,
        "confirm_tool_calls_with_ai": True,
        "allow_ai_correction": True,
        "require_user_authorization": True,
        "auto_code_check": True,
        "send_check_output_to_ai": True,
        "allow_ui_screenshot": True,
        "auto_screenshot_after_ui_code": False,
        "auto_run_after_check": False,
        "max_console_chars": 8000,
        "max_history_chars": 30000,
        "max_repeat_tool_calls": 2,
        "max_ai_revisions_per_round": 1,
        "intent_confidence_threshold": 0.90,
        "clarify_one_question_at_a_time": True,
        "incremental_agent_prompts": True,
        "strict_control_protocol": True,
        "max_control_checks_per_phase": 1,
        "todo_for_complex_tasks": True,
        "mandatory_post_code_review": True,
        "require_ui_review": True,
        "require_output_review": True,
        "depth_modes": {
            "fast": {
                "label": "快", "max_rounds": 5,
                "instruction": "快速判断任务，必要时调用最少工具并直接给出结论。"
            },
            "medium": {
                "label": "中", "max_rounds": 8,
                "instruction": "先思考再调用工具，完成后检查关键结果。"
            },
            "smarter": {
                "label": "深", "max_rounds": 15,
                "instruction": "拆解任务、规划顺序、逐步执行验证，再给出答案。"
            },
            "ultra": {
                "label": "极", "max_rounds": 25,
                "instruction": "全面拆解、动态编排、逐步验证、对抗性复核并自我审查。"
            }
        }
    },
    "verification": {
        "commands": {
            ".py": [["{python}", "-m", "py_compile", "{file}"]],
            ".js": [["node", "--check", "{file}"]],
            ".mjs": [["node", "--check", "{file}"]],
            ".json": [["{python}", "-m", "json.tool", "{file}"]],
            ".html": [["{python}", "-c", "from html.parser import HTMLParser; HTMLParser().feed(open(r'{file}',encoding='utf-8').read()); print('HTML parse OK')"]]
        },
        "run_commands": {
            ".py": [["{python}", "{file}"]]
        },
        "ui_extensions": [".py", ".html", ".htm", ".js"]
    }
}


def _deep_merge(base, override):
    result = copy.deepcopy(base)
    if not isinstance(override, dict):
        return result
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


class AppSettings:
    """JSON 持久化设置；高级 JSON 页可编辑全部运行参数与常量。"""
    def __init__(self, path=SETTINGS_FILE):
        self.path = path
        self.data = copy.deepcopy(DEFAULT_SETTINGS)
        self.load()

    def load(self):
        try:
            if os.path.exists(self.path):
                with open(self.path, "r", encoding="utf-8") as f:
                    user_data = json.load(f)
                self.data = _deep_merge(DEFAULT_SETTINGS, user_data)
            else:
                self.save()
        except Exception as exc:
            log.warning("读取设置失败，使用默认: %s", exc)
            self.data = copy.deepcopy(DEFAULT_SETTINGS)

    def save(self):
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.path)

    def get(self, dotted_key, default=None):
        cur = self.data
        for part in dotted_key.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def set(self, dotted_key, value):
        parts = dotted_key.split(".")
        cur = self.data
        for part in parts[:-1]:
            cur = cur.setdefault(part, {})
        cur[parts[-1]] = value

    def resolve_path(self, dotted_key, default=""):
        """解析配置中的路径为绝对路径（支持环境变量展开）。"""
        value = str(self.get(dotted_key, default) or default)
        value = os.path.expandvars(os.path.expanduser(value))
        p = Path(value)
        if not p.is_absolute():
            p = Path(APP_DIR) / p
        return str(p.resolve())


class ConversationHistoryStore:
    """按 provider/model 隔离并持久化本地会话历史。"""

    MAX_SESSIONS_PER_MODEL = 50  # 每个模型最多保留 50 个会话

    def __init__(self, path: str):
        self.path = str(Path(path).resolve())
        self.data = {"version": 1, "models": {}}
        self.load()

    def load(self):
        """从 JSON 文件加载历史数据。"""
        try:
            p = Path(self.path)
            if p.is_file():
                with open(p, "r", encoding="utf-8") as f:
                    value = json.load(f)
                if isinstance(value, dict) and isinstance(value.get("models"), dict):
                    self.data = value
        except Exception as exc:
            log.warning("历史记录读取失败: %s", exc)

    def save(self):
        """将历史数据原子写入 JSON 文件（tmp + replace）。"""
        try:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.data, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.path)
        except Exception as exc:
            log.error("历史记录保存失败: %s", exc)

    def _bucket(self, model_key):
        return self.data.setdefault("models", {}).setdefault(model_key, [])

    def list_sessions(self, model_key: str) -> list:
        return list(reversed(self._bucket(model_key)))

    def create_session(self, model_key: str, title: str = "新对话") -> str:
        session_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        session = {
            "id": session_id,
            "title": title or "新对话",
            "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "updated_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "messages": []
        }
        self._bucket(model_key).append(session)
        self.save()
        return session_id

    def get_session(self, model_key: str, session_id: str) -> dict | None:
        return next((item for item in self._bucket(model_key) if item.get("id") == session_id), None)

    def latest_session_id(self, model_key: str) -> str | None:
        bucket = self._bucket(model_key)
        return bucket[-1].get("id") if bucket else None

    def append_message(self, model_key: str, session_id: str, role: str, text: str = "", html: str = "", meta: str = "", thinking: str = "") -> str:
        session = self.get_session(model_key, session_id)
        if session is None:
            session_id = self.create_session(model_key)
            session = self.get_session(model_key, session_id)
        message = {
            "role": role,
            "text": text or "",
            "html": html or "",
            "meta": meta or "",
            "thinking": thinking or "",
            "time": datetime.datetime.now().isoformat(timespec="seconds")
        }
        msgs = session.setdefault("messages", [])
        msgs.append(message)
        session["updated_at"] = message["time"]
        if role == "user" and (session.get("title") in ("", "新对话")):
            compact = re.sub(r"\s+", " ", text or "").strip()
            session["title"] = compact[:34] + ("…" if len(compact) > 34 else "") or "新对话"
        # 自动截断：每轮对话最多保留 100 条消息
        if len(msgs) > 100:
            session["messages"] = msgs[-100:]
        self.save()
        # 自动修剪：超出 MAX_SESSIONS_PER_MODEL 的旧会话
        bucket = self._bucket(model_key)
        if len(bucket) > self.MAX_SESSIONS_PER_MODEL:
            self.data["models"][model_key] = bucket[-self.MAX_SESSIONS_PER_MODEL:]
            self.save()
        return session_id

    def delete_session(self, model_key, session_id):
        bucket = self._bucket(model_key)
        self.data["models"][model_key] = [item for item in bucket if item.get("id") != session_id]
        self.save()


class SettingsDialog(QDialog):
    """常用设置 + 提示词/分档 + 完整 JSON 高级设置。"""
    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.model = copy.deepcopy(settings.data)
        self.setWindowTitle("设置中心")
        self.resize(820, 680)
        root = QVBoxLayout(self)
        self.tabs = QTabWidget(self)
        root.addWidget(self.tabs, 1)
        self._build_general_tab()
        self._build_agent_tab()
        self._build_advanced_tab()
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults)
        buttons.button(QDialogButtonBox.Save).setText("保存并应用")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.button(QDialogButtonBox.RestoreDefaults).setText("恢复默认")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(self._restore_defaults)
        root.addWidget(buttons)

    def _line(self, value):
        w = QLineEdit(str(value))
        return w

    def _build_general_tab(self):
        page = QWidget(); form = QFormLayout(page)
        self.ed_profile = self._line(self.settings.get("paths.user_data_dir"))
        self.ed_agent_json = self._line(self.settings.get("paths.agent_config_file"))
        self.ed_work = self._line(self.settings.get("paths.agent_work_dir"))
        self.ed_shots = self._line(self.settings.get("paths.screenshot_dir"))
        self.ed_url = self._line(self.settings.get("network.deepseek_url"))
        self.cb_theme = QComboBox(); self.cb_theme.addItems(["dark", "light"]); self.cb_theme.setCurrentText(self.settings.get("ui.theme", "dark"))
        self.cb_depth = QComboBox(); self.cb_depth.addItems(["fast", "medium", "smarter", "ultra"]); self.cb_depth.setCurrentText(self.settings.get("ui.default_depth", "medium"))
        self.sp_tool = QSpinBox(); self.sp_tool.setRange(1, 3600); self.sp_tool.setValue(int(self.settings.get("timeouts.tool_seconds", 60)))
        self.sp_request = QSpinBox(); self.sp_request.setRange(10, 7200); self.sp_request.setValue(int(self.settings.get("timeouts.agent_request_seconds", 600)))
        self.sp_total = QSpinBox(); self.sp_total.setRange(10, 14400); self.sp_total.setValue(int(self.settings.get("timeouts.agent_total_seconds", 600)))
        self.sp_poll = QSpinBox(); self.sp_poll.setRange(50, 2000); self.sp_poll.setValue(int(self.settings.get("timeouts.stream_poll_ms", 200)))
        self.ck_scroll = QCheckBox("生成时自动滚动到底部"); self.ck_scroll.setChecked(bool(self.settings.get("ui.auto_scroll_during_generation", True)))
        self.ck_collapse = QCheckBox("模型调用完成后自动折叠"); self.ck_collapse.setChecked(bool(self.settings.get("ui.collapse_agent_call_after_finish", True)))
        form.addRow("浏览器数据文件夹", self.ed_profile)
        form.addRow("Agent 工具配置", self.ed_agent_json)
        form.addRow("Agent 工作目录", self.ed_work)
        form.addRow("UI 截图目录", self.ed_shots)
        form.addRow("模型网页地址", self.ed_url)
        form.addRow("主题", self.cb_theme)
        form.addRow("默认思考档位", self.cb_depth)
        form.addRow("工具超时（秒）", self.sp_tool)
        form.addRow("单次模型请求超时（秒）", self.sp_request)
        form.addRow("Agent 总超时（秒）", self.sp_total)
        form.addRow("流式刷新间隔（毫秒）", self.sp_poll)
        form.addRow(self.ck_scroll)
        form.addRow(self.ck_collapse)
        self.tabs.addTab(page, "常规")

    def _build_agent_tab(self):
        page = QWidget(); layout = QVBoxLayout(page)
        form = QFormLayout()
        self.ed_base_prompt = QTextEdit(); self.ed_base_prompt.setPlainText(self.settings.get("agent.base_prompt", "")); self.ed_base_prompt.setMaximumHeight(100)
        self.ed_context = QTextEdit(); self.ed_context.setPlainText(self.settings.get("agent.project_context", "")); self.ed_context.setMaximumHeight(80)
        form.addRow("基准提示词", self.ed_base_prompt)
        form.addRow("项目上下文", self.ed_context)
        layout.addLayout(form)
        self.ck_finish = QCheckBox("任务结束前向 AI 确认"); self.ck_finish.setChecked(bool(self.settings.get("agent.confirm_task_finish_with_ai", True)))
        self.ck_calls = QCheckBox("执行工具前向 AI 复核调用格式"); self.ck_calls.setChecked(bool(self.settings.get("agent.confirm_tool_calls_with_ai", True)))
        self.ck_correction = QCheckBox("允许 AI 根据检查结果自动修正"); self.ck_correction.setChecked(bool(self.settings.get("agent.allow_ai_correction", True)))
        self.ck_auth = QCheckBox("工具及截图需要用户授权"); self.ck_auth.setChecked(bool(self.settings.get("agent.require_user_authorization", True)))
        self.ck_check = QCheckBox("写入代码后自动语法检查"); self.ck_check.setChecked(bool(self.settings.get("agent.auto_code_check", True)))
        self.ck_send_output = QCheckBox("将检查命令和控制台输出回传给 AI"); self.ck_send_output.setChecked(bool(self.settings.get("agent.send_check_output_to_ai", True)))
        self.ck_shot = QCheckBox("允许 AI 调用 UI 截图工具"); self.ck_shot.setChecked(bool(self.settings.get("agent.allow_ui_screenshot", True)))
        self.ck_auto_shot = QCheckBox("UI 类代码检查后自动截图"); self.ck_auto_shot.setChecked(bool(self.settings.get("agent.auto_screenshot_after_ui_code", False)))
        self.ck_run = QCheckBox("语法检查通过后自动运行代码（谨慎）"); self.ck_run.setChecked(bool(self.settings.get("agent.auto_run_after_check", False)))
        for w in [self.ck_finish,self.ck_calls,self.ck_correction,self.ck_auth,self.ck_check,self.ck_send_output,self.ck_shot,self.ck_auto_shot,self.ck_run]: layout.addWidget(w)
        layout.addWidget(QLabel("模式分档规则（JSON，可修改 max_rounds、label、instruction）"))
        self.ed_depth_rules = QPlainTextEdit(json.dumps(self.settings.get("agent.depth_modes", {}), ensure_ascii=False, indent=2))
        layout.addWidget(self.ed_depth_rules, 1)
        self.tabs.addTab(page, "Agent 与检查")

    def _build_advanced_tab(self):
        page = QWidget(); layout = QVBoxLayout(page)
        hint = QLabel("这里包含所有可配置功能、数据路径、常量、等待时间、提示词、模式规则和检查命令。")
        hint.setWordWrap(True); layout.addWidget(hint)
        self.ed_json = QPlainTextEdit(json.dumps(self.model, ensure_ascii=False, indent=2))
        layout.addWidget(self.ed_json, 1)
        reload_btn = QPushButton("从当前 JSON 载入常用表单")
        reload_btn.clicked.connect(self._load_json_into_form)
        layout.addWidget(reload_btn)
        self.tabs.addTab(page, "高级 JSON")

    def _parse_json(self):
        try:
            value = json.loads(self.ed_json.toPlainText())
            if not isinstance(value, dict): raise ValueError("根节点必须是对象")
            return _deep_merge(DEFAULT_SETTINGS, value)
        except Exception as exc:
            QMessageBox.warning(self, "JSON 无效", str(exc))
            return None

    def _load_json_into_form(self):
        model = self._parse_json()
        if model is None: return
        self.model = model
        # 使用临时 AppSettings 风格读取器，刷新最重要字段
        def g(path, default=None):
            cur=model
            for p in path.split('.'):
                cur=cur.get(p, default) if isinstance(cur,dict) else default
            return cur
        self.ed_profile.setText(str(g("paths.user_data_dir", "")))
        self.ed_agent_json.setText(str(g("paths.agent_config_file", "")))
        self.ed_work.setText(str(g("paths.agent_work_dir", "")))
        self.ed_shots.setText(str(g("paths.screenshot_dir", "")))
        self.ed_url.setText(str(g("network.deepseek_url", "")))
        self.cb_theme.setCurrentText(str(g("ui.theme", "dark")))
        self.cb_depth.setCurrentText(str(g("ui.default_depth", "medium")))
        self.sp_tool.setValue(int(g("timeouts.tool_seconds", 60)))
        self.sp_request.setValue(int(g("timeouts.agent_request_seconds", 600)))
        self.sp_total.setValue(int(g("timeouts.agent_total_seconds", 600)))
        self.sp_poll.setValue(int(g("timeouts.stream_poll_ms", 200)))
        self.ck_scroll.setChecked(bool(g("ui.auto_scroll_during_generation", True)))
        self.ck_collapse.setChecked(bool(g("ui.collapse_agent_call_after_finish", True)))
        self.ed_base_prompt.setPlainText(str(g("agent.base_prompt", "")))
        self.ed_context.setPlainText(str(g("agent.project_context", "")))
        self.ck_finish.setChecked(bool(g("agent.confirm_task_finish_with_ai", True)))
        self.ck_calls.setChecked(bool(g("agent.confirm_tool_calls_with_ai", True)))
        self.ck_correction.setChecked(bool(g("agent.allow_ai_correction", True)))
        self.ck_auth.setChecked(bool(g("agent.require_user_authorization", True)))
        self.ck_check.setChecked(bool(g("agent.auto_code_check", True)))
        self.ck_send_output.setChecked(bool(g("agent.send_check_output_to_ai", True)))
        self.ck_shot.setChecked(bool(g("agent.allow_ui_screenshot", True)))
        self.ck_auto_shot.setChecked(bool(g("agent.auto_screenshot_after_ui_code", False)))
        self.ck_run.setChecked(bool(g("agent.auto_run_after_check", False)))
        self.ed_depth_rules.setPlainText(json.dumps(g("agent.depth_modes", {}), ensure_ascii=False, indent=2))

    def _sync_form(self, model):
        def put(path, value):
            cur=model; parts=path.split('.')
            for p in parts[:-1]: cur=cur.setdefault(p,{})
            cur[parts[-1]]=value
        put("paths.user_data_dir", self.ed_profile.text().strip())
        put("paths.agent_config_file", self.ed_agent_json.text().strip())
        put("paths.agent_work_dir", self.ed_work.text().strip())
        put("paths.screenshot_dir", self.ed_shots.text().strip())
        put("network.deepseek_url", self.ed_url.text().strip())
        put("ui.theme", self.cb_theme.currentText())
        put("ui.default_depth", self.cb_depth.currentText())
        put("ui.auto_scroll_during_generation", self.ck_scroll.isChecked())
        put("ui.collapse_agent_call_after_finish", self.ck_collapse.isChecked())
        put("timeouts.tool_seconds", self.sp_tool.value())
        put("timeouts.agent_request_seconds", self.sp_request.value())
        put("timeouts.agent_total_seconds", self.sp_total.value())
        put("timeouts.stream_poll_ms", self.sp_poll.value())
        put("agent.base_prompt", self.ed_base_prompt.toPlainText())
        put("agent.project_context", self.ed_context.toPlainText())
        put("agent.confirm_task_finish_with_ai", self.ck_finish.isChecked())
        put("agent.confirm_tool_calls_with_ai", self.ck_calls.isChecked())
        put("agent.allow_ai_correction", self.ck_correction.isChecked())
        put("agent.require_user_authorization", self.ck_auth.isChecked())
        put("agent.auto_code_check", self.ck_check.isChecked())
        put("agent.send_check_output_to_ai", self.ck_send_output.isChecked())
        put("agent.allow_ui_screenshot", self.ck_shot.isChecked())
        put("agent.auto_screenshot_after_ui_code", self.ck_auto_shot.isChecked())
        put("agent.auto_run_after_check", self.ck_run.isChecked())
        try:
            rules=json.loads(self.ed_depth_rules.toPlainText())
            if not isinstance(rules,dict): raise ValueError("分档规则必须是对象")
            put("agent.depth_modes", rules)
        except Exception as exc:
            raise ValueError(f"模式分档规则无效：{exc}")
        return model

    def _restore_defaults(self):
        self.model=copy.deepcopy(DEFAULT_SETTINGS)
        self.ed_json.setPlainText(json.dumps(self.model, ensure_ascii=False, indent=2))
        self._load_json_into_form()

    def _accept(self):
        model=self._parse_json()
        if model is None: return
        try: model=self._sync_form(model)
        except Exception as exc:
            QMessageBox.warning(self, "设置无效", str(exc)); return
        self.settings.data=model
        self.settings.save()
        self.accept()


def _expand_command(command, file_path):
    values={"python":sys.executable,"file":file_path,"dir":os.path.dirname(file_path)}
    return [str(part).format(**values) for part in command]


def verify_generated_files(file_paths, settings):
    """执行可配置语法/结构检查；返回可直接回传给 AI 的控制台报告。"""
    records=[]; all_ok=True
    command_map=settings.get("verification.commands", {}) or {}
    run_map=settings.get("verification.run_commands", {}) or {}
    max_chars=int(settings.get("agent.max_console_chars", 8000))
    for file_path in file_paths:
        ext=os.path.splitext(file_path)[1].lower()
        commands=command_map.get(ext, [])
        if not commands:
            records.append({"file":file_path,"command":"(无对应检查器)","returncode":0,"output":"跳过：未配置该扩展名的检查命令。"})
            continue
        for command in commands:
            argv=_expand_command(command,file_path)
            try:
                proc=subprocess.run(argv,capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=int(settings.get("timeouts.tool_seconds",60)),cwd=os.path.dirname(file_path) or None)
                output=((proc.stdout or "")+("\n" if proc.stdout and proc.stderr else "")+(proc.stderr or "")).strip() or "检查通过（命令无输出）"
                ok=proc.returncode==0; all_ok=all_ok and ok
                records.append({"file":file_path,"command":subprocess.list2cmdline(argv),"returncode":proc.returncode,"output":output[:max_chars]})
            except Exception as exc:
                all_ok=False
                records.append({"file":file_path,"command":subprocess.list2cmdline(argv),"returncode":-1,"output":f"检查器异常：{type(exc).__name__}: {exc}"})
        if all_ok and settings.get("agent.auto_run_after_check",False):
            for command in run_map.get(ext,[]):
                argv=_expand_command(command,file_path)
                try:
                    proc=subprocess.run(argv,capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=int(settings.get("timeouts.tool_seconds",60)),cwd=os.path.dirname(file_path) or None)
                    output=((proc.stdout or "")+("\n" if proc.stdout and proc.stderr else "")+(proc.stderr or "")).strip() or "运行完成（无输出）"
                    ok=proc.returncode==0; all_ok=all_ok and ok
                    records.append({"file":file_path,"command":subprocess.list2cmdline(argv),"returncode":proc.returncode,"output":output[:max_chars]})
                except Exception as exc:
                    all_ok=False
                    records.append({"file":file_path,"command":subprocess.list2cmdline(argv),"returncode":-1,"output":f"运行异常：{type(exc).__name__}: {exc}"})
    lines=["[CHECK_OK] 代码检查全部通过。" if all_ok else "[CHECK_FAILED] 代码检查未通过，必须根据以下输出修正后再次检查。"]
    for rec in records:
        lines.append(f"\n文件：{rec['file']}\n命令：{rec['command']}\n退出码：{rec['returncode']}\n控制台输出：\n{rec['output']}")
    return all_ok, records, "\n".join(lines)


# === Module 1: AuthManager ===
class AuthManager:
    """线程安全的授权管理器。

    返回值统一为：
    - ``"ai_change"``：允许 AI 修正当前计划，不执行当前动作；
    - ``"direct_execute"``：跳过修正，直接执行当前动作。
    """
    AI_CHANGE = "ai_change"
    DIRECT_EXECUTE = "direct_execute"

    def __init__(self, show_dialog_callback):
        self._rq = queue_mod.Queue()
        self._rpsq = queue_mod.Queue()
        self._show_dialog = show_dialog_callback

    def request(self, desc, timeout=None):
        """请求用户在“允许AI更改”和“直接执行”之间选择。"""
        self._rq.put(desc)
        return self._rpsq.get()

    def process_next(self):
        try:
            desc = self._rq.get_nowait()
            reply = self._show_dialog(desc)
            if reply not in (self.AI_CHANGE, self.DIRECT_EXECUTE):
                reply = self.AI_CHANGE
            self._rpsq.put(reply)
            return True
        except queue_mod.Empty:
            return False

# === Module 2: ToolExecutor ===
class ToolExecutor:
    """工具执行器 — 封装 subprocess 调用（线程池异步执行，不阻塞调用者）。

    支持前台等待（默认）、后台进程（P 标志）、多线程异步（D 标志）三种执行模式。
    """

    def __init__(self, auth_manager: 'AuthManager', log_callback=None):
        self._auth = auth_manager
        self._log = log_callback
        self._default_timeout = 60
        self._default_cwd = None
        self._authorization_required = True
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="tool")
        self._jobs = {}
        self._job_counter = 0
        self._job_lock = threading.Lock()
    def set_defaults(self, timeout: int | None = None, cwd: str | None = None, authorization_required: bool | None = None):
        if timeout is not None: self._default_timeout = timeout
        if cwd is not None: self._default_cwd = cwd
        if authorization_required is not None: self._authorization_required = bool(authorization_required)
    def _build_kwargs(self, tool, param, flags):
        hide_window = 'H' in flags
        no_output = 'T' in flags
        env = os.environ.copy()
        # 统一使用 UTF-8 编码，Python 子进程输出 UTF-8 避免中文乱码
        env["PYTHONIOENCODING"] = "utf-8"
        kwargs = {"shell": True, "timeout": None,
                  "encoding": "utf-8", "errors": "replace", "env": env, "cwd": self._default_cwd}
        if platform.system() == "Windows":
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            if hide_window:
                startupinfo.wShowWindow = SW_HIDE
                kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
            else:
                startupinfo.wShowWindow = SW_SHOWNORMAL
            kwargs["startupinfo"] = startupinfo
        if no_output:
            kwargs["stdout"] = subprocess.DEVNULL
            kwargs["stderr"] = subprocess.DEVNULL
        else:
            kwargs["capture_output"] = True
            kwargs["text"] = True
        return kwargs, no_output
    def _store_job(self, future, cmd):
        with self._job_lock:
            self._job_counter += 1
            job_id = f"D{self._job_counter:05d}"
            self._jobs[job_id] = {"future": future, "cmd": cmd, "created": time.time()}
        return job_id

    def collect_job(self, job_id, wait=True, timeout=None):
        with self._job_lock:
            item = self._jobs.get(str(job_id).strip())
        if not item:
            return f"未找到多线程任务：{job_id}"
        future = item["future"]
        if not future.done() and not wait:
            return f"任务 {job_id} 仍在执行：{item['cmd']}"
        try:
            result = future.result(timeout=(timeout or self._default_timeout) if wait else 0)
            if isinstance(result, subprocess.CompletedProcess):
                output = ((result.stdout or "") + ("\n" if result.stdout and result.stderr else "") + (result.stderr or "")).strip()
                output = output or "(命令执行成功，但无输出)"
                return f"任务 {job_id} 已完成，退出码={result.returncode}\n{output}"
            return f"任务 {job_id} 已完成\n{result}"
        except concurrent.futures.TimeoutError:
            return f"等待任务 {job_id} 超时"
        except Exception as exc:
            return f"任务 {job_id} 执行异常：{type(exc).__name__}: {exc}"

    def execute(self, tool, param="", flags="SGW", timeout=None):
        """执行工具命令。使用 shlex.quote 防止命令注入。"""
        safe_param = shlex.quote(param) if param else ""
        cmd = tool["call"] + (" " + safe_param if safe_param else "")
        if self._authorization_required:
            decision = self._auth.request(f"执行命令：{cmd}")
            if decision != AuthManager.DIRECT_EXECUTE:
                return "用户选择允许AI更改：当前命令未执行，请重新评估并给出修正后的工具调用。"
        kwargs, no_output = self._build_kwargs(tool, param, flags)
        # Python 工具优先从项目根目录执行，若参数所指文件在 Agent_work 中则继续用 Agent_work
        if kwargs.get("cwd") and tool.get("call", "").strip().startswith("python"):
            project_dir = os.path.dirname(os.path.abspath(__file__))
            param_path = param.strip().split()[0] if param.strip() else ""
            if param_path:
                agent_work_path = os.path.join(kwargs["cwd"], param_path)
                if os.path.isfile(agent_work_path):
                    pass  # 文件在 Agent_work 中，保留原有 cwd
                else:
                    kwargs["cwd"] = project_dir
            else:
                kwargs["cwd"] = project_dir
            os.makedirs(kwargs["cwd"], exist_ok=True)
        deadline = timeout or self._default_timeout
        if 'P' in flags:
            try:
                cwd = kwargs.get("cwd") or os.getcwd()
                os.makedirs(cwd, exist_ok=True)
                log_path = os.path.join(cwd, f"agent_process_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.log")
                popen_kwargs = {"shell": True, "cwd": cwd, "env": kwargs.get("env"), "stdin": subprocess.DEVNULL}
                if platform.system() == "Windows":
                    popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
                    if 'H' in flags:
                        popen_kwargs["creationflags"] |= subprocess.CREATE_NO_WINDOW
                with open(log_path, "w", encoding="utf-8", errors="replace") as log_file:
                    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, **popen_kwargs)
                return (f"后台进程已启动：PID={proc.pid}\n命令：{cmd}\n日志文件：{log_path}\n"
                        "P 表示独立后台进程；可等待界面出现后调用 UI 截图工具。")
            except Exception as exc:
                return f"后台启动失败：{type(exc).__name__}: {exc}"

        def _run():
            return subprocess.run(cmd, **kwargs)

        try:
            future = self._pool.submit(_run)
            if 'D' in flags and 'W' not in flags:
                job_id = self._store_job(future, cmd)
                return (f"[ASYNC_JOB:{job_id}] 已使用 D 模式提交多线程任务，不等待完成。\n"
                        f"命令：{cmd}\n需要结果时调用多线程任务状态工具并传入 {job_id}。")
            result = future.result(timeout=deadline)
            if no_output:
                return "(命令已执行，但未获取输出)"
            output = ((result.stdout or "").strip() + ("\n" if result.stdout and result.stderr else "") + (result.stderr or "").strip()).strip()
            return output or "(命令执行成功，但无输出)"
        except concurrent.futures.TimeoutError:
            return f"执行超时（{deadline}秒）"
        except FileNotFoundError:
            return f"命令未找到: {cmd}"
        except Exception as e:
            return f"执行异常：{type(e).__name__}: {e}"

# === Module 3: AgentEngine ===
class AgentEngine:
    """Agent 引擎 - 实现 ReAct 循环（含对话历史上下文）"""
    def __init__(self, ask_func, auth_manager, tool_executor, log_callback,
                 render_bash_callback, load_tools_func, build_system_prompt_func, depth_slider,
                 status_callback=None, round_callback=None, settings=None, screenshot_callback=None,
                 todo_callback=None, progress_callback=None):
        self._ask = ask_func
        self._auth = auth_manager
        self._executor = tool_executor
        self._log = log_callback
        self._render_bash = render_bash_callback
        self._load_tools = load_tools_func
        self._build_prompt = build_system_prompt_func
        self._depth_slider = depth_slider
        self._status = status_callback or (lambda msg: None)
        self._on_round = round_callback or (lambda text: None)
        self._settings = settings or AppSettings()
        self._screenshot = screenshot_callback
        self._todo = todo_callback or (lambda event: None)
        self._progress = progress_callback or (lambda c, m: None)
        self._g33_was_called = False
        self._pending_clarification = None
        self._cancelled = False

    def cancel(self):
        """请求中断当前 run() 循环（线程安全）。"""
        self._cancelled = True
        self._log("[Agent] ⏸ 用户请求暂停")

    def reset_dialog_state(self):
        """清除等待用户补充信息的 Agent 状态。"""
        self._pending_clarification = None

    def waiting_for_user(self):
        return bool(self._pending_clarification)

    @staticmethod
    def _control_status(text):
        """解析内部 PASS/NO 协议；只接受首个非空行的精确值。"""
        first = next((line.strip().upper() for line in str(text or "").splitlines() if line.strip()), "")
        return first if first in ("PASS", "NO") else "INVALID"

    @staticmethod
    def _extract_clarification(text):
        """解析等待用户输入协议，并兼容模型偶尔遗漏标记的单问题回答。"""
        raw = str(text or "").strip()
        if not raw:
            return ""
        lines = [line.rstrip() for line in raw.splitlines()]
        first_index = next((i for i, line in enumerate(lines) if line.strip()), None)
        if first_index is not None and lines[first_index].strip().upper() == "NEED_USER_INPUT":
            return "\n".join(lines[first_index + 1:]).strip()
        compact = re.sub(r"\s+", " ", raw).strip()
        if len(compact) <= 700 and compact.endswith(("?", "？")) and "```" not in compact:
            return compact
        return ""

    @staticmethod
    def _is_complex_task(user_prompt, file_paths=None):
        text = str(user_prompt or "")
        signals = ("修改", "实现", "开发", "重构", "调试", "修复", "分析", "设计", "代码", "项目", "多步骤", "部署", "UI", "界面")
        return bool(file_paths) or len(text) >= 90 or sum(1 for item in signals if item.lower() in text.lower()) >= 2

    @staticmethod
    def _build_todo_items(user_prompt):
        compact = re.sub(r"\s+", " ", str(user_prompt or "")).strip()
        target = compact[:42] + ("…" if len(compact) > 42 else "")
        return [
            f"确认目标与约束：{target}",
            "拆分任务并确定工具执行顺序",
            "执行修改、调用工具并记录结果",
            "检查语法、UI 与实际输出",
            "整理最终回答与可交付结果"
        ]

    def run(self, user_prompt: str, file_paths: list[str] | None = None) -> str:
        """执行有限轮次的增量 ReAct 循环，支持跨用户消息继续澄清。

        Args:
            user_prompt: 用户输入文本。
            file_paths: 可选的附件文件路径列表。

        Returns:
            str: 最终回答文本；若需用户补充信息则返回 NEED_USER_INPUT 问题文本。

        Raises:
            RuntimeError: 内部增量提示词为空或超时。
        """
        tools = self._load_tools()
        depth = self._depth_slider.get_depth()
        continuation = self._pending_clarification is not None
        pending_state = self._pending_clarification or {}
        original_task = pending_state.get("original_task") or str(user_prompt or "")
        todo_enabled = bool(self._settings.get("agent.todo_for_complex_tasks", True)) and self._is_complex_task(original_task, file_paths)
        todo_items = pending_state.get("todo_items") or (self._build_todo_items(original_task) if todo_enabled else [])
        if todo_enabled:
            self._todo({"event": "create", "items": todo_items, "active": int(pending_state.get("todo_active", 0))})

        system_prompt, max_rounds = self._build_prompt(tools, depth)
        agent_work_dir = self._settings.resolve_path("paths.agent_work_dir", "./Agent_work")
        os.makedirs(agent_work_dir, exist_ok=True)
        self._log(f"[Agent] 思考深度: {depth}, 最大轮次: {max_rounds}, 继续澄清={continuation}")
        self._log(f"[Agent] 工作目录: {agent_work_dir}")

        if continuation:
            initial_prompt = (
                "[USER_CLARIFICATION]\n"
                + str(user_prompt or "").strip()
                + "\n\n这是用户对你上一条澄清问题的回答。继续原任务，不要复述原问题或历史记录。"
                  "若仍缺少一个决定性信息，只能输出 NEED_USER_INPUT 后跟一个问题；否则立即执行。"
            )
            history = [("user", initial_prompt)]
        else:
            history = [("system", system_prompt), ("user", str(user_prompt or ""))]
            initial_prompt = self._format_conversation(history)

        pending_files = list(file_paths) if file_paths else []
        pending_check_failure = False
        corrected_from_final = False
        repeat_counts = {}
        code_blocks = []
        prev_text = ""
        post_code_review_required = False
        post_code_review_done = False
        ui_code_written = False
        ui_screenshot_seen = False
        first_request = True

        def ask_next(status_text, message=None, visible=True):
            nonlocal pending_files, code_blocks, first_request
            if self._cancelled:
                return ""
            self._status(status_text)
            if first_request:
                prompt_text = initial_prompt
                first_request = False
            else:
                prompt_text = str(message if message is not None else (history[-1][1] if history else "")).strip()
            if not prompt_text:
                raise RuntimeError("内部增量提示词为空")
            try:
                text_value, blocks_value = self._ask(prompt_text, file_paths=pending_files or None)
            except Exception:
                text_value, blocks_value = "", []
            pending_files = []
            text_value = (text_value or "").strip()
            code_blocks = blocks_value or []
            history.append(("assistant", text_value))
            self._trim_history(history)
            if visible:
                self._on_round(text_value)
            if todo_enabled:
                active = min(4, max(1, len([x for x in history if x[0] == "assistant"])))
                self._todo({"event": "update", "items": todo_items, "active": active})
            return text_value

        def wait_for_user_if_needed(candidate_text):
            question = self._extract_clarification(candidate_text)
            if not question:
                return ""
            self._pending_clarification = {
                "original_task": original_task,
                "question": question,
                "todo_items": todo_items,
                "todo_active": min(3, len([x for x in history if x[0] == "assistant"]))
            }
            if todo_enabled:
                self._todo({"event": "update", "items": todo_items, "active": self._pending_clarification["todo_active"]})
            self._log("[Agent] 已暂停并等待用户补充一项信息")
            return question

        text = ask_next("Agent 正在继续处理用户输入…" if continuation else "Agent 正在向 AI 发送初始问题…")
        if not text:
            self._log("[Agent] 初始回答为空，重试一次")
            text = ask_next("Agent 重试…", str(user_prompt or ""), visible=True)
            if not text:
                self._pending_clarification = None
                return "模型返回空回答，请重试"
        if continuation:
            self._pending_clarification = None
        clarification = wait_for_user_if_needed(text)
        if clarification:
            return clarification

        for round_num in range(max_rounds):
            if self._cancelled:
                self._log("[Agent] ⏸ 用户暂停，中断执行")
                return (explanation or text) + "\n\n> ⏸ Agent 已被用户暂停，已完成的修改已保留。"
            self._progress(round_num + 1, max_rounds)
            tool_calls, explanation = self._parse_all_tool_calls(text)

            if not tool_calls and pending_check_failure and self._settings.get("agent.allow_ai_correction", True):
                correction_message = (
                    "[CHECK_REPAIR]\n真实代码检查未通过。只根据上一条工具结果中的控制台错误修改完整代码，"
                    "重新写入并再次检查；收到 [CHECK_OK] 前不得结束。不要复述用户问题或历史。"
                )
                history.append(("user", correction_message))
                text = ask_next(f"Agent 正在修正第 {round_num + 1} 轮检查错误…", correction_message)
                clarification = wait_for_user_if_needed(text)
                if clarification:
                    return clarification
                continue

            if not tool_calls:
                final_text = explanation or text
                if (post_code_review_required and not post_code_review_done
                        and self._settings.get("agent.mandatory_post_code_review", True)):
                    review_message = (
                        "[CODE_REVIEW_CONTROL]\n这是内部一次性检查，不是向用户提问。"
                        "若仍需工具：只输出《《》》工具调用。若全部通过：首行精确输出 CODE_REVIEW_PASS，"
                        "随后只写【语法检查】【UI检查】【输出检查】【最终回答】四段。"
                        "不要复述原任务、用户问题或旧记录。"
                    )
                    history.append(("user", review_message))
                    review_text = ask_next("Agent 正在执行强制代码完成前复核…", review_message, visible=False)
                    review_calls, review_explanation = self._parse_all_tool_calls(review_text)
                    if review_calls:
                        text = review_text
                        tool_calls = review_calls
                        explanation = review_explanation
                    elif review_text.lstrip().startswith("CODE_REVIEW_PASS") and all(
                            marker in review_text for marker in ("语法检查", "UI检查", "输出检查")):
                        ui_review_ok = (
                            not ui_code_written
                            or not self._settings.get("agent.require_ui_review", True)
                            or ui_screenshot_seen
                            or ("静态" in review_text and ("无法运行" in review_text or "无法截图" in review_text))
                        )
                        if not ui_review_ok:
                            warning = "[强制复核未通过] UI 类代码缺少截图或明确的静态检查原因。"
                            if todo_enabled:
                                self._todo({"event": "finish", "items": todo_items, "active": 3, "failed": True})
                            return warning + "\n\n" + final_text
                        post_code_review_done = True
                        final_text = review_explanation or review_text
                        text = review_text
                    else:
                        warning = "[强制复核未通过] AI 未按一次性 CODE_REVIEW_PASS 协议返回完整三项检查。"
                        if todo_enabled:
                            self._todo({"event": "finish", "items": todo_items, "active": 3, "failed": True})
                        return warning + "\n\n" + final_text

                if tool_calls:
                    pass
                elif not self._settings.get("agent.confirm_task_finish_with_ai", True):
                    if todo_enabled:
                        self._todo({"event": "finish", "items": todo_items, "active": 5})
                    return final_text
                else:
                    finish_message = (
                        "[FINAL_STATUS_CONTROL]\n这是内部机器协议，用户不会手动回复。只允许两种格式：\n"
                        "PASS\n"
                        "或\n"
                        "NO\n《《完整工具调用》》\n"
                        "PASS 表示当前任务已完成；NO 后跟《《》》工具调用。不得解释、不得提问、不得复述任务。"
                    )
                    history.append(("user", finish_message))
                    verify_text = ask_next("Agent 正在确认任务是否完成…", finish_message, visible=False)
                    status = self._control_status(verify_text)
                    if status == "PASS":
                        if todo_enabled:
                            self._todo({"event": "finish", "items": todo_items, "active": 5})
                        return final_text
                    corrected_calls, corrected_explanation = self._parse_all_tool_calls(verify_text)
                    if status != "NO" or not corrected_calls:
                        self._log("[Agent] 最终状态协议无效；为避免循环，接受当前最终回答")
                        if todo_enabled:
                            self._todo({"event": "finish", "items": todo_items, "active": 5})
                        return final_text
                    if not self._settings.get("agent.allow_ai_correction", True):
                        return final_text
                    text = verify_text
                    tool_calls = corrected_calls
                    explanation = corrected_explanation
                    corrected_from_final = True  # 跳过接下来的一次 TOOL_CALL_CONTROL

            original_calls = list(tool_calls)
            if self._settings.get("agent.confirm_tool_calls_with_ai", True) and not corrected_from_final:
                descs = []
                for tc_id, tc_flags, tc_param, _ in tool_calls:
                    compact_param = re.sub(r"\s+", " ", tc_param).strip()[:240]
                    descs.append(f"{tc_id}{tc_flags} {compact_param}".rstrip())
                validation_message = (
                    "[TOOL_CALL_CONTROL]\n这是内部一次性校验，用户不会手动回复。只允许：\n"
                    "PASS\n或\nNO\n《《全部修正后的工具调用》》\n"
                    "检查编号、参数、顺序、D/W/P 语义；不得解释、提问或复述上下文。\n"
                    "待校验调用：\n《《" + "\n".join(descs) + "》》"
                )
                history.append(("user", validation_message))
                verify_text = ask_next(f"Agent 正在校验第 {round_num + 1} 轮工具调用…", validation_message, visible=False)
                status = self._control_status(verify_text)
                if status == "NO" and self._settings.get("agent.allow_ai_correction", True):
                    corrected_calls, corrected_explanation = self._parse_all_tool_calls(verify_text)
                    if corrected_calls:
                        tool_calls = corrected_calls
                        explanation = corrected_explanation
                        text = verify_text
                        self._log(f"[Agent] 已采用一次性校验返回的 {len(tool_calls)} 个修正调用")
                    else:
                        self._log("[Agent] NO 后无可解析调用；直接执行原调用以避免循环")
                        tool_calls = original_calls
                elif status == "INVALID":
                    self._log("[Agent] 工具校验协议无效；直接执行原调用以避免循环")
                    tool_calls = original_calls

            corrected_from_final = False  # 只跳过当前轮的 TOOL_CALL_CONTROL
            signature = self._tool_signature(tool_calls)
            repeat_counts[signature] = repeat_counts.get(signature, 0) + 1
            repeat_limit = max(1, int(self._settings.get("agent.max_repeat_tool_calls", 2)))
            if repeat_counts[signature] > repeat_limit:
                self._log(f"[Agent] 重复工具调用达到熔断阈值: {signature[:160]}")
                return (explanation or text) + "\n\n> Agent 已停止重复执行相同工具调用，请检查工具输出或调整任务。"

            all_results = []
            _write_file_prev_text = prev_text
            for idx, (tool_id, flags, param, _is_last) in enumerate(tool_calls):
                selected_tool = next((item for item in tools if item.get("id") == tool_id), {})
                selected_call = selected_tool.get("call", "")
                if selected_call == "__write_file__":
                    post_code_review_required = True
                    ext = os.path.splitext(str(param).strip().split()[0] if str(param).strip() else "")[1].lower()
                    ui_code_written = ui_code_written or ext in set(self._settings.get("verification.ui_extensions", []))
                elif selected_call == "__screenshot_ui__":
                    ui_screenshot_seen = True
                result = self._run_single_tool(tool_id, flags, param, tools, agent_work_dir, code_blocks, raw_text=text, prev_raw_text=_write_file_prev_text) or ""
                markers = re.findall(r'(?:^|\n)(?:FILEPATH|ATTACH_FILE):([^\n]+)', result)
                for fp in markers:
                    fp = fp.strip()
                    try:
                        if not os.path.isfile(fp):
                            raise FileNotFoundError(fp)
                        if fp not in pending_files:
                            pending_files.append(fp)
                        self._log(f"[Agent] 文件已加入附件: {fp}")
                    except Exception as exc:
                        result += f"\n[读取附件失败: {exc}]"
                if result.startswith("FILEPATH:") and markers:
                    fp = markers[0].strip()
                    if os.path.splitext(fp)[1].lower() in ('.png', '.jpg', '.jpeg', '.webp'):
                        result = f"[UI 截图附件：{fp}]\n请只依据该截图检查布局、留白、溢出、遮挡和主题一致性。"
                    else:
                        try:
                            with open(fp, 'r', encoding='utf-8', errors='replace') as file_obj:
                                content = file_obj.read(50000)
                            result = f"[文件 {os.path.basename(fp)} 内容]\n{content}\n[附件已上传]"
                        except Exception as exc:
                            result = f"[读取附件失败: {exc}]"
                all_results.append(result)
                self._log(f"[Agent] 第 {round_num + 1} 轮工具 {idx + 1}/{len(tool_calls)} 已执行")

            combined = "\n---\n".join(
                f"[TOOL {tool_calls[index][0]} RESULT]\n{result}"
                for index, result in enumerate(all_results) if result
            )
            pending_check_failure = "[CHECK_FAILED]" in combined
            if "[CHECK_OK]" in combined:
                pending_check_failure = False
            if pending_check_failure and not self._settings.get("agent.allow_ai_correction", True):
                return combined

            correction_hint = ""
            if pending_check_failure:
                correction_hint = "\n[REQUIRED_ACTION]\n根据上述真实错误修正完整代码并重新检查。"
            tool_message = (
                "[TOOL_RESULTS]\n" + combined + correction_hint
                + "\n\n只根据这些工具结果继续。不要复述用户问题、系统提示或以前记录。"
                  "已完成时给出最终回答；仍需工具时只输出《《》》工具调用。"
            )
            history.append(("user", tool_message))
            prev_text = text
            text = ask_next(f"Agent 正在处理第 {round_num + 1} 轮工具结果…", tool_message)
            clarification = wait_for_user_if_needed(text)
            if clarification:
                return clarification

        _tool_calls, explanation = self._parse_all_tool_calls(text)
        if todo_enabled:
            self._todo({"event": "finish", "items": todo_items, "active": 5})
        return explanation or text

    def _trim_history(self, history):
        """仅保留本地诊断所需的有限轮次；不会再把完整历史反复发送给网页模型。"""
        limit = max(4000, int(self._settings.get("agent.max_history_chars", 30000)))
        while len(self._format_conversation(history)) > limit and len(history) > 4:
            del history[1:3]

    @staticmethod
    def _tool_signature(tool_calls):
        _ws = re.compile(r'\s+')
        return "|".join(
            f"{tool_id}:{flags}:{_ws.sub(' ', param).strip()}:{int(is_last)}"
            for tool_id, flags, param, is_last in tool_calls
        )
    def _format_conversation(self, history):
        lines = []
        for role, content in history:
            if role == "system":
                lines.append(f"[SYSTEM]\n{content}")
            elif role == "user":
                lines.append(f"[USER]\n{content}")
            elif role == "assistant":
                lines.append(f"[ASSISTANT]\n{content}")
        return "\n\n".join(lines)

    def _run_single_tool(self, tool_id, flags, param, tools, work_dir, code_blocks, raw_text="", prev_raw_text=""):
        if tool_id == 'G':
            raw_param = param.strip()
            target_id = 0
            if raw_param.isdigit():
                target_id = int(raw_param)
            else:
                m = re.match(r'(\d+)[HSTGPJDW]{0,8}$', raw_param)
                if m:
                    guessed = int(m.group(1))
                    if next((t for t in tools if t["id"] == guessed), None):
                        target_id = guessed
                        self._log(f"[Agent] G 参数 '{raw_param}' 按工具 {guessed} 处理（含尾部标志）")
            target = next((t for t in tools if t["id"] == target_id), None)
            if target:
                if target.get("call") == "__write_file__":
                    self._g33_was_called = True
                    detail = (
                        f"### 工具 {target_id} 写入文件 — 使用说明（Agent_coding 模式）\n\n"
                        "**严格格式——所有内容必须在同一次回答中连续输出，禁止拆到多次回答：**\n\n"
                        f"&&&\n```python\n你的完整代码\n```\n&&&\n《《{target_id}SG 文件名.py》》\n\n"
                        "**禁止：**\n"
                        "- 在 &&& 和写入工具调用之间插入任何解释文字（如\"我将调用\"\"下一步\"）\n"
                        "- 把 &&& 代码和写入工具调用拆到两次回答中\n"
                        "- 添加 \"我将调用\"\"已完成\" 等多余说明\n\n"
                        "**规则：**\n"
                        "- &&& 和 ``` 必须独占一行\n"
                        f"- 工具{target_id}的参数只能是文件名（如 hello.py），不能是代码\n"
                        "- 多个代码块自动编号保存（hello.py, hello_1.py）\n"
                        "- 代码必须完整可运行\n"
                        "- 写入后自动语法检查，失败则AI自动纠正"
                    )
                elif target.get("call") == "__verify_code__":
                    detail = (f"### 工具 {target_id} 代码检查\n"
                              "参数可为文件名、绝对路径或多个以空格分隔的文件。系统会执行设置中心配置的检查命令，并把退出码及控制台输出返回给你。")
                elif target.get("call") == "__screenshot_ui__":
                    detail = (f"### 工具 {target_id} UI 截图检查\n"
                              "先用命令工具启动待检查 UI 并保持窗口可见，再调用本工具。参数可写截图说明。截图会自动作为附件发回给你，请检查留白、遮挡、溢出、对齐和主题。")
                else:
                    detail = (
                        f"### 工具 {target_id} 详细用法\n"
                        f"名称：{target['desc']}  模式：{target['mode']}\n"
                        f"命令：{target['call']}\n"
                    )
                    if target['mode'] in ('cmd-x', 'exe-x', 'internal'):
                        detail += f"格式：《《{target['id']}SG 参数》》"
            else:
                detail = f"工具 {target_id} 不存在。可用编号：{[t['id'] for t in tools]}"
            return detail
        tool = next((t for t in tools if t["id"] == tool_id), None)
        if tool is None:
            self._log(f"[Agent] 工具 {tool_id} 不存在")
            return f"工具编号 {tool_id} 不存在，请重新选择。"
        self._log(f"[Agent] 调用工具 {tool_id}: {tool['call']} 参数: {param}")
        internal_call = tool.get("call", "")
        if internal_call in ("__save_code__", "__write_file__", "__verify_code__", "__screenshot_ui__", "__tool_job__"):
            if self._settings.get("agent.require_user_authorization", True):
                desc = {
                    "__save_code__": f"保存生成的代码：{param or '(自动命名)'}",
                    "__write_file__": f"写入并检查生成代码：{param or '(自动命名)'}",
                    "__verify_code__": f"执行代码检查命令：{param}",
                    "__screenshot_ui__": f"截取当前屏幕供 AI 检查 UI：{param or '未填写说明'}",
                    "__tool_job__": f"读取多线程任务状态：{param}",
                }[internal_call]
                decision = self._auth.request(desc)
                if decision != AuthManager.DIRECT_EXECUTE:
                    return "用户选择允许AI更改：当前内部工具未执行，请重新评估并修正方案。"
        if internal_call == "__save_code__":
            return self._handle_save_code(param, code_blocks, work_dir)
        if internal_call == "__write_file__":
            if not self._g33_was_called and "&&&" not in raw_text:
                self._log("[Agent] 未查看写入工具说明且无 &&& 标记")
                return "未检测到 &&& 代码标记。请先用 G 查看写入工具说明，再重新输出完整代码和写入调用。"
            return self._handle_write_file(param, code_blocks, work_dir, raw_text=raw_text, prev_raw_text=prev_raw_text)
        if internal_call == "__verify_code__":
            try:
                parsed=json.loads(param) if param.strip().startswith(('{','[')) else None
                raw_files=parsed.get('files',[]) if isinstance(parsed,dict) else parsed if isinstance(parsed,list) else shlex.split(param)
            except Exception:
                raw_files=shlex.split(param)
            candidates=[]
            for value in raw_files or []:
                fp=value if os.path.isabs(value) else os.path.join(work_dir,value)
                if os.path.isfile(fp): candidates.append(os.path.abspath(fp))
            if not candidates:
                return "[CHECK_FAILED] 未找到要检查的文件。"
            ok, records, report=verify_generated_files(candidates,self._settings)
            for rec in records: self._render_bash(rec['command'], rec['output'])
            if not self._settings.get("agent.send_check_output_to_ai", True):
                return "[CHECK_OK] 代码检查通过。" if ok else "[CHECK_FAILED] 代码检查失败；详细输出仅显示在本地终端面板。"
            return report
        if internal_call == "__tool_job__":
            values = shlex.split(param)
            job_id = values[0] if values else ""
            wait = not (len(values) > 1 and values[1].lower() in ("nowait", "status", "d"))
            return self._executor.collect_job(job_id, wait=wait)
        if internal_call == "__screenshot_ui__":
            if not self._settings.get("agent.allow_ui_screenshot", True):
                return "设置已禁止 AI 截图检查 UI。"
            if not self._screenshot:
                return "UI 截图回调不可用。"
            return self._screenshot(param or "Agent UI inspection")
        if internal_call == "__read_file__":
            return self._handle_read_file(param)
        stripped = param.strip()
        if stripped.startswith('{') or stripped.startswith('['):
            try:
                json.loads(stripped)
                self._log(f"[Agent] 检测到 JSON 参数")
            except json.JSONDecodeError:
                self._log(f"[Agent] 参数以 {stripped[:20]} 开头但非合法 JSON")
        cmd_str = (tool["call"] + " " + param if param else tool["call"]).strip()
        self._status(f"Agent 正在执行工具 {tool_id}: {cmd_str[:40]}…")
        exec_result = self._executor.execute(tool, param, flags)
        self._render_bash(cmd_str, exec_result[:1000])
        self._log(f"[Agent] 工具 {tool_id} 返回: {exec_result[:200]}...")
        if 'J' in flags:
            try:
                exec_result = json.dumps({"tool": tool_id, "result": exec_result}, ensure_ascii=False)
            except Exception:
                pass
        if tool["call"] == "python read_file.py":
            fp = exec_result.strip()
            if os.path.isfile(fp):
                self._log(f"[Agent] read_file 找到文件: {fp}")
                return f"FILEPATH:{fp}"
            else:
                return f"文件不存在: {fp}"
        return exec_result

    @staticmethod
    def _handle_save_code(param, code_blocks, work_dir):
        if not code_blocks:
            return "当前回答中没有代码块可保存。"
        base_name = param.strip() if param else ""
        saved = []
        for i, (lang, code) in enumerate(code_blocks):
            if not code.strip():
                continue
            if base_name:
                filename = base_name
                if i > 0:
                    stem, ext = os.path.splitext(base_name)
                    filename = f"{stem}_{i}{ext}"
            else:
                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                ext = f".{lang}" if lang else ".txt"
                filename = f"code_{ts}{ext}"
            save_path = os.path.abspath(os.path.join(work_dir, filename))
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            try:
                with open(save_path, 'w', encoding='utf-8') as f:
                    f.write(code)
                    if not code.endswith('\n'):
                        f.write('\n')
                saved.append(filename)
            except Exception as e:
                return f"保存文件失败: {e}"
        if saved:
            msg = f"已保存 {len(saved)} 个文件: {', '.join(saved)}"
            return msg
        return "没有有效的代码内容可保存。"

    def _handle_read_file(self, param):
        paths = param.strip().split() if param.strip() else []
        results = []
        for p in paths:
            if os.path.isfile(p):
                try:
                    with open(p, 'r', encoding='utf-8', errors='replace') as f:
                        content = f.read()
                    results.append(f"=== {p} ===\n{content}")
                except Exception as e:
                    results.append(f"=== {p} ===\n读取失败: {e}")
            elif os.path.isdir(p):
                try:
                    entries = os.listdir(p)
                    results.append(f"=== {p}/ ===\n" + "\n".join(entries))
                except Exception as e:
                    results.append(f"=== {p}/ ===\n读取失败: {e}")
            else:
                results.append(f"文件/目录不存在: {p}")
        return "\n\n".join(results) if results else "请指定要读取的文件路径"

    def _handle_write_file(self, param, code_blocks, work_dir, raw_text="", prev_raw_text=""):
        """将代码写入指定文件（Agent_coding 模式：&&& 截断 + 语法检查自动纠错）"""
        from pathlib import Path

        # --- 1. 清理 filename ---
        base_name = param.strip() if param else ""
        if base_name:
            for token in base_name.replace("\\", "/").split("/"):
                token = token.strip()
                if "." in token and len(token) < 80:
                    base_name = token
                    break
            base_name = base_name.strip("\"'""''【】（）() ")
        if not base_name or not any(base_name.endswith(e) for e in ['.py','.js','.ts','.java','.c','.cpp','.h','.go','.rs','.html','.css','.json','.txt','.md','.bat','.sh','.sql','.xml','.yaml','.yml','.csv','.log']):
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            base_name = f"output_{ts}.py"

        # --- 2. 获取代码：优先 &&& 截断 → code_blocks → ``` 正则 → param ---
        effective_blocks = []

        # 2a. 优先：通过 &&& 标记截断（Agent_coding 同款）
        if raw_text and "&&&" in raw_text:
            sections = re.split(r'\&\&\&', raw_text)
            for sec in sections[1::2]:  # 奇数段 = &&& 之间的内容
                found = re.findall(r'```(\w+)?\s*(.*?)```', sec, re.DOTALL)
                if found:
                    effective_blocks.extend([(m or "", c.strip()) for m, c in found])
                elif sec.strip():
                    _LANG_TAGS = frozenset({"python","javascript","typescript","java","c","cpp","c++","csharp",
                        "go","rust","kotlin","swift","php","ruby","perl","lua","r","scala",
                        "dart","elixir","haskell","clojure","erlang","bash","sh","zsh",
                        "shell","powershell","sql","html","css","xml","yaml","json","toml",
                        "makefile","dockerfile","diff","patch","plaintext","text","pseudo"})
                    sec_text = sec.strip()
                    lines = sec_text.split('\n')
                    if lines and lines[0].strip().lower() in _LANG_TAGS:
                        sec_text = '\n'.join(lines[1:]).strip()
                    effective_blocks.append(("", sec_text))

        # 2b. 降级：code_blocks（调用方传入）
        if not effective_blocks and code_blocks:
            effective_blocks = list(code_blocks)

        # 2c. 降级：从 raw_text 提取 ``` 代码块
        if not effective_blocks and raw_text:
            effective_blocks = [(m or "", c.strip()) for m, c in re.findall(r'```(\w+)?\s*(.*?)```', raw_text, re.DOTALL)]

        # 2d. 降级：从 param 提取
        if not effective_blocks and param:
            effective_blocks = [(m or "", c.strip()) for m, c in re.findall(r'```(\w+)?\s*(.*?)```', param, re.DOTALL)]

        # 2e. 跨轮次：当前回答无 &&& 时检查上一个回答
        if not effective_blocks and prev_raw_text and "&&&" in prev_raw_text:
            _prev_lang = frozenset({"python","javascript","typescript","java","c","cpp","c++","csharp",
                "go","rust","kotlin","swift","php","ruby","perl","lua","r","scala",
                "dart","elixir","haskell","clojure","erlang","bash","sh","zsh",
                "shell","powershell","sql","html","css","xml","yaml","json","toml",
                "makefile","dockerfile","diff","patch","plaintext","text","pseudo"})
            sections = re.split(r'\&\&\&', prev_raw_text)
            for sec in sections[1::2]:
                found = re.findall(r'```(\w+)?\s*(.*?)```', sec, re.DOTALL)
                if found:
                    effective_blocks.extend([(m or "", c.strip()) for m, c in found])
                elif sec.strip():
                    sec_text = sec.strip()
                    lines = sec_text.split('\n')
                    if lines and lines[0].strip().lower() in _prev_lang:
                        sec_text = '\n'.join(lines[1:]).strip()
                    effective_blocks.append(("", sec_text))
            if effective_blocks:
                self._log(f"[write_file] 从上一轮回答中提取到 {len(effective_blocks)} 个代码块")

        if not effective_blocks:
            write_tools = [x for x in self._load_tools() if x.get("call") == "__write_file__"]
            wid = write_tools[0]["id"] if write_tools else 33
            return ("没有可写入的代码。请按以下格式输出：\n"
                    "&&&\n```python\n你的完整代码\n```\n&&&\n"
                    f"《《{wid}SG 文件名.py》》")

        # --- 3. 写入文件 + 语法检查（Agent_coding._save_and_check 风格） ---
        saved = []
        stem, ext = os.path.splitext(base_name)
        for i, (lang, code) in enumerate(effective_blocks):
            if not code.strip():
                continue
            filename = base_name if i == 0 else f"{stem}_{i}{ext}"
            save_path = os.path.abspath(os.path.join(work_dir, filename))
            code = normalize_indent(code)
            try:
                Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                with open(save_path, 'w', encoding='utf-8') as f:
                    f.write(code)
                    if not code.endswith('\n'):
                        f.write('\n')
                saved.append(save_path)
            except Exception as e:
                return f"写入文件失败: {e}"
        if saved:
            paths_str = "\n".join(saved)
            # 强制代码检查（语法/运行），不再受 auto_code_check 设置控制
            ok, records, report = verify_generated_files(saved, self._settings)
            for rec in records:
                self._render_bash(rec["command"], rec["output"])
            response = f"已写入 {len(saved)} 个文件:\n{paths_str}\n\n{report}"
            if self._settings.get("agent.allow_ui_screenshot", True):
                ui_exts=set(self._settings.get("verification.ui_extensions", []))
                if any(os.path.splitext(fp)[1].lower() in ui_exts for fp in saved):
                    shot_tools=[x for x in self._load_tools() if x.get('call')=='__screenshot_ui__']
                    if shot_tools:
                        response += f"\n\n这是 UI 类代码。需要视觉检查时，先启动程序，再调用工具 {shot_tools[0]['id']} 获取截图。"
                    if self._settings.get("agent.auto_screenshot_after_ui_code", False) and self._screenshot:
                        shot_result = self._screenshot("自动检查生成的 UI")
                        if shot_result.startswith("FILEPATH:"):
                            response += "\nATTACH_FILE:" + shot_result[len("FILEPATH:"):].strip()
                        else:
                            response += f"\n自动截图结果：{shot_result}"
            return response
        return "没有有效的代码内容可写入。"

    @staticmethod
    def _normalize_flags(raw: str) -> str:
        raw = raw.upper()
        has_hide = 'H' in raw
        has_show = 'S' in raw
        has_no_output = 'T' in raw
        has_get_output = 'G' in raw
        parallel = 'P' in raw
        json_out = 'J' in raw
        dispatch = 'D' in raw and 'W' not in raw
        if not has_hide and not has_show:
            flag1 = 'S'
        else:
            flag1 = 'H' if has_hide else 'S'
        if not has_no_output and not has_get_output:
            flag2 = 'G'
        else:
            flag2 = 'T' if has_no_output else 'G'
        result = flag1 + flag2
        if parallel:
            result += 'P'
        if json_out:
            result += 'J'
        result += 'D' if dispatch else 'W'
        return result

    def _parse_all_tool_calls(self, text: str):
        """解析《《编号 参数》》格式的工具调用，返回 (calls, explanation) 二元组。"""
        tool_calls = []
        raw_text = (text or "").replace('\r', '')
        tool_re = re.compile(
            r'^\s*(\d+|[Gg])\s*'           # ID: 数字 或 G/g
            r'([HSTGPJDW]{0,8})?'        # 可选标志
            r'\s*(.*)'                       # 参数
        )
        if '《《' in raw_text:
            parts = re.split(r'《《|》》', raw_text)
            explanation = '\n'.join(parts[::2]).strip()
            for i in range(1, len(parts), 2):
                ct = parts[i].strip()
                m = tool_re.match(ct)
                if m:
                    raw_id = m.group(1)
                    tool_id = raw_id if raw_id.upper() == 'G' else int(raw_id)
                    flags_raw = (m.group(2) or "")
                    param = m.group(3).strip()
                    flags = self._normalize_flags(flags_raw)
                    self._log(f"[Parse] 工具调用: id={tool_id}, flags={flags_raw}, param={param}")
                    tool_calls.append((tool_id, flags, param, True))
                else:
                    self._log(f"[Parse] 《《》》内未匹配工具调用: {ct[:80]}")
        else:
            lines = raw_text.split('\n')
            explanation_lines = []
            for line in lines:
                m = tool_re.match(line)
                if m:
                    raw_id = m.group(1)
                    tool_id = raw_id if raw_id.upper() == 'G' else int(raw_id)
                    flags_raw = (m.group(2) or "")
                    param = m.group(3).strip()
                    flags = self._normalize_flags(flags_raw)
                    self._log(f"[Parse] 工具调用: id={tool_id}, flags={flags_raw}, param={param}")
                    tool_calls.append((tool_id, flags, param, True))
                elif not line.strip() and not tool_calls:
                    explanation_lines.append(line)
                elif line.strip():
                    explanation_lines.append(line)
            if not tool_calls:
                explanation = raw_text.strip()
            else:
                explanation = '\n'.join(explanation_lines).strip()
        self._log(f"[Parse] 共解析出 {len(tool_calls)} 个工具调用, 剩余解释: {explanation[:50]}...")
        return tool_calls, explanation

# ════════ 复用 Playwright 辅助函数 ════════
async def is_logged_in(page):
    """检查页面是否已登录"""
    if "/sign_in" in page.url:
        return False
    chat_input = page.locator('textarea[placeholder*="发送消息"]')
    if await chat_input.count() > 0:
        return True
    login_inputs = page.locator('input[type="text"], input[type="tel"], input[type="email"]')
    for i in range(await login_inputs.count()):
        placeholder = await login_inputs.nth(i).get_attribute("placeholder")
        if placeholder and ("手机号" in placeholder or "邮箱" in placeholder):
            return False
    return True


async def stream_answer(page, stream_queue):
    """流式监控回答生成，推送纯文本增量（用于同步流式）"""
    stop_selectors = [
        'button:has-text("停止生成")',
        'button:has-text("停止")',
        '[data-testid="stop-generation"]',
        '.stop-generation-btn',
        'button[aria-label="停止生成"]',
        'button[aria-label="Stop generating"]'
    ]
    stop_btn = None
    for sel in stop_selectors:
        btn = page.locator(sel).first
        if await btn.count() > 0:
            try:
                await btn.wait_for(state="visible", timeout=15000)
                stop_btn = btn
                break
            except:
                continue

    last_text = ""
    stable_count = 0
    for _ in range(300):
        answer_items = page.locator('.ds-markdown')
        if await answer_items.count() == 0:
            await asyncio.sleep(0.5)
            continue
        current_msg = answer_items.last
        cur_text = await current_msg.inner_text()
        if cur_text and cur_text != last_text:
            if last_text and cur_text.startswith(last_text):
                increment = cur_text[len(last_text):]
            else:
                increment = cur_text
                last_text = ""
            stream_queue.put(("stream", increment))
            last_text = cur_text
            stable_count = 0
        else:
            stable_count += 1

        is_stopping = False
        if stop_btn:
            try:
                is_stopping = await stop_btn.is_visible()
            except:
                is_stopping = False
        if not is_stopping and stable_count >= 3:
            break
        await asyncio.sleep(0.5)
    stream_queue.put(("stream_end", None))


async def wait_for_answer_complete(page):
    """等待回答完全停止（备用）"""
    stop_selectors = [
        'button:has-text("停止生成")',
        'button:has-text("停止")',
        '[data-testid="stop-generation"]',
        '.stop-generation-btn',
        'button[aria-label="停止生成"]',
        'button[aria-label="Stop generating"]'
    ]
    found_stop = False
    for sel in stop_selectors:
        try:
            btn = page.locator(sel)
            if await btn.count() > 0:
                await btn.first.wait_for(state="visible", timeout=30000)
                await btn.first.wait_for(state="hidden", timeout=180000)
                found_stop = True
                break
        except:
            continue
    if not found_stop:
        await page.wait_for_timeout(3000)
        msgs = page.locator('.ds-markdown, [class*="message"]')
        last_text = ""
        stable = 0
        for _ in range(120):
            if await msgs.count() > 0:
                cur = await msgs.last.inner_text()
                if cur.strip() and cur == last_text:
                    stable += 1
                    if stable >= 3:
                        break
                else:
                    stable = 0
                last_text = cur
            await asyncio.sleep(0.5)
    await page.wait_for_timeout(1000)


# ════════ 持久 DeepSeek 会话 ════════
class DeepSeekSession:
    """维持一个持久的浏览器页面，实现对话记忆"""

    def __init__(self, settings: 'AppSettings | None' = None):
        self.settings = settings or AppSettings()
        self.playwright = None
        self.context = None
        self.page = None
        self._initialized = False
        self.last_thinking = ""
        self._cancel_event = asyncio.Event()
        self.provider_key = str(self.settings.get("network.provider", "deepseek") or "deepseek")
        self.model_key = str(self.settings.get("network.model", "pro") or "pro")
        self.provider = self._provider_config(self.provider_key)
        self.model = self._model_config(self.model_key)
        self.answer_selector = ""
        self._refresh_answer_selector()
        self._configured_model_signature = None

    def cancel(self):
        """请求中断当前 ask() 调用（线程安全）。"""
        self._cancel_event.set()

    def _provider_config(self, provider_key=None):
        providers = self.settings.get("network.providers", {}) or {}
        key = provider_key or self.provider_key
        config = providers.get(key)
        if not isinstance(config, dict):
            config = providers.get("deepseek", {})
            self.provider_key = "deepseek"
        return copy.deepcopy(config or {})

    def _model_config(self, model_key=None):
        models = self.provider.get("models", {}) or {}
        key = model_key or self.model_key
        if key not in models:
            key = next(iter(models), "default")
            self.model_key = key
        return copy.deepcopy(models.get(key, {}) or {})

    def _selector_group(self, name, fallback=None):
        selectors = self.provider.get(name, fallback or []) or []
        if isinstance(selectors, str):
            selectors = [selectors]
        return ", ".join(str(value) for value in selectors if str(value).strip())

    def _refresh_answer_selector(self):
        """合并模型级、供应商级和语义级答案选择器，兼容 image 模式的不同 DOM。"""
        selectors = []
        for source in (
            self.model.get("answer_selectors", []) or [],
            self.provider.get("answer_selectors", []) or [],
            [
                "[data-message-author-role='assistant']",
                "[data-role='assistant']",
                "[role='article'][class*='assistant']",
                "[class*='assistant-message']",
                "[class*='assistant'] [class*='markdown']",
                "[class*='answer'] [class*='markdown']"
            ]
        ):
            if isinstance(source, str):
                source = [source]
            for selector in source:
                selector = str(selector).strip()
                if selector and selector not in selectors:
                    selectors.append(selector)
        self.answer_selector = ", ".join(selectors) or ".ds-markdown"

    def _provider_url(self):
        if self.provider_key == "deepseek":
            return self.settings.get("network.deepseek_url", DEEPSEEK_URL) or self.provider.get("url") or DEEPSEEK_URL
        return self.provider.get("url") or DEEPSEEK_URL

    def _profile_dir(self):
        root = Path(self.settings.resolve_path("paths.user_data_dir", USER_DATA_DIR))
        if self.provider_key != "deepseek":
            suffix = re.sub(r"[^0-9A-Za-z_-]+", "_", self.provider_key)
            root = root.parent / (root.name + "_" + suffix)
        return str(root)

    async def _first_visible(self, selectors, timeout=0):
        if isinstance(selectors, str):
            selectors = [selectors]
        selectors = [str(value) for value in (selectors or []) if str(value).strip()]
        if not selectors:
            return None
        if timeout:
            try:
                combined = ", ".join(selectors)
                item = self.page.locator(combined).first
                await item.wait_for(state="visible", timeout=timeout)
                if await item.is_visible():
                    return item
            except Exception:
                pass
        for selector in selectors:
            try:
                item = self.page.locator(selector).first
                if await item.count() > 0 and await item.is_visible():
                    return item
            except Exception:
                continue
        return None

    async def set_model(self, model_key: str):
        """切换当前会话的模型配置。"""
        self.model_key = str(model_key or "")
        self.model = self._model_config(self.model_key)
        self._refresh_answer_selector()
        self._configured_model_signature = None
        if self._initialized:
            await self._ensure_model_mode()

    async def upload_file(self, file_path: str):
        """通过当前网站适配器上传附件。"""
        if not self._initialized:
            raise RuntimeError("会话未初始化")
        await self.page.wait_for_timeout(min(500, int(self.settings.get("timeouts.upload_wait_ms", 3000))))
        upload_btn = await self._first_visible(self.provider.get("upload_button_selectors", []) or [])
        if upload_btn is not None:
            try:
                async with self.page.expect_file_chooser(timeout=5000) as fc_info:
                    await upload_btn.click()
                file_chooser = await fc_info.value
                await file_chooser.set_files(file_path)
                await self.page.wait_for_timeout(int(self.settings.get("timeouts.upload_wait_ms", 3000)))
                return
            except Exception:
                pass
        file_input = self.page.locator('input[type="file"]').first
        if await file_input.count() > 0:
            await file_input.set_input_files(file_path)
            await self.page.wait_for_timeout(int(self.settings.get("timeouts.upload_wait_ms", 3000)))
            return
        raise RuntimeError(f"{self.provider.get('label', self.provider_key)} 未找到上传入口")

    async def start(self, headless=True):
        """启动当前网站的持久浏览器会话。"""
        self.playwright = await async_playwright().__aenter__()
        self.context = await self.playwright.chromium.launch_persistent_context(
            user_data_dir=self._profile_dir(),
            headless=bool(self.settings.get("network.headless", headless)),
            args=["--disable-blink-features=AutomationControlled"]
        )
        pages = self.context.pages
        self.page = pages[0] if pages else await self.context.new_page()
        await self.page.goto(
            self._provider_url(),
            wait_until="domcontentloaded",
            timeout=int(self.settings.get("timeouts.page_navigation_ms", 60000))
        )
        await self.page.wait_for_timeout(int(self.settings.get("timeouts.upload_wait_ms", 3000)))
        input_box = await self._first_visible(
            self.provider.get("input_selectors", ["textarea"]),
            timeout=int(self.settings.get("timeouts.input_visible_ms", 30000))
        )
        if input_box is None:
            raise RuntimeError(
                f"{self.provider.get('label', self.provider_key)} 未检测到聊天输入框，请先登录或更新选择器。"
            )
        self._initialized = True
        await self._ensure_model_mode()

    async def _is_generating(self):
        # 判断当前网页是否仍在生成。
        selectors = self.provider.get("stop_selectors", []) or []
        return await self._first_visible(selectors) is not None

    async def _set_deep_think(self, enabled):
        selectors = [
            'button:has-text("深度思考")', '[role="button"]:has-text("深度思考")',
            'button:has-text("DeepThink")', '[role="button"]:has-text("DeepThink")',
            '[aria-label*="深度思考"]', '[aria-label*="DeepThink"]'
        ]
        btn = await self._first_visible(selectors)
        if btn is None:
            return False
        try:
            state = await btn.evaluate(r'''el => {
                const aria = (el.getAttribute('aria-pressed') || '').toLowerCase();
                if (aria === 'true') return true;
                if (aria === 'false') return false;
                const dataState = (el.getAttribute('data-state') || '').toLowerCase();
                if (['on','active','checked','selected'].includes(dataState)) return true;
                if (['off','inactive','unchecked'].includes(dataState)) return false;
                const input = el.querySelector('input[type="checkbox"],input[type="radio"]');
                if (input) return !!input.checked;
                const cls = String(el.className || '').toLowerCase();
                if (/(^|[-_ ])(active|selected|checked)([-_ ]|$)/.test(cls)) return true;
                const text = (el.innerText || el.textContent || '').trim();
                if (/已开启|已启用|关闭深度思考/i.test(text)) return true;
                if (/开启深度思考/i.test(text)) return false;
                return null;
            }''')
            if state is None:
                if enabled:
                    await btn.click()
            elif bool(state) != bool(enabled):
                await btn.click()
            await self.page.wait_for_timeout(300)
            return True
        except Exception as exc:
            log.warning("深度思考切换失败: %s", exc)
            return False

    async def _click_model_option(self, activation_texts):
        """严格模拟“打开模型菜单 -> 点击精确菜单项”，避免误点图片上传或生成入口。"""
        texts = [str(value).strip() for value in (activation_texts or []) if str(value).strip()]
        if not texts:
            return False

        async def click_menu_item():
            semantic_selectors = []
            for text in texts:
                escaped = text.replace('"', '\\"')
                semantic_selectors.extend([
                    f'[role="option"]:has-text("{escaped}")',
                    f'[role="menuitem"]:has-text("{escaped}")',
                    f'[role="menuitemradio"]:has-text("{escaped}")',
                    f'li:has-text("{escaped}")'
                ])
            for selector in semantic_selectors:
                try:
                    matches = self.page.locator(selector)
                    for index in range(await matches.count() - 1, -1, -1):
                        item = matches.nth(index)
                        if await item.is_visible():
                            await item.click()
                            await self.page.wait_for_timeout(700 if self.model_key == "image" else 350)
                            return True
                except Exception:
                    continue
            for text in texts:
                try:
                    matches = self.page.get_by_text(text, exact=True)
                    for index in range(await matches.count() - 1, -1, -1):
                        item = matches.nth(index)
                        if not await item.is_visible():
                            continue
                        ctx = await item.evaluate("el => ((el.closest('[role=menu],[role=listbox],[data-radix-popper-content-wrapper]')||{}).outerHTML||'').slice(0,500)")
                        if ctx:
                            await item.click()
                            await self.page.wait_for_timeout(700 if self.model_key == "image" else 350)
                            return True
                except Exception:
                    continue
            return False

        # 只接受已经展开的语义菜单项；不在页面正文中直接按文本点击。
        if await click_menu_item():
            return True
        buttons = self.provider.get("model_button_selectors", []) or []
        for selector in buttons:
            try:
                candidates = self.page.locator(selector)
                for index in range(await candidates.count()):
                    button = candidates.nth(index)
                    if not await button.is_visible():
                        continue
                    await button.click()
                    await self.page.wait_for_timeout(300)
                    if await click_menu_item():
                        return True
                    await self.page.keyboard.press("Escape")
            except Exception:
                continue
        return False

    async def _ensure_model_mode(self):
        signature = f"{self.provider_key}:{self.model_key}:{self.page.url if self.page else ''}"
        if self._configured_model_signature == signature:
            return

        activation_texts = self.model.get("activation_texts", []) or []
        activated = await self._click_model_option(activation_texts)
        if self.model_key == "image" and activation_texts and not activated:
            raise RuntimeError("未找到识图模型按钮或菜单项；请在设置中心更新 activation_texts/model_button_selectors")

        # DeepSeek 的 flash/pro 可在未找到显式模型按钮时回退到 DeepThink 开关。
        # image 模式严格只做按钮点击，避免切换后输入区被错误状态锁死。
        if self.provider_key == "deepseek" and not activated and self.model_key != "image":
            deep_think = bool(self.model.get("deep_think", self.settings.get("network.force_deep_think", True)))
            await self._set_deep_think(deep_think)

        input_box = await self._first_visible(
            self.provider.get("input_selectors", ["textarea"]),
            timeout=int(self.settings.get("timeouts.input_visible_ms", 30000))
        )
        if input_box is None:
            raise RuntimeError("模型按钮点击后输入框不可见")
        self._configured_model_signature = signature
        log.info("已通过按钮应用 %s / %s，点击成功=%s",
                 self.provider.get('label', self.provider_key),
                 self.model.get('label', self.model_key), activated)
    async def _capture_stream_snapshot(self, baseline):
        # 抓取本轮新增答案；支持新增节点和原节点原地更新两类流式 DOM。
        baseline = baseline or {"count": 0, "last_text": ""}
        return await self.page.evaluate(r'''(cfg) => {
            function textOf(el) {
                if (!el) return '';
                const plain = ((el.innerText || el.textContent) || '').trim();
                if (plain) return plain;
                const imageLabels = Array.from(el.querySelectorAll ? el.querySelectorAll('img') : [])
                    .map(img => (img.getAttribute('alt') || img.getAttribute('title') || '').trim())
                    .filter(Boolean);
                if (imageLabels.length) return imageLabels.join('\n');
                if (el.querySelector && el.querySelector('img,canvas,svg[aria-label]')) return '[图像回答已生成]';
                return '';
            }
            function visible(el) {
                if (!el || !el.isConnected) return false;
                const style = getComputedStyle(el);
                const rect = el.getBoundingClientRect();
                return style.display !== 'none' && style.visibility !== 'hidden' && rect.width > 0 && rect.height > 0;
            }
            function contextOf(el) {
                const parts = [];
                let cur = el;
                for (let i = 0; cur && i < 7; i += 1, cur = cur.parentElement) {
                    const cls = typeof cur.className === 'string' ? cur.className : '';
                    parts.push(cls, cur.id || '', cur.getAttribute('data-testid') || '',
                               cur.getAttribute('data-message-author-role') || '', cur.getAttribute('data-role') || '',
                               cur.getAttribute('aria-label') || '', cur.getAttribute('role') || '');
                }
                return parts.join(' ').toLowerCase();
            }
            function looksLikeThinking(ctx) {
                return ['thinking','reasoning','thought','think-content','chain-of-thought',
                        '思考过程','深度思考','思考中','已思考','推理过程'].some(k => ctx.includes(k));
            }
            function looksLikeUser(ctx) {
                return /(^|[\s_-])(user|human)([\s_-]|$)|data-message-author-role user|data-role user/.test(ctx);
            }
            function looksLikeAssistant(ctx) {
                return /assistant|bot|answer|ai-message|data-message-author-role assistant|data-role assistant/.test(ctx);
            }

            const raw = Array.from(document.querySelectorAll(cfg.selector)).filter(visible);
            const seenElements = new Set();
            const seenText = new Set();
            const items = [];
            for (const el of raw.slice().reverse()) {
                if (seenElements.has(el)) continue;
                seenElements.add(el);
                const text = textOf(el);
                const html = el.innerHTML || '';
                if (!text && !html) continue;
                const ctx = contextOf(el);
                if (looksLikeUser(ctx) && !looksLikeAssistant(ctx)) continue;
                // 多个宽泛选择器可能命中父子节点；相同文本只保留更靠后的一个。
                const signature = text.slice(0, 12000);
                if (signature && seenText.has(signature)) continue;
                if (signature) seenText.add(signature);
                items.push({text, html, thinking: looksLikeThinking(ctx), ctx});
            }
            items.reverse();

            const baseCount = Math.max(0, Number((cfg.baseline || {}).count || 0));
            const lastBefore = String((cfg.baseline || {}).last_text || '');
            let current = items.slice(baseCount);
            // React 常会复用最后一个消息节点：数量不变但文本持续更新。
            if (!current.length && items.length && items[items.length - 1].text !== lastBefore) {
                current = [items[items.length - 1]];
            }

            let thinkingItems = current.filter(x => x.thinking);
            let answerItems = current.filter(x => !x.thinking);
            if (current.length >= 2) {
                const explicitAnswers = current.filter(x => /assistant|answer|bot|ai-message/.test(x.ctx) && !x.thinking);
                const last = explicitAnswers.length ? explicitAnswers[explicitAnswers.length - 1] : current[current.length - 1];
                const lastItem = items.length ? items[items.length - 1] : null;
                // 保留所有非 thinking 的 answer item 文本，防止 &&& 内容在多 DOM 元素中被丢弃
                const nonThinking = current.filter(x => !x.thinking);
                const allTexts = nonThinking.map(x => (x.text || '').trim()).filter(Boolean);
                const combinedText = allTexts.join('\n\n');
                const allHtmls = nonThinking.map(x => (x.html || '')).filter(Boolean);
                const combinedHtml = allHtmls.join('\n');
                answerItems = [last];
                thinkingItems = current.filter(x => x !== last && x.thinking);
                return {
                    thinking_text: thinkingItems.filter(x => (x.text || '').trim()).map(x => x.text).filter((v,i,a) => a.indexOf(v)===i).join('\n\n'),
                    answer_text: combinedText || (last ? (last.text || '') : ''),
                    answer_html: combinedHtml || (last ? (last.html || '') : ''),
                    candidate_count: items.length,
                    last_candidate_text: lastItem ? (lastItem.text || '') : ''
                };
            }
            const uniqueThinking = [];
            for (const item of thinkingItems) {
                const txt = (item.text || '').trim();
                if (txt && !uniqueThinking.includes(txt)) uniqueThinking.push(txt);
            }
            const answer = answerItems.length ? answerItems[answerItems.length - 1] : null;
            const lastItem = items.length ? items[items.length - 1] : null;
            return {
                thinking_text: uniqueThinking.join('\n\n'),
                answer_text: answer ? (answer.text || '') : '',
                answer_html: answer ? (answer.html || '') : '',
                candidate_count: items.length,
                last_candidate_text: lastItem ? (lastItem.text || '') : ''
            };
        }''', {"baseline": baseline, "selector": self.answer_selector})

    async def _answer_baseline(self):
        snapshot = await self._capture_stream_snapshot({"count": 0, "last_text": ""})
        return {
            "count": int(snapshot.get("candidate_count", 0) or 0),
            "last_text": snapshot.get("last_candidate_text", "") or ""
        }

    @staticmethod
    def _push_stream(stream_callback, event_type, payload=None):
        if stream_callback is None:
            return
        try:
            stream_callback(event_type, payload or {})
        except Exception as e:
            log.warning("stream 回调异常: %s", e)

    async def ask(self, prompt, file_paths=None, stream_callback=None):
        """发送问题并实时回传思考/答案快照。

        Args:
            prompt: 问题文本。
            file_paths: 可选附件文件路径列表。
            stream_callback: 可选流式回调解耦，接收 (event_type, payload)。

        Returns:
            tuple: (html, text, code_blocks)

        Raises:
            RuntimeError: 会话未初始化或输入框不可见。
            TimeoutError: 等待回答超时。
        """
        if not self._initialized:
            raise RuntimeError("会话未初始化")

        # 重置取消事件，避免上次暂停泄漏到本次
        self._cancel_event.clear()
        log.info("发送问题: %s...", prompt[:50])
        self.last_thinking = ""

        if file_paths is None:
            file_list = []
        elif isinstance(file_paths, str):
            file_list = [file_paths]
        else:
            file_list = file_paths

        await self._ensure_model_mode()
        if self.model.get("vision") and self.model_key == "image" and not file_list:
            log.info("识图模式但未附加图片，按文本问题发送")

        for fpath in file_list:
            if not os.path.exists(fpath):
                raise FileNotFoundError(f"文件不存在: {fpath}")
            log.info("上传文件: %s", fpath)
            await self.upload_file(fpath)
            log.debug("文件上传完成")

        input_box = await self._first_visible(
            self.provider.get("input_selectors", ["textarea"]),
            timeout=int(self.settings.get("timeouts.input_visible_ms", 30000))
        )
        if input_box is None:
            raise RuntimeError(f"{self.provider.get('label', self.provider_key)} 输入框不可见")

        is_disabled = await input_box.get_attribute("disabled")
        if is_disabled is not None:
            for _ in range(20):
                is_disabled = await input_box.get_attribute("disabled")
                if is_disabled is None:
                    break
                await asyncio.sleep(0.5)
            else:
                raise RuntimeError("输入框一直被禁用")

        if await self._is_generating():
            for _ in range(120):
                if not await self._is_generating():
                    break
                await asyncio.sleep(0.5)
        await self._ensure_model_mode()
        answer_baseline = await self._answer_baseline()

        await input_box.click()
        tag_name = (await input_box.evaluate("el => (el.tagName || '').toLowerCase()")) or ""
        if tag_name in ("textarea", "input"):
            await input_box.fill("")
            await input_box.fill(prompt)
        else:
            await input_box.press("Control+A")
            await input_box.press("Backspace")
            await input_box.type(prompt, delay=1)

        sent = False
        for sel in self.provider.get("send_selectors", []) or []:
            try:
                candidate = self.page.locator(sel).first
                if await candidate.count() > 0 and await candidate.is_visible():
                    await candidate.click()
                    log.debug("点击发送按钮 (%s)", sel)
                    sent = True
                    break
            except Exception:
                continue
        if not sent:
            await input_box.press("Enter")
            log.debug("按 Enter 发送")

        self._push_stream(stream_callback, "start", {"prompt": prompt})

        start_time = time.time()
        last_thinking = ""
        last_answer_text = ""
        last_answer_html = ""
        stable_count = 0
        content_seen = False
        final_snapshot = {"thinking_text": "", "answer_text": "", "answer_html": ""}

        request_timeout = int(self.settings.get("timeouts.agent_request_seconds", 600))
        poll_fast = max(0.08, int(self.settings.get("timeouts.stream_fast_poll_ms", 100)) / 1000.0)  # 生成中快速轮询
        poll_slow = max(0.3, int(self.settings.get("timeouts.stream_poll_ms", 200)) / 1000.0)         # 稳定后慢速轮询
        stable_target = max(1, int(self.settings.get("timeouts.stream_stable_checks", 7)))
        while time.time() - start_time < request_timeout:
            if self._cancel_event.is_set():
                log.info("ask() 被用户暂停")
                break
            generating = await self._is_generating()
            try:
                snapshot = await self._capture_stream_snapshot(answer_baseline)
            except Exception as e:
                log.warning("抓取快照失败: %s", e)
                snapshot = final_snapshot

            thinking = (snapshot.get("thinking_text") or "").strip()
            answer_text = (snapshot.get("answer_text") or "").strip()
            answer_html = snapshot.get("answer_html") or ""
            final_snapshot = snapshot

            changed = False
            if thinking != last_thinking:
                last_thinking = thinking
                self.last_thinking = thinking
                self._push_stream(stream_callback, "thinking", {"text": thinking})
                changed = True
            if answer_text != last_answer_text or answer_html != last_answer_html:
                last_answer_text = answer_text
                last_answer_html = answer_html
                self._push_stream(stream_callback, "answer", {"text": answer_text, "html": answer_html})
                changed = True

            if thinking or answer_text or answer_html:
                content_seen = True
            if changed or generating:
                stable_count = 0
            elif content_seen:
                stable_count += 1

            if not generating and content_seen and stable_count >= stable_target:
                await asyncio.sleep(int(self.settings.get("timeouts.final_verify_wait_ms", 550)) / 1000.0)
                verify = await self._capture_stream_snapshot(answer_baseline)
                verify_tuple = (
                    (verify.get("thinking_text") or "").strip(),
                    (verify.get("answer_text") or "").strip(),
                    verify.get("answer_html") or ""
                )
                if verify_tuple == (last_thinking, last_answer_text, last_answer_html):
                    final_snapshot = verify
                    break
                stable_count = 0
            # 动态轮询：生成中用 fast 间隔，稳定后用 slow 间隔
            await asyncio.sleep(poll_fast if (changed or generating) else poll_slow)
        else:
            raise TimeoutError(f"等待回答超时（{request_timeout}秒）")

        await self.page.wait_for_timeout(int(self.settings.get("timeouts.final_dom_wait_ms", 300)))
        final_snapshot = await self._capture_stream_snapshot(answer_baseline)
        thinking = (final_snapshot.get("thinking_text") or last_thinking or "").strip()
        html = final_snapshot.get("answer_html") or last_answer_html
        text = (final_snapshot.get("answer_text") or last_answer_text or "").strip()
        self.last_thinking = thinking

        if not text:
            fallback = await self._capture_stream_snapshot({
                "count": max(0, int(answer_baseline.get("count", 0)) - 1),
                "last_text": answer_baseline.get("last_text", "")
            })
            fallback_text = (fallback.get("answer_text") or "").strip()
            if fallback_text and fallback_text != answer_baseline.get("last_text", ""):
                text = clean_text(fallback_text)
                html = fallback.get("answer_html") or html
        else:
            text = clean_text(text)
        if not text.strip():
            return "", "", []

        self._push_stream(stream_callback, "thinking", {"text": thinking})
        self._push_stream(stream_callback, "answer", {"text": text, "html": html})
        self._push_stream(stream_callback, "end", {"thinking": thinking, "text": text, "html": html})

        text_code_blocks = self._extract_code_blocks_from_text(text)
        html_code_blocks = await self._extract_code_blocks_from_html()
        if html_code_blocks:
            code_blocks = [(b['lang'], b['code']) for b in html_code_blocks]
        else:
            code_blocks = text_code_blocks

        log.info("获取回答: %d 字符, %d 思考, %d 代码块", len(text), len(thinking), len(code_blocks))
        return html, text, code_blocks

    @staticmethod
    def _extract_code_blocks_from_text(text: str):
        """从纯文本中提取代码块（仅匹配 ``` 包裹的内容）"""
        pattern = r'```(\w+)?[^\n]*\n(.*?)```'
        matches = re.findall(pattern, text, re.DOTALL)
        if matches:
            return [(lang or "", code) for lang, code in matches]
        return []

    async def _extract_code_blocks_from_html(self):
        """通过模拟点击复制按钮来提取代码块（保留原始缩进和格式）"""
        try:
            # 1. 注入剪贴板拦截器
            await self.page.evaluate('''() => {
                window.__origClipWrite = navigator.clipboard.writeText.bind(navigator.clipboard);
                window.__clipBuf = '';
                navigator.clipboard.writeText = function(text) {
                    window.__clipBuf = text;
                    return window.__origClipWrite(text);
                };
            }''')

            # 2. 逐个点击复制按钮，捕获代码内容
            result = await self.page.evaluate('''async (selector) => {
                const results = [];
                const preSelector = selector.split(',').map(s => s.trim() + ' pre').join(',');
                const pres = document.querySelectorAll(preSelector);

                for (const pre of pres) {
                    // 获取语言标识
                    const cls = pre.className || '';
                    const m = cls.match(/language-(\\w+)/);
                    const lang = m ? m[1] : '';

                    // 在 pre 的父级区域找"复制"按钮
                    let copyBtn = null;
                    const container = pre.parentElement || pre;
                    const btns = container.querySelectorAll('button');
                    for (const btn of btns) {
                        const t = (btn.textContent || '').trim();
                        if (t === '复制' || t.includes('复制') || t.toLowerCase().includes('copy')) {
                            copyBtn = btn;
                            break;
                        }
                    }

                    if (!copyBtn) continue;

                    // 清空缓冲区并点击
                    window.__clipBuf = '';
                    copyBtn.click();
                    await new Promise(r => setTimeout(r, 500));

                    const code = window.__clipBuf;
                    if (code && code.trim()) {
                        results.push({ lang: lang, code: code.trim() });
                    }
                }
                return results;
            }''', self.answer_selector)

            # 3. 恢复原始剪贴板
            await self.page.evaluate('''() => {
                if (window.__origClipWrite) {
                    navigator.clipboard.writeText = window.__origClipWrite;
                }
            }''')

            return result if result else []
        except Exception as e:
            log.warning("复制按钮提取失败: %s", e)
            return []

    async def _wait_for_answer_complete(self):
        await wait_for_answer_complete(self.page)

    async def new_chat(self):
        if self.page:
            await self.page.goto(
                self._provider_url(),
                wait_until="domcontentloaded",
                timeout=int(self.settings.get("timeouts.page_navigation_ms", 60000))
            )
            await self.page.wait_for_timeout(2000)
            self._configured_model_signature = None
            await self._ensure_model_mode()

    async def close(self):
        if self.context:
            try:
                await self.context.close()
            except Exception:
                pass
        if self.playwright:
            try:
                await self.playwright.stop()
            except Exception:
                pass


# ═══════════════════════════════════════════════════
# Claude Code 风格思考深度选择滑块（像素级复刻）
# ═══════════════════════════════════════════════════

class ClaudeCodeSlider(QWidget):
    """像素级复刻 Claude Code 的 thinking depth selector"""

    depthChanged = pyqtSignal(str)
    closeClicked = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(90)
        self.setMinimumWidth(400)

        self._levels = [
            {"label": "快", "sub": "快速响应 · 简单任务"},
            {"label": "中", "sub": "标准思考 · 速度均衡"},
            {"label": "深", "sub": "深度推理 · 平衡模式"},
            {"label": "极", "sub": "极致思考 · 耗时最长"},
        ]
        self._mode_names = ["fast", "medium", "smarter", "ultra"]
        self._current = 1.0
        self._hover = -1
        self._drag = False
        self._close_hover = False
        self._particles = []

        self._theme = "dark"
        self.set_theme("dark")

        self._anim = QTimer(self)
        self._anim.timeout.connect(self._tick_particles)
        self._anim.start(33)

        self.setMouseTracking(True)

    def _tick_particles(self):
        if int(round(self._current)) != 3:
            self._particles = []
            return
        if len(self._particles) < 60 and np.random.random() < 0.6:
            tx, ty = self._level_x(3.0), self._track_y()
            self._particles.append({
                'x': tx + np.random.uniform(-20, 20),
                'y': ty + np.random.uniform(-25, 25),
                'vx': np.random.uniform(-1.5, 1.5),
                'vy': np.random.uniform(-3.0, -0.5),
                'life': 1.0,
                'size': np.random.uniform(1.0, 5.0),
                'color': np.random.choice(['purple', 'gold', 'cyan', 'white'])
            })
        keep = []
        for p in self._particles:
            p['x'] += p['vx']; p['y'] += p['vy']; p['vy'] += 0.06
            p['life'] -= 0.018; p['size'] *= 0.98
            if p['life'] > 0 and p['size'] > 0.6:
                keep.append(p)
        self._particles = keep
        self.update()

    def _level_x(self, idx):
        m = 48
        return m + int((self.width() - m * 2) * idx / 3.0)

    def _track_y(self):
        return 48

    def _x_to_level(self, x):
        m = 48; r = self.width() - m * 2
        if r <= 0: return 0.0
        return max(0.0, min(3.0, (x - m) / r * 3.0))

    def _current_level_index(self):
        return max(0, min(3, int(round(self._current))))

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.TextAntialiasing)
        w, h = self.width(), self.height()
        ty = self._track_y()
        ci = self._current_level_index()

        # 标题
        p.setPen(self._text)
        p.setFont(QFont("微软雅黑", 11, QFont.Medium))
        p.drawText(20, 22, "思考深度")

        p.setPen(self._purple_light)
        p.setFont(QFont("微软雅黑", 11, QFont.Bold))
        p.drawText(95, 22, self._levels[ci]["label"])

        # 副标题
        p.setPen(self._sub)
        p.setFont(QFont("微软雅黑", 8))
        p.drawText(20, 42, self._levels[ci]["sub"])

        # 关闭按钮
        cbx, cby = w - 28, 14
        if self._close_hover:
            p.setBrush(self._close_bg)
            p.setPen(Qt.NoPen)
            p.drawEllipse(cbx - 9, cby - 9, 18, 18)
        p.setPen(QPen(self._close_btn, 2))
        p.drawLine(cbx - 4, cby - 4, cbx + 4, cby + 4)
        p.drawLine(cbx + 4, cby - 4, cbx - 4, cby + 4)

        # 轨道
        tx, tw, th = 24, w - 48, 10
        bg = QPainterPath()
        bg.addRoundedRect(tx, ty - th//2, tw, th, th//2, th//2)
        p.setPen(Qt.NoPen)
        p.setBrush(self._track)
        p.drawPath(bg)

        # 填充
        fx = self._level_x(self._current)
        if fx > tx:
            grad = QLinearGradient(tx, 0, fx, 0)
            grad.setColorAt(0, self._purple)
            grad.setColorAt(1, QColor(255, 215, 0) if ci == 3 else self._purple_light)
            fp = QPainterPath()
            fp.addRoundedRect(tx, ty - th//2, fx - tx, th, th//2, th//2)
            p.setBrush(grad)
            p.drawPath(fp)

        # Ultra 光晕
        if ci == 3:
            glow = QRadialGradient(fx, ty, 40)
            glow.setColorAt(0, QColor(168, 85, 247, 100))
            glow.setColorAt(0.5, QColor(168, 85, 247, 35))
            glow.setColorAt(1, QColor(0, 0, 0, 0))
            p.setBrush(glow)
            p.setPen(Qt.NoPen)
            p.drawEllipse(fx - 40, ty - 40, 80, 80)

        # 刻度点
        for i in range(4):
            lx = self._level_x(float(i))
            if i <= int(round(self._current)):
                c = QColor(255, 215, 0) if i == 3 else self._purple
                p.setBrush(c)
                p.setPen(QPen(self._purple_light, 1))
                p.drawEllipse(lx - 5, ty - 5, 10, 10)
            else:
                p.setBrush(self._track)
                p.setPen(Qt.NoPen)
                p.drawEllipse(lx - 4, ty - 4, 8, 8)
            if i == self._hover and not self._drag:
                p.setPen(QPen(QColor(200, 200, 255, 100), 1))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(lx - 7, ty - 7, 14, 14)

        # 粒子
        cmap = {'purple': (168, 85, 247), 'gold': (255, 215, 0),
                'cyan': (0, 206, 208), 'white': (240, 240, 255)}
        for pt in self._particles:
            r, g, b = cmap[pt['color']]
            c = QColor(r, g, b, int(255 * pt['life']))
            p.setBrush(c); p.setPen(Qt.NoPen)
            sz = pt['size']
            p.drawEllipse(int(pt['x'] - sz/2), int(pt['y'] - sz/2), int(sz), int(sz))

        # 滑块手柄
        sx, sy = self._level_x(self._current), ty
        p.setBrush(QColor(255, 255, 255))
        p.setPen(QPen(QColor(220, 220, 240), 1))
        p.drawEllipse(sx - 10, sy - 10, 20, 20)
        inner = self._purple if ci < 3 else QColor(255, 215, 0)
        p.setBrush(inner); p.setPen(Qt.NoPen)
        p.drawEllipse(sx - 5, sy - 5, 10, 10)

        # 档位文字
        for i in range(4):
            lx = self._level_x(float(i))
            p.setPen(self._text if i == ci else self._text_dim)
            p.setFont(QFont("微软雅黑", 7, QFont.Bold if i == ci else QFont.Normal))
            p.drawText(lx - 14, ty + 24, 28, 12, Qt.AlignCenter, self._levels[i]["label"])

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            cx, cy = self.width() - 28, 14
            if (e.x() - cx)**2 + (e.y() - cy)**2 <= 100:
                self.closeClicked.emit(); return
            self._drag = True
            self._update_level(e.pos())

    def mouseMoveEvent(self, e):
        cx, cy = self.width() - 28, 14
        close = (e.x() - cx)**2 + (e.y() - cy)**2 <= 100
        if close != self._close_hover:
            self._close_hover = close; self.update()
        if self._drag:
            self._update_level(e.pos())
        else:
            h = self._x_to_level(e.x())
            hi = int(round(h))
            if hi != self._hover:
                self._hover = hi; self.update()

    def mouseReleaseEvent(self, e):
        if self._drag:
            self._drag = False; self._hover = -1; self.update()

    def leaveEvent(self, e):
        self._hover = -1; self._close_hover = False; self.update()

    def _update_level(self, pos):
        nl = self._x_to_level(pos.x())
        old = self._current_level_index()
        self._current = nl
        new = self._current_level_index()
        if new != old:
            self.depthChanged.emit(self._mode_names[new])
        self.update()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Left, Qt.Key_Right):
            d = 1.0 if e.key() == Qt.Key_Right else -1.0
            ni = max(0, min(3, self._current_level_index() + (1 if e.key() == Qt.Key_Right else -1)))
            self._current = float(ni)
            self.depthChanged.emit(self._mode_names[ni])
            self.update()

    def get_depth(self):
        return self._mode_names[self._current_level_index()]

    def set_depth(self, name):
        for i, n in enumerate(self._mode_names):
            if n == name:
                self._current = float(i)
                self.update(); break

    def set_theme(self, theme):
        """同步主界面的深浅主题。"""
        self._theme = "light" if theme == "light" else "dark"
        if self._theme == "light":
            self._purple = QColor(102, 87, 224)
            self._purple_light = QColor(124, 105, 238)
            self._track = QColor(218, 222, 235)
            self._text = QColor(42, 47, 62)
            self._text_dim = QColor(127, 135, 153)
            self._sub = QColor(103, 112, 132)
            self._close_btn = QColor(114, 122, 143)
            self._close_bg = QColor(230, 233, 242)
        else:
            self._purple = QColor(124, 58, 237)
            self._purple_light = QColor(168, 85, 247)
            self._track = QColor(45, 45, 68)
            self._text = QColor(220, 220, 235)
            self._text_dim = QColor(120, 120, 150)
            self._sub = QColor(140, 140, 170)
            self._close_btn = QColor(100, 100, 130)
            self._close_bg = QColor(50, 50, 75)
        self.update()


class ChatInput(QTextEdit):
    """现代聊天输入框：Enter 发送，Shift+Enter 换行，并自动调整高度。"""

    sendRequested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptRichText(False)
        self.setTabChangesFocus(True)
        self.setMinimumHeight(50)
        self.setMaximumHeight(132)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.textChanged.connect(self._adjust_height)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            if event.modifiers() & Qt.ShiftModifier:
                super().keyPressEvent(event)
            elif event.modifiers() & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier):
                super().keyPressEvent(event)
            else:
                self.sendRequested.emit()
                event.accept()
            return
        super().keyPressEvent(event)

    def _adjust_height(self):
        doc_height = int(self.document().size().height()) + 18
        self.setFixedHeight(max(50, min(132, doc_height)))

    # 兼容原有 QLineEdit 调用接口
    def text(self):
        return self.toPlainText()

    def setText(self, text):
        self.setPlainText(text)
        cursor = self.textCursor()
        cursor.movePosition(cursor.End)
        self.setTextCursor(cursor)


# ════════ 主窗口 ════════
class MainWindow(QMainWindow):
    bashRenderSignal = pyqtSignal(str)
    _emit_agent_answer = pyqtSignal(str)
    _emit_agent_round = pyqtSignal(str)
    _emit_error = pyqtSignal(str)
    _screenshot_request = pyqtSignal(int, str)
    _emit_todo = pyqtSignal(object)
    _emit_agent_progress = pyqtSignal(int, int)  # current_round, max_rounds

    def __init__(self, visible=False):
        super().__init__()
        self.settings = AppSettings()
        self.history_store = ConversationHistoryStore(self.settings.resolve_path("paths.history_file", "./ai_worker_history.json"))
        self._current_history_id = None
        self._history_loading = False
        self._active_todo_id = None
        self._history_context_pending = False
        # 连接跨线程信号
        self._emit_agent_answer.connect(self._handle_agent_answer_from_thread)
        self._emit_agent_round.connect(self._handle_agent_round_from_thread)
        self._emit_error.connect(self._handle_error_from_thread)
        self._screenshot_request.connect(self._handle_screenshot_request)
        self._emit_todo.connect(self._handle_todo_event)
        self._emit_agent_progress.connect(self._on_agent_progress)
        self.setWindowTitle("多模型 AI Agent 工作台")
        self.resize(1180, 860)
        self.setMinimumSize(860, 640)
        self.setObjectName("MainWindow")

        self._qa_count = 0
        self._current_prompt = ""
        self._stream_counter = 0
        self._active_chat_stream_id = None
        self._agent_stream_ids = {}
        self._last_completed_agent_stream_id = None
        self._last_thinking = ""
        self._theme = self.settings.get("ui.theme", "dark")
        self._screenshot_events = {}
        self._screenshot_results = {}
        self._screenshot_counter = 0
        self._screenshot_lock = threading.Lock()

        self.task_queue = queue_mod.Queue()
        self.result_queue = queue_mod.Queue()
        self._waiting_text = False
        self._text_result = None
        self._answer_event = threading.Event()
        self._event_loop = None
        self._checking_results = False
        self._heartbeat_counter = 0
        self._g33_was_called = False

        self._session_thread = None
        self._session_running = False

        self._attached_files = []
        self.btn_attach = None
        self.attach_label = None
        self.btn_clear_attach = None
        self.attach_row = None
        self.provider_combo = None
        self.model_combo = None
        self.model_hint = None
        self._updating_model_controls = False

        # --- 模块 1: 授权管理器 ---
        self._auth_manager = AuthManager(show_dialog_callback=self._show_auth_dialog)

        # --- 模块 2: 工具执行器 ---
        self._tool_executor = ToolExecutor(
            auth_manager=self._auth_manager,
            log_callback=lambda msg: self._log_agent(msg, to_console=True)
        )
        self._tool_executor.set_defaults(
            timeout=int(self.settings.get("timeouts.tool_seconds", 60)),
            cwd=self.settings.resolve_path("paths.agent_work_dir", "./Agent_work"),
            authorization_required=bool(self.settings.get("agent.require_user_authorization", True))
        )

        # --- 模块 3: Agent 引擎（延迟初始化） ---
        self._agent_engine = None
        self._session = None
        self._session_loop_ref = None

        self._agent_log = None
        self.bashRenderSignal.connect(self._render_bash_block_ui)

        if not visible:
            self.setVisible(False)
        self._init_ui()
        self._init_history_sidebar()
        self._init_agent_log()
        self._init_agent_engine()
        self._start_session()

    def _init_agent_engine(self):
        """初始化 Agent 引擎（需要在 _init_ui 之后调用，因为需要 depth_slider）"""
        # 使用 request_queue + request_events 字典替代 run_coroutine_threadsafe
        # 原因：
        # 1. run_coroutine_threadsafe 要求事件循环处于运行状态
        # 2. session_loop 在 task_queue.get() 阻塞时循环未运行
        # 3. ThreadPoolExecutor 跨线程访问 self._session 违反线程安全
        # 新方案：agent 请求走 task_queue，session_loop 顺序处理，
        #         每个请求用独立的 Event 同步等待结果
        self._agent_ask_queue = queue_mod.Queue()
        self._agent_ask_events = {}
        self._agent_ask_counter = 0

        def ask_sync(prompt, file_paths=None):
            """同步调用 session.ask() — 通过共享 queue + Event 避免死锁"""
            # 生成唯一请求 ID
            with self._ask_counter_lock:
                self._agent_ask_counter += 1
                req_id = self._agent_ask_counter
            event = threading.Event()
            self._agent_ask_events[req_id] = event
            self._agent_status = f"Agent 正在向 AI 提问（请求 #{req_id}）…"
            log.debug("放入请求 #%d", req_id)

            # 内部 PASS/NO 与代码复核控制不在主 UI 中渲染，避免用户误以为需要手动回复。
            hidden_control = str(prompt or "").lstrip().startswith((
                "[FINAL_STATUS_CONTROL]", "[TOOL_CALL_CONTROL]", "[CODE_REVIEW_CONTROL]"
            ))
            self._agent_ask_queue.put((req_id, prompt, file_paths, hidden_control))

            # 等待 session_loop 处理完
            log.debug("等待请求 #%d 完成...", req_id)
            request_timeout = int(self.settings.get("timeouts.agent_request_seconds", 600))
            if not event.wait(timeout=request_timeout):
                self._agent_ask_events.pop(req_id, None)
                log.warning("请求 #%d 超时", req_id)
                raise TimeoutError(f"ask 超时（{request_timeout}秒），请求 ID={req_id}")

            # 取出结果
            result = self._agent_ask_results.pop(req_id, (None, None))
            self._last_thinking = self._agent_ask_thinking.pop(req_id, "")
            self._last_agent_answer_html = self._agent_ask_html.pop(req_id, "")
            self._agent_ask_events.pop(req_id, None)
            self._agent_status = f"Agent 已收到 AI 回答（请求 #{req_id}）"
            log.info("请求 #%d 完成，内容长度=%d", req_id, len(result[0]) if result[0] else 0)
            return result

        self._agent_ask_results = {}
        self._agent_ask_thinking = {}
        self._agent_ask_html = {}
        self._last_agent_answer_html = ""
        self._ask_counter_lock = threading.Lock()
        self._agent_status = ""

        self._agent_engine = AgentEngine(
            ask_func=ask_sync,
            auth_manager=self._auth_manager,
            tool_executor=self._tool_executor,
            log_callback=lambda msg: self._log_agent(msg, to_console=True),
            render_bash_callback=lambda cmd, output: self._render_bash_block(cmd, output),
            load_tools_func=self._load_agent_tools,
            build_system_prompt_func=lambda tools, depth: self._build_system_prompt(tools, depth),
            depth_slider=self.depth_slider,
            status_callback=lambda msg: setattr(self, '_agent_status', msg),
            round_callback=lambda text: self._emit_agent_round.emit(text),
            settings=self.settings,
            screenshot_callback=self._capture_ui_screenshot_sync,
            todo_callback=lambda event: self._emit_todo.emit(event),
            progress_callback=lambda current, max_r: self._emit_agent_progress.emit(current, max_r)
        )

    def _run_agent(self, user_prompt, file_paths=None):
        """运行 Agent - 委托给 AgentEngine"""
        if self._agent_engine is None:
            self._init_agent_engine()
        return self._agent_engine.run(user_prompt, file_paths)

    # ═══════════════ Agent 工具配置与提示 ═══════════════
    def _load_agent_tools(self):
        tools = []
        config_path = self.settings.resolve_path("paths.agent_config_file", "./agent.json")
        if not os.path.exists(config_path):
            default_config = [
                {"模式": "cmd", "调用": "where python", "修饰": "用来查看Python的位置"},
                {"模式": "exe", "调用": "my_exe.exe", "修饰": "my_exe.exe输出斐波那契数列"},
                {"模式": "cmd-x", "调用": "echo", "修饰": "输出你给定的内容"},
                {"模式": "exe-x", "调用": "python ", "修饰": "执行你提供的Python代码"}
            ]
            try:
                with open(config_path, "w", encoding="utf-8") as f:
                    json.dump(default_config, f, ensure_ascii=False, indent=4)
                log.info("已创建默认配置文件: %s", config_path)
            except Exception as e:
                raise RuntimeError(f"无法创建默认 agent.json: {e}")
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        for idx, item in enumerate(config, start=1):
            mode = item.get("模式")
            call = item.get("调用", "")
            desc = item.get("修饰", "")
            tools.append({"id": idx, "mode": mode, "call": call, "desc": desc})

        # 内置的 Codex/Claude Code 风格检查工具。优先使用 33/34/35，冲突时自动顺延。
        used_ids = {tool["id"] for tool in tools}
        def ensure_internal(call, desc, preferred_id):
            existing = next((tool for tool in tools if tool.get("call") == call), None)
            if existing:
                return existing["id"]
            tool_id = preferred_id
            while tool_id in used_ids:
                tool_id = max(used_ids or {0}) + 1
            used_ids.add(tool_id)
            tools.append({"id": tool_id, "mode": "internal", "call": call, "desc": desc})
            return tool_id
        self._write_tool_id = ensure_internal("__write_file__", "写入生成代码并自动执行语法检查", 33)
        self._verify_tool_id = ensure_internal("__verify_code__", "对已有代码执行可配置的语法与运行检查", 34)
        self._screenshot_tool_id = ensure_internal("__screenshot_ui__", "截取当前屏幕并作为附件交给 AI 检查 UI", 35)
        self._job_tool_id = ensure_internal("__tool_job__", "查询或等待 D 模式多线程任务", 36)
        self._read_file_tool_id = ensure_internal("__read_file__", "读取指定文件或目录的内容（路径相对于项目根目录）", 37)
        tools.sort(key=lambda item: item["id"])
        return tools

    def _build_depth_prompt(self, depth):
        """从设置中心读取分档，并生成严格、低冗余的 Agent 协议。"""
        modes = self.settings.get("agent.depth_modes", {}) or {}
        rule = modes.get(depth) or modes.get("medium") or {}
        max_rounds = int(rule.get("max_rounds", 8))
        role = str(self.settings.get("agent.base_prompt", "你是一个 Agent，可使用工具完成任务。"))
        ctx = str(self.settings.get("agent.project_context", "") or "")
        instruction = str(rule.get("instruction", "先规划、执行并验证结果。"))
        threshold = float(self.settings.get("agent.intent_confidence_threshold", 0.90))
        protocol = f"""
【交互协议】
1. 对真实意图把握低于 {threshold:.0%} 时，只输出两部分：首行 NEED_USER_INPUT，下一行一个最关键问题。不得调用工具、不得输出 PASS/NO。
2. 用户下一条消息是对该问题的回答；收到后继续原任务，不复述原问题或历史。已明确的信息不得再次询问。
3. PASS/NO 仅用于系统发出的 *_CONTROL 内部检查，用户不会手动反馈。非控制阶段禁止输出 PASS/NO。

【工具调用语法】
- 用《《》》包裹每个工具调用：《《<编号或G><标志> <参数>》》
- 同一回答内可以连续输出多个《《》》。
- 标志：S=显示窗口，H=隐藏窗口；G=获取输出，T=丢弃输出；W=等待完成，D=多线程派发后立即返回任务号；P=独立后台进程；J=JSON包装。
- 普通命令默认使用 SGW。需要真实输出或后续判断时必须 W；互不依赖且耗时的任务才用 D；GUI/服务常驻程序才用 P。
- D 与 W 二选一。D 返回任务号后，确实需要结果时再调用任务状态工具；不要无意义轮询。
- 已知道工具用法时直接调用，不要先调用 G。只有参数格式不确定时才用 G。
- 工具调用阶段不要解释计划、不要复述用户问题、不要重复相同调用。
- 收到 [TOOL_RESULTS] 后，只根据工具结果决定下一步。
""".strip()
        lines = [role, protocol]
        if ctx:
            lines.append(ctx)
        if instruction:
            lines.append(f"当前 {depth} 档：{instruction}")
        lines.append(f"最多 {max_rounds} 个执行轮次；控制校验每阶段最多一次，格式错误时不得循环重试。")
        if self.settings.get("agent.todo_for_complex_tasks", True):
            lines.append("复杂任务先建立 To-do UI，再执行；To-do 不需要在模型回答中重复输出。")
        if self.settings.get("agent.auto_code_check", True):
            lines.append("生成或修改代码后必须写入文件并查看真实检查退出码；失败时必须修正。")
        if self.settings.get("agent.mandatory_post_code_review", True):
            lines.append("代码结束前必须完成语法、UI、实际输出三项复核。")
        return "\n\n".join(lines), max_rounds

    def _build_system_prompt(self, tools, depth="medium"):
        depth_prompt, max_rounds = self._build_depth_prompt(depth)
        lines = [depth_prompt, "", "【可用工具索引】"]
        for tool in tools:
            name = re.sub(r"\s+", " ", str(tool.get("desc", ""))).strip()[:70]
            mode = tool.get("mode", "")
            lines.append(f"{tool['id']}: {name}（{mode}）")
        lines.append("G: 仅在不知道某工具参数格式时查询详细用法")
        write_tool = next((x for x in tools if x.get("call") == "__write_file__"), None)
        verify_tool = next((x for x in tools if x.get("call") == "__verify_code__"), None)
        shot_tool = next((x for x in tools if x.get("call") == "__screenshot_ui__"), None)
        job_tool = next((x for x in tools if x.get("call") == "__tool_job__"), None)
        lines.append("\n【高效选择规则】")
        if write_tool:
            lines.append(
                f"- 写代码：同一回答内输出 &&& + 完整代码块 + &&&，随后调用 {write_tool['id']}SGW 文件名.ext。"
                "写入工具自动做已配置的语法检查，不要另行重复检查，除非结果要求重试。"
            )
        if verify_tool:
            lines.append(f"- 检查已有文件：{verify_tool['id']}SGW <一个或多个路径>。")
        if shot_tool:
            lines.append(f"- UI 检查：先用 P 启动可见程序，再调用 {shot_tool['id']}SGW <说明>；不要在窗口尚未出现时截图。")
        if job_tool:
            lines.append(f"- D 任务取结果：{job_tool['id']}SGW <任务号>；只查一次，未完成时继续其他独立工作。")
        read_tool = next((x for x in tools if x.get("call") == "__read_file__"), None)
        if read_tool:
            lines.append(f"- 读文件：{read_tool['id']}SGW <路径>；无需自建 read_file.py，用此内置工具直接读取。")
        lines.append("- 文件读取、命令执行和网络查询尽量合并为最少调用；存在依赖关系时按顺序使用 W。")
        lines.append("\n开始处理当前用户消息。")
        return "\n".join(lines), max_rounds

    def _execute_tool(self, tool, param="", flags="SG"):
        """执行工具，委托给 ToolExecutor"""
        return self._tool_executor.execute(tool, param, flags)

    @staticmethod
    def _normalize_flags(raw: str) -> str:
        """将原始标志字符串标准化：前2位=窗口/输出，后2位=行为修饰(P/J)"""
        raw = raw.upper()
        has_hide = 'H' in raw
        has_show = 'S' in raw
        has_no_output = 'T' in raw
        has_get_output = 'G' in raw
        parallel = 'P' in raw
        json_out = 'J' in raw
        dispatch = 'D' in raw and 'W' not in raw
        if not has_hide and not has_show:
            flag1 = 'S'
        else:
            flag1 = 'H' if has_hide else 'S'
        if not has_no_output and not has_get_output:
            flag2 = 'G'
        else:
            flag2 = 'T' if has_no_output else 'G'
        result = flag1 + flag2
        if parallel:
            result += 'P'
        if json_out:
            result += 'J'
        result += 'D' if dispatch else 'W'
        return result

    def agent_ask(self, user_prompt, file_paths=None):
        """兼容旧公开接口；统一委托给优化后的 AgentEngine。"""
        return self._run_agent(user_prompt, file_paths)

    # ═══════════════ UI 构建 ═══════════════
    def _init_ui(self):
        self.setStyleSheet("""
            QMainWindow#MainWindow { background: #0b0d12; }
            QToolBar#MainToolbar {
                background: #11141b;
                border: none;
                border-bottom: 1px solid #242834;
                spacing: 6px;
                padding: 7px 14px;
            }
            QToolBar#MainToolbar QToolButton {
                color: #cbd2e1;
                background: transparent;
                border: 1px solid transparent;
                border-radius: 9px;
                padding: 7px 10px;
                font-size: 12px;
            }
            QToolBar#MainToolbar QToolButton:hover {
                color: #ffffff;
                background: #1c202a;
                border-color: #303645;
            }
            QToolBar#MainToolbar QToolButton:checked {
                color: #d9d4ff;
                background: #26223a;
                border-color: #514886;
            }
            QStatusBar {
                color: #7f899d;
                background: #0b0d12;
                border-top: 1px solid #1d212b;
                font-size: 11px;
                padding-left: 12px;
            }
            QStatusBar::item { border: none; }
            QDialog { background: #141821; color: #e9edf5; }
            QMessageBox { background: #141821; }
            QLabel { color: #dfe5f1; }
        """)

        central = QWidget()
        central.setObjectName("CentralSurface")
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # 顶部导航栏
        tb = QToolBar("主工具栏")
        tb.setObjectName("MainToolbar")
        tb.setMovable(False)
        tb.setFloatable(False)
        tb.setFixedHeight(58)
        self.addToolBar(tb)

        brand = QWidget()
        brand_layout = QHBoxLayout(brand)
        brand_layout.setContentsMargins(0, 0, 12, 0)
        brand_layout.setSpacing(9)
        self.brand_icon = QLabel("✦")
        self.brand_icon.setStyleSheet("color:#9b87f5;font-size:22px;font-weight:700;")
        brand_layout.addWidget(self.brand_icon)
        self.brand_text = QLabel("多模型  AI")
        self.brand_text.setStyleSheet("color:#f5f7fb;font-size:15px;font-weight:650;")
        brand_layout.addWidget(self.brand_text)
        tb.addWidget(brand)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        tb.addWidget(spacer)

        self.act_login = QAction("登录", self)
        self.act_login.setToolTip("登录当前模型网站")
        self.act_login.triggered.connect(self._do_login)
        tb.addAction(self.act_login)

        self.act_copy = QAction("复制", self)
        self.act_copy.setToolTip("复制全部对话文本")
        self.act_copy.triggered.connect(self._copy_text)
        tb.addAction(self.act_copy)

        self.act_clear = QAction("新对话", self)
        self.act_clear.setToolTip("清空界面并开启新会话")
        self.act_clear.triggered.connect(self._clear)
        tb.addAction(self.act_clear)

        self.act_normal = QAction("普通", self)
        self.act_normal.setToolTip("以普通模式发送当前输入")
        self.act_normal.triggered.connect(self._send)
        tb.addAction(self.act_normal)

        self.act_agent = QAction("Agent", self)
        self.act_agent.setToolTip("以 Agent 模式发送当前输入")
        self.act_agent.triggered.connect(self._start_agent_mode)
        tb.addAction(self.act_agent)

        self.act_pause = QAction("⏸", self)
        self.act_pause.setToolTip("暂停当前的 AI 生成或 Agent 执行")
        self.act_pause.setVisible(False)
        self.act_pause.triggered.connect(self._on_pause)
        tb.addAction(self.act_pause)

        self.act_log = QAction("日志", self)
        self.act_log.setCheckable(True)
        self.act_log.setToolTip("显示 Agent 执行日志")
        self.act_log.triggered.connect(self._toggle_agent_log)
        tb.addAction(self.act_log)

        self.act_history = QAction("历史", self)
        self.act_history.setCheckable(True)
        self.act_history.setChecked(bool(self.settings.get("ui.history_sidebar_visible", True)))
        self.act_history.setToolTip("显示/隐藏对话历史侧边栏")
        self.act_history.triggered.connect(self._toggle_history_sidebar)
        tb.addAction(self.act_history)

        self.act_theme = QAction("浅色", self)
        self.act_theme.setToolTip("切换深色 / 浅色主题")
        self.act_theme.triggered.connect(self._toggle_theme)
        tb.addAction(self.act_theme)

        self.act_settings = QAction("设置", self)
        self.act_settings.setToolTip("打开设置中心")
        self.act_settings.triggered.connect(self._open_settings)
        tb.addAction(self.act_settings)

        # 聊天内容画布
        self.profile = QWebEngineProfile("deepseek_render", self)
        self.web = QWebEngineView()
        self.page_obj = QWebEnginePage(self.profile, self.web)
        self.web.setPage(self.page_obj)
        self.page_obj.setBackgroundColor(QColor("#0b0d12"))
        self.web.setStyleSheet("background:#0b0d12;border:none;")

        base_html = r'''<!DOCTYPE html>
<html data-theme="dark"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/contrib/auto-render.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/dompurify/dist/purify.min.js"></script>
<script>
window.MathJax = {
  tex: { inlineMath: [['\(','\)'],['$','$']], displayMath: [['\[','\]'],['$$','$$']] },
  options: { skipHtmlTags: ['script','noscript','style','textarea'] }
};
window.chatAutoScroll = true;
window.collapseAgentAfterFinish = true;
window.collapseThinkingAfterFinish = true;
window.allowRawHtml = true;
window.scrollChatToBottom = function() {
  if (window.chatAutoScroll === false) return;
  requestAnimationFrame(function() {
    var h = Math.max(document.body.scrollHeight, document.documentElement.scrollHeight);
    window.scrollTo({top:h, left:0, behavior:'auto'});
  });
};
window.escapeRichText = function(value) {
  return String(value == null ? '' : value)
    .replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')
    .replace(/"/g,'&quot;').replace(/'/g,'&#39;');
};
window.basicMarkdownToHtml = function(source) {
  var raw = String(source == null ? '' : source).replace(/\r\n?/g,'\n');
  var codeBlocks = [];
  raw = raw.replace(/```([\w+-]*)\n?([\s\S]*?)```/g, function(_, lang, code) {
    var token = '@@CODE_BLOCK_' + codeBlocks.length + '@@';
    var cleanCode = code.replace(/^\n|\n$/g,'');
    if (lang === 'todo') {
      var items = cleanCode.split('\n').filter(function(l){return l.trim();});
      var total = items.length, done = 0;
      var itemHtml = items.map(function(l){
        var checked = /^\s*-\s*\[x\]\s*/i.test(l);
        var text = l.replace(/^\s*-\s*\[[ x]\]\s*/i,'');
        if (checked) done++;
        return '<div class="todo-item' + (checked?' done':'') + '"><div class="todo-cb' + (checked?' checked':'') + '">' + (checked?'✓':'') + '</div><div class="todo-text">' + window.escapeRichText(text) + '</div></div>';
      }).join('');
      var pct = total ? Math.round(done/total*100) : 0;
      codeBlocks.push('<div class="todo-card todo-fallback"><div class="todo-head">📋 任务列表 (' + done + '/' + total + ')</div><div class="todo-grid">' + itemHtml + '</div><div class="todo-progress"><div style="height:4px;border-radius:4px;background:linear-gradient(90deg,var(--accent),var(--accent-soft));width:' + pct + '%"></div></div></div>');
    } else {
      codeBlocks.push('<pre><code class="language-' + window.escapeRichText(lang || '') + '">' + window.escapeRichText(cleanCode) + '</code></pre>');
    }
    return '\n' + token + '\n';
  });
  var html = window.escapeRichText(raw);
  html = html.replace(/^######\s+(.+)$/gm,'<h6>$1</h6>')
             .replace(/^#####\s+(.+)$/gm,'<h5>$1</h5>')
             .replace(/^####\s+(.+)$/gm,'<h4>$1</h4>')
             .replace(/^###\s+(.+)$/gm,'<h3>$1</h3>')
             .replace(/^##\s+(.+)$/gm,'<h2>$1</h2>')
             .replace(/^#\s+(.+)$/gm,'<h1>$1</h1>')
             .replace(/^&gt;\s?(.+)$/gm,'<blockquote>$1</blockquote>')
             .replace(/\*\*(.+?)\*\*/g,'<strong>$1</strong>')
             .replace(/__(.+?)__/g,'<strong>$1</strong>')
             .replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g,'$1<em>$2</em>')
             .replace(/`([^`\n]+)`/g,'<code>$1</code>')
             .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,'<a href="$2">$1</a>');
  // 简单列表：连续项目包装为 ul/ol。
  html = html.replace(/(?:^|\n)((?:[-*+]\s+.+(?:\n|$))+)/g, function(_, block) {
    var items = block.trim().split('\n').map(function(line){return '<li>'+line.replace(/^[-*+]\s+/,'')+'</li>';}).join('');
    return '\n<ul>'+items+'</ul>\n';
  });
  html = html.replace(/(?:^|\n)((?:\d+\.\s+.+(?:\n|$))+)/g, function(_, block) {
    var items = block.trim().split('\n').map(function(line){return '<li>'+line.replace(/^\d+\.\s+/,'')+'</li>';}).join('');
    return '\n<ol>'+items+'</ol>\n';
  });
  // GFM 风格表格的轻量回退。
  html = html.replace(/(^|\n)(\|?.+\|.+\n\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)+\|?\n(?:\|?.+\|.+(?:\n|$))+)/g, function(_, lead, block) {
    var rows=block.trim().split('\n').map(function(r){return r.replace(/^\||\|$/g,'').split('|').map(function(c){return c.trim();});});
    if(rows.length<3) return lead+block;
    var head='<thead><tr>'+rows[0].map(function(c){return '<th>'+c+'</th>';}).join('')+'</tr></thead>';
    var body='<tbody>'+rows.slice(2).map(function(r){return '<tr>'+r.map(function(c){return '<td>'+c+'</td>';}).join('')+'</tr>';}).join('')+'</tbody>';
    return lead+'<table>'+head+body+'</table>\n';
  });
  var blocks = html.split(/\n{2,}/).map(function(part) {
    var value=part.trim();
    if(!value) return '';
    if(/^<(h\d|ul|ol|pre|blockquote|table|hr)/i.test(value) || /^@@CODE_BLOCK_\d+@@$/.test(value)) return value;
    return '<p>'+value.replace(/\n/g,'<br>')+'</p>';
  });
  html=blocks.join('\n');
  codeBlocks.forEach(function(block,index){html=html.replace('@@CODE_BLOCK_'+index+'@@',block);});
  return html;
};
window.cleanRichHtml = function(rendered) {
  if (window.DOMPurify) {
    return window.DOMPurify.sanitize(rendered, {USE_PROFILES:{html:true}, ADD_ATTR:['target','rel','class']});
  }
  var tpl=document.createElement('template'); tpl.innerHTML=String(rendered || '');
  tpl.content.querySelectorAll('script,style,iframe,object,embed').forEach(function(el){el.remove();});
  tpl.content.querySelectorAll('*').forEach(function(el){
    Array.from(el.attributes).forEach(function(attr){
      if(/^on/i.test(attr.name) || (attr.name==='href' && /^javascript:/i.test(attr.value))) el.removeAttribute(attr.name);
    });
  });
  return tpl.innerHTML;
};
window.renderRichContent = function(node, content, contentIsHtml) {
  if (!node) return false;
  var raw = content == null ? '' : String(content);
  var rendered = '';
  if (contentIsHtml && window.allowRawHtml !== false) {
    rendered = raw;
  } else if (window.marked && window.marked.parse) {
    try { rendered = window.marked.parse(raw, {gfm:true, breaks:true}); }
    catch (e) { rendered = ''; }
  } else if (window.allowRawHtml !== false && /<([a-z][\w-]*)(?:\s[^>]*)?>[\s\S]*<\/\1>|<(table|pre|div|p|h[1-6]|ul|ol|blockquote|details|section)\b/i.test(raw)) {
    rendered = raw;
  }
  if (!rendered && raw) rendered = window.basicMarkdownToHtml(raw);
  try { rendered = window.cleanRichHtml(rendered); }
  catch (e) { rendered = window.basicMarkdownToHtml(raw); }
  node.innerHTML = rendered;
  if (!node.innerHTML.trim() && raw) node.textContent = raw;
  node.dataset.richRendered = '1';
  node.querySelectorAll('a').forEach(function(a) {a.target='_blank';a.rel='noopener noreferrer';});
  return true;
};
</script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js" async></script>
<style>
  :root {
    color-scheme: dark;
    --bg:#0b0d12; --bg-glow:rgba(104,86,220,.16);
    --panel:#12151c; --panel-soft:#171b24; --panel-raised:#1a1e28;
    --border:#262b37; --border-strong:#343b49;
    --text:#e8ecf4; --heading:#f5f7fb; --muted:#8d97aa; --soft-text:#aeb7c7;
    --accent:#8b7cf6; --accent-soft:#aaa1ff; --accent-2:#6557d9;
    --user:#5f54d9; --user-2:#4f46bd; --user-shadow:rgba(69,58,174,.16);
    --assistant-bg:rgba(18,21,28,.92); --assistant-shadow:rgba(0,0,0,.14);
    --quote-bg:#151821; --code-bg:#090b10; --code-inline:#23202e;
    --code-border:#292e3a; --code-inline-border:#39334d;
    --thinking-border:#35304d; --thinking-a:rgba(61,52,91,.34); --thinking-b:rgba(24,27,37,.62);
    --round-bg:rgba(20,24,34,.75); --terminal-head:#151820;
    --scroll-track:rgba(16,19,27,.58); --scroll-thumb:#4c5364; --scroll-thumb-hover:#7167c8;
  }
  html[data-theme="light"] {
    color-scheme: light;
    --bg:#f5f6fa; --bg-glow:rgba(112,94,225,.12);
    --panel:#ffffff; --panel-soft:#f2f3f8; --panel-raised:#ffffff;
    --border:#dfe2eb; --border-strong:#cdd2df;
    --text:#292d3a; --heading:#171a24; --muted:#737c90; --soft-text:#586174;
    --accent:#695be0; --accent-soft:#675ad8; --accent-2:#5245c6;
    --user:#6d5fe5; --user-2:#5749cf; --user-shadow:rgba(87,73,207,.18);
    --assistant-bg:rgba(255,255,255,.96); --assistant-shadow:rgba(37,43,64,.08);
    --quote-bg:#f0effb; --code-bg:#20232d; --code-inline:#eceaf8;
    --code-border:#343946; --code-inline-border:#d8d4ef;
    --thinking-border:#d9d4f1; --thinking-a:rgba(110,91,224,.10); --thinking-b:rgba(247,246,252,.96);
    --round-bg:rgba(255,255,255,.80); --terminal-head:#292d38;
    --scroll-track:rgba(226,229,237,.72); --scroll-thumb:#b7bdcb; --scroll-thumb-hover:#7b70cf;
  }
  * { box-sizing:border-box; scrollbar-width:thin; scrollbar-color:var(--scroll-thumb) transparent; }
  ::-webkit-scrollbar { width:10px; height:10px; }
  ::-webkit-scrollbar-track { background:var(--scroll-track); border-radius:999px; }
  ::-webkit-scrollbar-thumb {
    min-height:38px; border:2px solid var(--scroll-track); border-radius:999px;
    background:linear-gradient(180deg,var(--scroll-thumb),var(--accent));
  }
  ::-webkit-scrollbar-thumb:hover { background:var(--scroll-thumb-hover); }
  ::-webkit-scrollbar-corner { background:transparent; }
  html { scroll-behavior:auto; background:var(--bg); }
  body {
    margin:0; min-height:100vh;
    font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Noto Sans SC","Microsoft YaHei",sans-serif;
    font-size:15px; line-height:1.72; color:var(--text);
    background:radial-gradient(circle at 50% -20%,var(--bg-glow),transparent 35%),var(--bg);
  }
  #app { width:min(920px,calc(100% - 38px)); margin:0 auto; padding:30px 0 46px; }
  #welcome { min-height:calc(100vh - 90px); display:flex; align-items:center; justify-content:center; text-align:center; }
  .welcome-card { max-width:620px; padding:36px 28px; }
  .welcome-icon { width:58px; height:58px; margin:0 auto 18px; border-radius:18px; display:grid; place-items:center; font-size:28px; color:#fff; background:linear-gradient(135deg,#9b87f5,#6355d9); box-shadow:0 18px 50px rgba(104,86,220,.28); }
  .welcome-card h1 { margin:0 0 10px; font-size:30px; letter-spacing:-.7px; color:var(--heading); }
  .welcome-card p { margin:0; color:var(--muted); font-size:15px; }
  .welcome-hints { display:flex; justify-content:center; gap:8px; flex-wrap:wrap; margin-top:20px; }
  .welcome-hints span { color:var(--soft-text); background:var(--panel-soft); border:1px solid var(--border); border-radius:999px; padding:6px 11px; font-size:12px; }
  .qa-block { margin:0 0 30px; animation:messageIn .24s ease-out; }
  @keyframes messageIn { from{opacity:0;transform:translateY(8px)} to{opacity:1;transform:none} }
  .message-row { display:flex; gap:12px; align-items:flex-start; margin:16px 0; }
  .message-row.user { flex-direction:row-reverse; }
  .avatar { flex:0 0 34px; width:34px; height:34px; border-radius:11px; display:grid; place-items:center; font-size:11px; font-weight:750; border:1px solid var(--border); }
  .user-avatar { background:linear-gradient(135deg,#7467ec,#5145c5); color:#fff; }
  .ai-avatar { background:linear-gradient(135deg,var(--panel-raised),var(--panel-soft)); color:var(--accent-soft); }
  .message-content { max-width:calc(100% - 52px); min-width:0; }
  .message-row.user .message-content { display:flex; flex-direction:column; align-items:flex-end; }
  .message-meta { color:var(--muted); font-size:11px; margin:0 3px 5px; }
  .bubble { border-radius:18px; overflow-wrap:anywhere; }
  .user-bubble { max-width:720px; color:#fff; background:linear-gradient(135deg,var(--user),var(--user-2)); padding:11px 15px; border-bottom-right-radius:6px; box-shadow:0 8px 24px var(--user-shadow); white-space:normal; }
  .user-bubble code { color:#fff; background:rgba(255,255,255,.13); border-color:rgba(255,255,255,.22); }
  .user-bubble p:first-child { margin-top:0; } .user-bubble p:last-child { margin-bottom:0; }
  .assistant-bubble { width:100%; min-width:0; padding:16px 18px; background:var(--assistant-bg); border:1px solid var(--border); border-bottom-left-radius:6px; box-shadow:0 10px 32px var(--assistant-shadow); }
  .ds-markdown { color:var(--text); white-space:normal; }
  .ds-markdown > :first-child { margin-top:0; } .ds-markdown > :last-child { margin-bottom:0; }
  h1,h2,h3 { color:var(--heading); line-height:1.3; margin:1.25em 0 .5em; letter-spacing:-.3px; }
  h1{font-size:1.55em} h2{font-size:1.3em} h3{font-size:1.12em} p{margin:.55em 0}
  a { color:var(--accent-soft); text-decoration:none; } a:hover{text-decoration:underline} strong{color:var(--heading)}
  blockquote { margin:1em 0; padding:8px 14px; color:var(--soft-text); border-left:3px solid var(--accent); background:var(--quote-bg); border-radius:0 9px 9px 0; }
  hr { border:0; border-top:1px solid var(--border); margin:1.5em 0; }
  code { font-family:"Cascadia Code","SFMono-Regular",Consolas,monospace; font-size:.9em; color:var(--accent-soft); background:var(--code-inline); border:1px solid var(--code-inline-border); padding:2px 5px; border-radius:5px; }
  pre { position:relative; margin:1em 0; padding:42px 16px 16px; color:#dce2ec; background:var(--code-bg); border:1px solid var(--code-border); border-radius:13px; overflow:auto; box-shadow:inset 0 1px 0 rgba(255,255,255,.02); }
  pre::before { content:'CODE'; position:absolute; left:14px; top:10px; color:#8c95a7; font-size:10px; font-weight:700; letter-spacing:.9px; }
  pre code { color:inherit; background:none; border:0; padding:0; }
  .copy-code { position:absolute; right:9px; top:7px; color:#aeb6c6; background:#252a35; border:1px solid #414856; border-radius:7px; padding:4px 8px; font:11px inherit; cursor:pointer; }
  .copy-code:hover { color:#fff; border-color:#6d7587; }
  table { width:100%; border-collapse:separate; border-spacing:0; margin:1em 0; overflow:hidden; border:1px solid var(--border); border-radius:10px; }
  th,td { padding:9px 11px; text-align:left; border-bottom:1px solid var(--border); border-right:1px solid var(--border); }
  th:last-child,td:last-child{border-right:0} tr:last-child td{border-bottom:0} th{background:var(--panel-soft);color:var(--heading);font-weight:650}
  ul,ol{padding-left:1.45em} li{margin:.28em 0} .katex{font-size:1.08em} .katex-display{overflow-x:auto;overflow-y:hidden;padding:5px 0}
  .thinking-panel { display:none; margin:0 0 11px; border:1px solid var(--thinking-border); border-radius:12px; background:linear-gradient(180deg,var(--thinking-a),var(--thinking-b)); overflow:hidden; }
  .thinking-panel[open] { display:block; }
  .thinking-panel summary { display:flex; align-items:center; gap:8px; padding:7px 12px; cursor:pointer; color:var(--accent-soft); font-size:12px; font-weight:650; list-style:none; user-select:none; }
  .thinking-panel summary::-webkit-details-marker,.agent-call-panel>summary::-webkit-details-marker{display:none}
  .thinking-panel summary::after,.agent-call-panel>summary::after { content:'⌄'; margin-left:auto; color:var(--muted); transition:transform .18s ease; }
  .thinking-panel:not([open]) summary::after,.agent-call-panel:not([open])>summary::after { transform:rotate(-90deg); }
  .thinking-text { margin:0; padding:0 12px 8px; min-height:0; color:var(--soft-text); font-size:12px; line-height:1.58; white-space:pre-wrap; word-break:break-word; font-family:inherit; max-height:var(--thinking-max-height,240px); overflow:auto; }
  .thinking-text:empty { display:none; }
  .thinking-text::before { display:none !important; content:none !important; }
  .thinking-dot { width:7px; height:7px; border-radius:50%; background:#9385f7; box-shadow:0 0 0 0 rgba(147,133,247,.55); animation:thinkingPulse 1.25s infinite; }
  @keyframes thinkingPulse { 70%{box-shadow:0 0 0 7px rgba(147,133,247,0)} 100%{box-shadow:0 0 0 0 rgba(147,133,247,0)} }
  .live-answer:empty::before { content:'正在生成回答…'; color:var(--muted); }
  .live-answer.streaming::after { content:''; display:inline-block; width:7px; height:1.05em; margin-left:4px; vertical-align:-2px; border-radius:2px; background:#9b8ef8; animation:cursorBlink .82s steps(1) infinite; }
  @keyframes cursorBlink{50%{opacity:0}}
  .agent-stream-block { padding:0; white-space:normal; overflow:hidden; }
  .agent-call-panel { margin:0; }
  .agent-call-panel>summary { display:flex; align-items:center; gap:8px; padding:12px 14px; cursor:pointer; list-style:none; user-select:none; }
  .agent-call-panel>summary::after { order:3; }
  .agent-call-panel .stream-status { margin-left:auto; order:2; }
  .agent-call-body { padding:0 14px 14px; }
  .agent-stream-block .assistant-bubble { margin-top:9px; padding:12px 14px; background:var(--panel); }
  .stream-status { color:var(--muted); font-size:11px; }
  .final-html-card { border-color:var(--accent-2); box-shadow:0 14px 38px var(--assistant-shadow); }
  .todo-fallback { margin:14px 0; }
  .todo-fallback .todo-cb { display:inline-flex; width:18px; height:18px; border-radius:5px; border:2px solid var(--border-strong); align-items:center; justify-content:center; font-size:11px; color:transparent; flex-shrink:0; }
  .todo-fallback .todo-cb.checked { border-color:var(--accent); background:var(--accent); color:#fff; }
  .todo-fallback .todo-text { flex:1; min-width:0; }
  .todo-fallback .todo-item { display:flex; align-items:flex-start; gap:8px; padding:4px 0; }
  .todo-fallback .todo-item.done { opacity:.7; }
  .todo-fallback .todo-item.done .todo-text { text-decoration:line-through; color:var(--muted); }
  .clarify-card { margin:1em 0; padding:14px 17px; background:linear-gradient(135deg,rgba(139,124,246,.08),rgba(104,86,220,.04)); border:1px solid var(--thinking-border); border-radius:13px; }
  .clarify-card .clarify-q { font-size:14px; color:var(--heading); font-weight:600; }
  .clarify-card .clarify-hint { font-size:11px; color:var(--muted); margin-top:6px; }
  .todo-card { margin:14px 46px; padding:15px; border:1px solid var(--thinking-border); border-radius:14px; background:linear-gradient(135deg,var(--thinking-a),var(--panel)); }
  .todo-head { display:flex; align-items:center; gap:9px; color:var(--heading); font-weight:700; margin-bottom:10px; }
  .todo-grid { display:grid; gap:7px; }
  .todo-item { display:flex; align-items:flex-start; gap:9px; padding:8px 10px; border-radius:9px; color:var(--soft-text); background:rgba(127,127,127,.06); border:1px solid transparent; }
  .todo-item.active { color:var(--heading); border-color:var(--accent-2); background:var(--thinking-a); }
  .todo-item.done { opacity:.72; text-decoration:none; }
  .todo-mark { width:20px; height:20px; flex:0 0 20px; display:grid; place-items:center; border-radius:7px; border:1px solid var(--border-strong); font-size:11px; }
  .todo-item.done .todo-mark { color:#fff; background:var(--accent-2); border-color:var(--accent-2); }
  .todo-item.failed { color:#ef9a9a; border-color:#8f4141; }
  .round-block { margin:12px 46px; padding:12px 14px; color:var(--soft-text); background:var(--round-bg); border:1px dashed var(--border-strong); border-radius:12px; white-space:pre-wrap; word-break:break-word; }
  .round-title { color:var(--accent); font-size:11px; font-weight:650; margin:0; }
  .terminal-block { margin:12px 46px; border:1px solid var(--border); border-radius:12px; overflow:hidden; background:var(--code-bg); font-family:"Cascadia Code",Consolas,monospace; font-size:12px; }
  .terminal-head { padding:7px 12px; color:#aeb7c7; background:var(--terminal-head); border-bottom:1px solid var(--border); }
  .terminal-command { padding:10px 12px 4px; color:#b5acff; white-space:pre-wrap; word-break:break-all; }
  .terminal-output { padding:4px 12px 11px; color:#c9d0dc; white-space:pre-wrap; word-break:break-all; }
  @media(max-width:680px){#app{width:calc(100% - 22px);padding-top:18px}.assistant-bubble{padding:14px}.message-row{gap:9px}.avatar{width:30px;height:30px;flex-basis:30px}.round-block,.terminal-block{margin-left:10px;margin-right:10px}}
</style>
</head><body>
<div id="app">
  <div id="welcome"><div class="welcome-card"><div class="welcome-icon">✦</div><h1>今天想一起完成什么？</h1><p>支持连续对话、附件分析、代码渲染与 Agent 工具调用。</p><div class="welcome-hints"><span>解释复杂问题</span><span>编写与调试代码</span><span>分析本地文件</span></div></div></div>
  <div id="content"></div>
</div>
</body></html>'''
        self.page_obj.setHtml(base_html, QUrl("about:blank"))
        layout.addWidget(self.web, 1)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        self.progress.setFixedHeight(20)
        self.progress.setTextVisible(True)
        self.progress.setFormat("")
        self.progress.setStyleSheet(
            "QProgressBar{border:0;background:#171b24;color:#d9deea;font-size:11px;text-align:center;}"
            "QProgressBar::chunk{background:#8b7cf6;border-radius:1px;}"
        )
        layout.addWidget(self.progress)
        self._agent_round_current = 0
        self._agent_round_max = 0

        # 底部现代化输入区
        bar = QWidget()
        self._composer_bar = bar
        bar.setObjectName("ComposerShell")
        bar.setStyleSheet("QWidget#ComposerShell{background:#0b0d12;border-top:1px solid #1d212b;}")
        outer = QHBoxLayout(bar)
        outer.setContentsMargins(22, 12, 22, 16)
        outer.setSpacing(0)

        composer = QFrame()
        self._composer = composer
        composer.setObjectName("ComposerCard")
        composer.setMaximumWidth(940)
        composer.setStyleSheet("""
            QFrame#ComposerCard {
                background: #151922;
                border: 1px solid #2a303d;
                border-radius: 17px;
            }
            QPushButton#SoftButton {
                color:#aeb7c8; background:transparent; border:1px solid transparent;
                border-radius:8px; padding:5px 9px; font-size:12px;
            }
            QPushButton#SoftButton:hover { color:#fff; background:#202531; border-color:#303746; }
            QComboBox#ModelSelector {
                color:#cfd5e2; background:#10141c; border:1px solid #2d3442;
                border-radius:8px; padding:5px 9px; font-size:11px;
            }
            QComboBox#ModelSelector:hover { border-color:#514886; }
            QComboBox#ModelSelector::drop-down { border:0; width:18px; }
            QComboBox#ModelSelector QAbstractItemView {
                color:#e7eaf1; background:#171b24; border:1px solid #303746;
                selection-background-color:#332d55; outline:0;
            }
            QPushButton#SendButton {
                color:#fff; background:#7668e8; border:0; border-radius:12px;
                font-size:20px; font-weight:700;
            }
            QPushButton#SendButton:hover { background:#897bf2; }
            QPushButton#SendButton:pressed { background:#6255ca; }
            QPushButton#SendButton:disabled { color:#6f7685; background:#292e39; }
            QPushButton#PauseButton {
                color:#fff; background:#e74c3c; border:0; border-radius:10px;
                font-size:18px; font-weight:700;
            }
            QPushButton#PauseButton:hover { background:#ff6b5b; }
            QPushButton#PauseButton:pressed { background:#c0392b; }
        """)
        outer.addStretch(1)
        outer.addWidget(composer, 12)
        outer.addStretch(1)

        vbar = QVBoxLayout(composer)
        vbar.setContentsMargins(13, 10, 11, 9)
        vbar.setSpacing(7)

        self.attach_row = QWidget()
        attach_layout = QHBoxLayout(self.attach_row)
        attach_layout.setContentsMargins(2, 0, 2, 0)
        attach_layout.setSpacing(7)
        self.attach_label = QLabel()
        self.attach_label.setWordWrap(True)
        self.attach_label.setStyleSheet(
            "color:#c9c3ff;background:#242039;border:1px solid #3e3760;"
            "border-radius:8px;padding:5px 9px;font-size:11px;"
        )
        attach_layout.addWidget(self.attach_label, 1)
        self.btn_clear_attach = QPushButton("×")
        self.btn_clear_attach.setObjectName("SoftButton")
        self.btn_clear_attach.setToolTip("清除所有附件")
        self.btn_clear_attach.setFixedSize(28, 28)
        self.btn_clear_attach.clicked.connect(self._clear_attachments)
        attach_layout.addWidget(self.btn_clear_attach)
        self.attach_row.hide()
        vbar.addWidget(self.attach_row)

        input_row = QWidget()
        h = QHBoxLayout(input_row)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(9)

        self.input = ChatInput()
        self.input.setPlaceholderText("向当前模型发送消息…")
        self.input.setFont(QFont("微软雅黑", 11))
        self.input.setStyleSheet("""
            QTextEdit {
                color:#edf1f7; background:transparent; border:0;
                padding:7px 5px; selection-background-color:#6558cd;
            }
            QTextEdit:disabled { color:#707887; }
            QScrollBar:vertical { width:6px; background:transparent; }
            QScrollBar::handle:vertical { background:#394050; border-radius:3px; min-height:22px; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height:0; }
        """)
        self.input.sendRequested.connect(self._send_agent)
        h.addWidget(self.input, 1)

        self.btn_send = QPushButton("↑")
        self.btn_send.setObjectName("SendButton")
        self.btn_send.setToolTip("发送消息")
        self.btn_send.setFixedSize(44, 44)
        self.btn_send.clicked.connect(self._send_agent)
        h.addWidget(self.btn_send, 0, Qt.AlignBottom)
        
        # 暂停按钮（圆中方样式，初始隐藏）
        self.btn_pause = QPushButton("⏸")
        self.btn_pause.setObjectName("PauseButton")
        self.btn_pause.setToolTip("暂停当前的 AI 生成或 Agent 执行")
        self.btn_pause.setFixedSize(44, 44)
        self.btn_pause.setVisible(False)
        self.btn_pause.clicked.connect(self._on_pause)
        h.addWidget(self.btn_pause, 0, Qt.AlignBottom)
        vbar.addWidget(input_row)

        controls = QWidget()
        controls_layout = QHBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.setSpacing(3)

        self.btn_attach = QPushButton("＋  附件")
        self.btn_attach.setObjectName("SoftButton")
        self.btn_attach.setToolTip("添加文件（支持多选）")
        self.btn_attach.clicked.connect(self._add_attachment)
        controls_layout.addWidget(self.btn_attach)

        self.btn_depth = QPushButton("思考深度 · 中")
        self.btn_depth.setObjectName("SoftButton")
        self.btn_depth.setToolTip("调整 Agent 思考深度")
        self.btn_depth.clicked.connect(self._hide_depth_slider)
        controls_layout.addWidget(self.btn_depth)

        self.mode_badge = QLabel("Agent 默认发送 · 实时")
        self.mode_badge.setStyleSheet("color:#858fa2;font-size:11px;padding:0 6px;")
        controls_layout.addWidget(self.mode_badge)
        controls_layout.addStretch()

        self.shortcut_hint = QLabel("Enter 发送  ·  Shift+Enter 换行")
        self.shortcut_hint.setStyleSheet("color:#697386;font-size:10px;padding-right:3px;")
        controls_layout.addWidget(self.shortcut_hint)
        vbar.addWidget(controls)

        model_row = QWidget()
        model_layout = QHBoxLayout(model_row)
        model_layout.setContentsMargins(2, 0, 2, 0)
        model_layout.setSpacing(7)
        model_label = QLabel("模型")
        model_label.setStyleSheet("color:#858fa2;font-size:11px;")
        model_layout.addWidget(model_label)
        self.provider_combo = QComboBox()
        self.provider_combo.setObjectName("ModelSelector")
        self.provider_combo.setToolTip("切换免费的模型网站")
        self.provider_combo.setMinimumWidth(150)
        model_layout.addWidget(self.provider_combo)
        self.model_combo = QComboBox()
        self.model_combo.setObjectName("ModelSelector")
        self.model_combo.setToolTip("切换当前网站的模型/模式")
        self.model_combo.setMinimumWidth(190)
        model_layout.addWidget(self.model_combo)
        self.model_hint = QLabel()
        self.model_hint.setStyleSheet("color:#697386;font-size:10px;padding-left:3px;")
        model_layout.addWidget(self.model_hint, 1)
        vbar.addWidget(model_row)
        self._populate_model_controls()
        self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)

        self.depth_slider = ClaudeCodeSlider()
        self.depth_slider.set_depth("medium")
        self.depth_slider.depthChanged.connect(self._on_depth_changed)
        self.depth_slider.closeClicked.connect(self._hide_depth_slider)
        self.depth_slider.set_depth(self.settings.get("ui.default_depth", "medium"))
        self.depth_slider.hide()
        vbar.addWidget(self.depth_slider)

        layout.addWidget(bar)
        self.page_obj.loadFinished.connect(lambda _ok: self._sync_web_theme())
        self._apply_theme(self._theme)
        self.statusBar().showMessage("就绪 · 首次使用请先登录")

    def _history_model_key(self):
        provider = str(self.settings.get("network.provider", "deepseek") or "deepseek")
        model = str(self.settings.get("network.model", "pro") or "pro")
        return f"{provider}:{model}"

    def _init_history_sidebar(self):
        dock = QDockWidget("模型历史", self)
        dock.setObjectName("ModelHistory")
        dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)
        self.history_model_label = QLabel()
        self.history_model_label.setStyleSheet("color:#9d91f4;font-weight:650;padding:4px;")
        layout.addWidget(self.history_model_label)
        self.history_search = QLineEdit()
        self.history_search.setPlaceholderText("搜索历史记录…")
        self.history_search.textChanged.connect(self._refresh_history_sidebar)
        self.history_search.setStyleSheet(
            "QLineEdit{background:#1a1f2e;color:#d9deea;border:1px solid #29303d;border-radius:6px;padding:5px 8px;}"
        )
        layout.addWidget(self.history_search)
        self.history_list = QListWidget()
        self.history_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.history_list.setStyleSheet(
            "QListWidget{background:#11151d;color:#d9deea;border:1px solid #29303d;border-radius:10px;padding:5px;}"
            "QListWidget::item{padding:9px 8px;border-radius:7px;}"
            "QListWidget::item:selected{background:#302a50;color:#fff;}"
        )
        self.history_list.itemClicked.connect(self._on_history_selected)
        layout.addWidget(self.history_list, 1)
        row = QHBoxLayout()
        btn_new = QPushButton("＋ 新对话")
        btn_new.clicked.connect(self._clear)
        btn_delete = QPushButton("删除")
        btn_delete.clicked.connect(self._delete_selected_history)
        row.addWidget(btn_new, 1)
        row.addWidget(btn_delete)
        layout.addLayout(row)
        dock.setWidget(panel)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)
        dock.setVisible(bool(self.settings.get("ui.history_sidebar_visible", True)))
        self.history_dock = dock
        self._current_history_id = self.history_store.latest_session_id(self._history_model_key())
        if not self._current_history_id:
            self._current_history_id = self.history_store.create_session(self._history_model_key())
        self._refresh_history_sidebar()
        QTimer.singleShot(200, self._render_current_history)

    def _ensure_history_session(self):
        key = self._history_model_key()
        if not self._current_history_id or self.history_store.get_session(key, self._current_history_id) is None:
            self._current_history_id = self.history_store.create_session(key)
        return self._current_history_id

    def _append_history(self, role, text="", html="", meta="", thinking=""):
        session_id = self._ensure_history_session()
        self.history_store.append_message(self._history_model_key(), session_id, role, text, html, meta, thinking)
        self._refresh_history_sidebar()

    def _refresh_history_sidebar(self):
        if not hasattr(self, "history_list"):
            return
        self._history_loading = True
        try:
            key = self._history_model_key()
            self.history_model_label.setText(key.replace(":", "  ·  "))
            self.history_list.clear()
            search_text = getattr(self, 'history_search', None)
            query = (search_text.text() or "").strip().lower() if search_text else ""
            selected_item = None
            for session in self.history_store.list_sessions(key):
                title = session.get("title") or "新对话"
                updated = str(session.get("updated_at", "")).replace("T", " ")[:16]
                if query and query not in title.lower() and query not in updated.lower():
                    continue
                item = QListWidgetItem(f"{title}\n{updated}")
                item.setData(Qt.UserRole, session.get("id"))
                self.history_list.addItem(item)
                if session.get("id") == self._current_history_id:
                    selected_item = item
            if selected_item:
                self.history_list.setCurrentItem(selected_item)
        finally:
            self._history_loading = False

    def _on_history_selected(self, item):
        if self._history_loading or item is None:
            return
        self._current_history_id = item.data(Qt.UserRole)
        self._history_context_pending = True
        self._render_current_history()
        if self._session_running:
            self.task_queue.put(("new_chat",))

    def _delete_selected_history(self):
        item = self.history_list.currentItem() if hasattr(self, "history_list") else None
        if item is None:
            return
        session_id = item.data(Qt.UserRole)
        self.history_store.delete_session(self._history_model_key(), session_id)
        self._current_history_id = self.history_store.latest_session_id(self._history_model_key())
        if not self._current_history_id:
            self._current_history_id = self.history_store.create_session(self._history_model_key())
        self._refresh_history_sidebar()
        self._render_current_history()

    def _render_current_history(self):
        if not hasattr(self, "page_obj"):
            return
        session = self.history_store.get_session(self._history_model_key(), self._current_history_id)
        messages = (session or {}).get("messages", [])
        payload = json.dumps(messages, ensure_ascii=False)
        js = f"""
            (function(){{
                var container=document.getElementById('content');
                var welcome=document.getElementById('welcome');
                if(!container)return; container.innerHTML='';
                var messages={payload};
                if(!messages.length){{if(welcome)welcome.style.display='flex';return;}}
                if(welcome)welcome.style.display='none';
                messages.forEach(function(msg){{
                    var row=document.createElement('div');
                    row.className='message-row '+(msg.role==='user'?'user':'assistant');
                    var avatar=document.createElement('div');
                    avatar.className='avatar '+(msg.role==='user'?'user-avatar':'ai-avatar');
                    avatar.textContent=msg.role==='user'?'你':'AI';
                    var content=document.createElement('div'); content.className='message-content';
                    var meta=document.createElement('div'); meta.className='message-meta'; meta.textContent=msg.meta||(msg.role==='user'?'你':'AI · 历史回答');
                    var bubble=document.createElement(msg.role==='assistant'?'article':'div');
                    bubble.className='bubble '+(msg.role==='user'?'user-bubble user-question':'assistant-bubble ds-markdown final-html-card');
                    content.appendChild(meta); content.appendChild(bubble); row.appendChild(avatar); row.appendChild(content); container.appendChild(row);
                    if(window.renderRichContent) window.renderRichContent(bubble,msg.html||msg.text,!!msg.html);
                    else bubble.textContent=msg.text||'';
                }});
                if(window.scrollChatToBottom) window.scrollChatToBottom();
            }})();
        """
        self.page_obj.runJavaScript(js)
        QTimer.singleShot(80, self._decorate_history_content)

    def _render_user_question(self, prompt, meta="你"):
        prompt_json = json.dumps(prompt, ensure_ascii=False)
        meta_json = json.dumps(meta, ensure_ascii=False)
        js = f"""
            (function(){{var c=document.getElementById('content'),w=document.getElementById('welcome');if(!c)return;if(w)w.style.display='none';
            var row=document.createElement('div');row.className='message-row user';
            row.innerHTML='<div class="avatar user-avatar">你</div><div class="message-content"><div class="message-meta"></div><div class="bubble user-bubble user-question"></div></div>';
            row.querySelector('.message-meta').textContent={meta_json};
            var body=row.querySelector('.user-question'); if(window.renderRichContent)window.renderRichContent(body,{prompt_json},false);else body.textContent={prompt_json};
            c.appendChild(row);if(window.scrollChatToBottom)window.scrollChatToBottom();}})();
        """
        self.page_obj.runJavaScript(js)

    def _handle_todo_event(self, event):
        event = event or {}
        items = event.get("items") or []
        kind = event.get("event")
        active = int(event.get("active", 0))
        failed = bool(event.get("failed", False))
        if kind == "create" or not self._active_todo_id:
            self._active_todo_id = self._new_stream_id("todo")
        rid = json.dumps(self._active_todo_id)
        items_json = json.dumps(items, ensure_ascii=False)
        js = f"""
            (function(){{var c=document.getElementById('content'),w=document.getElementById('welcome');if(!c)return;if(w)w.style.display='none';
            var card=document.getElementById({rid});if(!card){{card=document.createElement('section');card.id={rid};card.className='todo-card';c.appendChild(card);}}
            var items={items_json}; var active={active}; var failed={str(failed).lower()};
            card.innerHTML='<div class="todo-head"><span>✦</span><span>复杂任务 To-do</span></div><div class="todo-grid"></div>';
            var grid=card.querySelector('.todo-grid');items.forEach(function(text,i){{var item=document.createElement('div');
              var done=i<active; item.className='todo-item '+(done?'done ':'')+(i===active?'active ':'')+(failed&&i===active?'failed':'');
              item.innerHTML='<span class="todo-mark">'+(done?'✓':(i+1))+'</span><span></span>';item.lastChild.textContent=text;grid.appendChild(item);}});
            if(window.scrollChatToBottom)window.scrollChatToBottom();}})();
        """
        self.page_obj.runJavaScript(js)

    def _history_context_for_backend(self):
        session = self.history_store.get_session(self._history_model_key(), self._current_history_id)
        messages = list((session or {}).get("messages", []))
        if messages and messages[-1].get("role") == "user" and messages[-1].get("text") == self._current_prompt:
            messages = messages[:-1]
        lines = []
        for msg in messages[-16:]:
            role = "用户" if msg.get("role") == "user" else "AI"
            text = clean_text(msg.get("text") or re.sub(r"<[^>]+>", " ", msg.get("html") or ""))
            if text:
                lines.append(f"[{role}] {text[:4000]}")
        return "\n\n".join(lines)[-18000:]

    def _decorate_history_content(self):
        self.page_obj.runJavaScript("""
            (function(){var root=document.getElementById('content');if(!root)return;
            root.querySelectorAll('pre').forEach(function(pre){if(pre.querySelector('.copy-code'))return;var raw=pre.querySelector('code')?pre.querySelector('code').innerText:pre.innerText;
            var btn=document.createElement('button');btn.className='copy-code';btn.textContent='复制';btn.onclick=function(){navigator.clipboard.writeText(raw);};pre.appendChild(btn);});
            try{if(window.renderMathInElement)renderMathInElement(root,{delimiters:[{left:'$$',right:'$$',display:true},{left:'\\(',right:'\\)',display:false},{left:'$',right:'$',display:false}],throwOnError:false});}catch(e){}
            })();
        """)

    def _apply_intent_policy(self, prompt):
        if not self.settings.get("agent.clarify_one_question_at_a_time", True):
            return prompt
        threshold = float(self.settings.get("agent.intent_confidence_threshold", 0.90))
        return (f"[当前消息规则：这是当前会话中的一条新用户消息；若它是在回答你上一条澄清问题，必须结合上一轮理解。"
                f"对意图把握低于 {threshold:.0%} 时只问一个最关键问题；达到门槛后直接回答。"
                "不要复述本消息或此前记录。]\n\n" + prompt)

    def _provider_configs(self):
        providers = self.settings.get("network.providers", {}) or {}
        return providers if isinstance(providers, dict) else {}

    def _populate_model_controls(self):
        if self.provider_combo is None or self.model_combo is None:
            return
        self._updating_model_controls = True
        try:
            providers = self._provider_configs()
            selected_provider = str(self.settings.get("network.provider", "deepseek") or "deepseek")
            self.provider_combo.blockSignals(True)
            self.provider_combo.clear()
            for key, config in providers.items():
                label = config.get("label", key) if isinstance(config, dict) else key
                self.provider_combo.addItem(str(label), key)
            provider_index = self.provider_combo.findData(selected_provider)
            if provider_index < 0 and self.provider_combo.count():
                provider_index = 0
            if provider_index >= 0:
                self.provider_combo.setCurrentIndex(provider_index)
            self.provider_combo.blockSignals(False)
            active_provider = self.provider_combo.currentData() or selected_provider
            self._populate_model_combo(active_provider, str(self.settings.get("network.model", "pro") or "pro"))
            self._refresh_model_identity()
        finally:
            self._updating_model_controls = False

    def _populate_model_combo(self, provider_key, selected_model=None):
        if self.model_combo is None:
            return
        provider = self._provider_configs().get(provider_key, {}) or {}
        models = provider.get("models", {}) or {}
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        for key, config in models.items():
            label = config.get("label", key) if isinstance(config, dict) else key
            self.model_combo.addItem(str(label), key)
        index = self.model_combo.findData(selected_model)
        if index < 0 and self.model_combo.count():
            index = 0
        if index >= 0:
            self.model_combo.setCurrentIndex(index)
        self.model_combo.blockSignals(False)

    def _refresh_model_identity(self):
        providers = self._provider_configs()
        provider_key = self.provider_combo.currentData() if self.provider_combo else self.settings.get("network.provider", "deepseek")
        model_key = self.model_combo.currentData() if self.model_combo else self.settings.get("network.model", "pro")
        provider = providers.get(provider_key, {}) or {}
        model = (provider.get("models", {}) or {}).get(model_key, {}) or {}
        provider_label = str(provider.get("label", provider_key))
        model_label = str(model.get("label", model_key))
        if hasattr(self, "brand_text"):
            self.brand_text.setText(f"{provider_label}  AI")
        if hasattr(self, "input"):
            self.input.setPlaceholderText(f"向 {provider_label} / {model_label} 发送消息…")
        if self.model_hint is not None:
            vision = " · 支持识图" if model.get("vision") else ""
            self.model_hint.setText(f"{provider_label}{vision}")
        if hasattr(self, "act_login"):
            self.act_login.setToolTip(f"登录 {provider_label}")
        self.setWindowTitle(f"{provider_label} · 多模型 AI Agent 工作台")

    def _on_provider_changed(self, _index):
        if self._updating_model_controls or self.provider_combo is None:
            return
        provider_key = self.provider_combo.currentData()
        if not provider_key:
            return
        self._updating_model_controls = True
        try:
            provider = self._provider_configs().get(provider_key, {}) or {}
            models = provider.get("models", {}) or {}
            selected_model = next(iter(models), "default")
            self._populate_model_combo(provider_key, selected_model)
            self.settings.set("network.provider", provider_key)
            self.settings.set("network.model", self.model_combo.currentData() or selected_model)
            self.settings.save()
            self._refresh_model_identity()
            self._current_history_id = self.history_store.latest_session_id(self._history_model_key())
            if not self._current_history_id:
                self._current_history_id = self.history_store.create_session(self._history_model_key())
            self._refresh_history_sidebar()
            self._history_context_pending = bool((self.history_store.get_session(self._history_model_key(), self._current_history_id) or {}).get("messages"))
            self._render_current_history()
        finally:
            self._updating_model_controls = False
        if self._agent_engine is not None:
            self._agent_engine.reset_dialog_state()
        self.statusBar().showMessage("正在切换模型网站并重启持久会话…")
        self._stop_session()
        while not self.task_queue.empty():
            try:
                self.task_queue.get_nowait()
            except queue_mod.Empty:
                break
        self._start_session()

    def _on_model_changed(self, _index):
        if self._updating_model_controls or self.model_combo is None:
            return
        model_key = self.model_combo.currentData()
        if not model_key:
            return
        self.settings.set("network.model", model_key)
        self.settings.save()
        self._refresh_model_identity()
        self._current_history_id = self.history_store.latest_session_id(self._history_model_key())
        if not self._current_history_id:
            self._current_history_id = self.history_store.create_session(self._history_model_key())
        self._refresh_history_sidebar()
        self._history_context_pending = bool((self.history_store.get_session(self._history_model_key(), self._current_history_id) or {}).get("messages"))
        self._render_current_history()
        if self._agent_engine is not None:
            self._agent_engine.reset_dialog_state()
        if self._session_running:
            self.task_queue.put(("switch_model", model_key))
        self.statusBar().showMessage(f"正在模拟点击模型按钮：{self.model_combo.currentText()}")

    def _toggle_theme(self, _checked=False):
        self._apply_theme("light" if self._theme == "dark" else "dark")
        self.settings.set("ui.theme", self._theme)
        self.settings.save()

    def _open_settings(self):
        dialog = SettingsDialog(self.settings, self)
        if dialog.exec() != QDialog.Accepted:
            return
        self._apply_runtime_settings(restart_session=True)
        self.statusBar().showMessage(f"设置已保存：{self.settings.path}")

    def _apply_runtime_settings(self, restart_session=False):
        self._tool_executor.set_defaults(
            timeout=int(self.settings.get("timeouts.tool_seconds", 60)),
            cwd=self.settings.resolve_path("paths.agent_work_dir", "./Agent_work"),
            authorization_required=bool(self.settings.get("agent.require_user_authorization", True))
        )
        self.depth_slider.set_depth(self.settings.get("ui.default_depth", "medium"))
        self._populate_model_controls()
        self._apply_theme(self.settings.get("ui.theme", "dark"))
        max_height = int(self.settings.get("ui.thinking_max_height", 240))
        self.page_obj.runJavaScript(f"document.documentElement.style.setProperty('--thinking-max-height','{max_height}px');")
        self.history_store = ConversationHistoryStore(self.settings.resolve_path("paths.history_file", "./ai_worker_history.json"))
        self._current_history_id = self.history_store.latest_session_id(self._history_model_key()) or self.history_store.create_session(self._history_model_key())
        self._refresh_history_sidebar()
        self._render_current_history()
        self._init_agent_engine()
        if restart_session:
            self._stop_session()
            self._start_session()

    def _sync_web_theme(self):
        if not hasattr(self, "page_obj"):
            return
        theme_json = json.dumps(self._theme)
        auto_scroll = "true" if self.settings.get("ui.auto_scroll_during_generation", True) else "false"
        collapse_agent = "true" if self.settings.get("ui.collapse_agent_call_after_finish", True) else "false"
        collapse_thinking = "true" if self.settings.get("ui.collapse_thinking_after_finish", True) else "false"
        allow_html = "true" if self.settings.get("ui.render_raw_html", True) else "false"
        max_height = int(self.settings.get("ui.thinking_max_height", 240))
        self.page_obj.runJavaScript(
            f"document.documentElement.setAttribute('data-theme', {theme_json});"
            f"window.chatAutoScroll={auto_scroll};window.collapseAgentAfterFinish={collapse_agent};"
            f"window.collapseThinkingAfterFinish={collapse_thinking};window.allowRawHtml={allow_html};"
            f"document.documentElement.style.setProperty('--thinking-max-height','{max_height}px');"
        )

    def _apply_theme(self, theme):
        self._theme = "light" if theme == "light" else "dark"
        light = self._theme == "light"
        c = {
            "bg": "#f5f6fa" if light else "#0b0d12",
            "toolbar": "#ffffff" if light else "#11141b",
            "panel": "#ffffff" if light else "#151922",
            "panel2": "#f1f3f7" if light else "#202531",
            "border": "#dfe2ea" if light else "#2a303d",
            "border2": "#cdd2df" if light else "#343b49",
            "text": "#292d3a" if light else "#edf1f7",
            "muted": "#747d91" if light else "#858fa2",
            "muted2": "#8a92a3" if light else "#697386",
            "accent": "#695be0" if light else "#7668e8",
            "accent_hover": "#5c4ed2" if light else "#897bf2",
            "accent_pressed": "#4e42bb" if light else "#6255ca",
            "attach_bg": "#eeecfb" if light else "#242039",
            "attach_border": "#d6d1f3" if light else "#3e3760",
            "attach_text": "#5d50bd" if light else "#c9c3ff",
            "scroll": "#b9bfcc" if light else "#394050",
            "scroll_hover": "#8176d4" if light else "#625a9c",
            "disabled": "#a1a7b4" if light else "#707887",
        }
        self.setStyleSheet(f"""
            QMainWindow#MainWindow {{ background:{c['bg']}; }}
            QToolBar#MainToolbar {{ background:{c['toolbar']}; border:none; border-bottom:1px solid {c['border']}; spacing:6px; padding:7px 14px; }}
            QToolBar#MainToolbar QToolButton {{ color:{c['text']}; background:transparent; border:1px solid transparent; border-radius:9px; padding:7px 10px; font-size:12px; }}
            QToolBar#MainToolbar QToolButton:hover {{ color:{c['text']}; background:{c['panel2']}; border-color:{c['border2']}; }}
            QToolBar#MainToolbar QToolButton:checked {{ color:{c['accent']}; background:{c['attach_bg']}; border-color:{c['attach_border']}; }}
            QStatusBar {{ color:{c['muted']}; background:{c['bg']}; border-top:1px solid {c['border']}; font-size:11px; padding-left:12px; }}
            QStatusBar::item {{ border:none; }}
            QDialog,QMessageBox {{ background:{c['panel']}; color:{c['text']}; }}
            QLabel {{ color:{c['text']}; }}
            QScrollBar:vertical {{ width:10px; margin:2px; background:transparent; }}
            QScrollBar:horizontal {{ height:10px; margin:2px; background:transparent; }}
            QScrollBar::handle:vertical,QScrollBar::handle:horizontal {{ background:{c['scroll']}; border-radius:5px; min-height:32px; min-width:32px; }}
            QScrollBar::handle:vertical:hover,QScrollBar::handle:horizontal:hover {{ background:{c['scroll_hover']}; }}
            QScrollBar::add-line,QScrollBar::sub-line {{ width:0px; height:0px; background:transparent; border:0; }}
            QScrollBar::add-page,QScrollBar::sub-page {{ background:transparent; }}
        """)
        if hasattr(self, "brand_icon"):
            self.brand_icon.setStyleSheet(f"color:{c['accent']};font-size:22px;font-weight:700;")
            self.brand_text.setStyleSheet(f"color:{c['text']};font-size:15px;font-weight:650;")
        if hasattr(self, "web"):
            self.page_obj.setBackgroundColor(QColor(c['bg']))
            self.web.setStyleSheet(f"background:{c['bg']};border:none;")
            self._sync_web_theme()
        if hasattr(self, "progress"):
            self.progress.setStyleSheet(f"QProgressBar{{border:0;background:{c['panel2']};}}QProgressBar::chunk{{background:{c['accent']};border-radius:1px;}}")
        if hasattr(self, "_composer_bar"):
            self._composer_bar.setStyleSheet(f"QWidget#ComposerShell{{background:{c['bg']};border-top:1px solid {c['border']};}}")
        if hasattr(self, "_composer"):
            self._composer.setStyleSheet(f"""
                QFrame#ComposerCard {{ background:{c['panel']}; border:1px solid {c['border']}; border-radius:17px; }}
                QPushButton#SoftButton {{ color:{c['muted']}; background:transparent; border:1px solid transparent; border-radius:8px; padding:5px 9px; font-size:12px; }}
                QPushButton#SoftButton:hover {{ color:{c['text']}; background:{c['panel2']}; border-color:{c['border2']}; }}
                QComboBox#ModelSelector {{ color:{c['text']}; background:{c['panel2']}; border:1px solid {c['border2']}; border-radius:8px; padding:5px 9px; font-size:11px; }}
                QComboBox#ModelSelector:hover {{ border-color:{c['accent']}; }}
                QComboBox#ModelSelector:disabled {{ color:{c['disabled']}; background:{c['panel2']}; }}
                QComboBox#ModelSelector::drop-down {{ border:0; width:18px; }}
                QComboBox#ModelSelector QAbstractItemView {{ color:{c['text']}; background:{c['panel']}; border:1px solid {c['border2']}; selection-background-color:{c['attach_bg']}; outline:0; }}
                QPushButton#SendButton {{ color:#fff; background:{c['accent']}; border:0; border-radius:12px; font-size:20px; font-weight:700; }}
                QPushButton#SendButton:hover {{ background:{c['accent_hover']}; }}
                QPushButton#SendButton:pressed {{ background:{c['accent_pressed']}; }}
                QPushButton#SendButton:disabled {{ color:{c['disabled']}; background:{c['panel2']}; }}
                QPushButton#PauseButton {{ color:#fff; background:#e74c3c; border:0; border-radius:10px; font-size:18px; font-weight:700; }}
                QPushButton#PauseButton:hover {{ background:#ff6b5b; }}
                QPushButton#PauseButton:pressed {{ background:#c0392b; }}
            """)
        if hasattr(self, "attach_label") and self.attach_label is not None:
            self.attach_label.setStyleSheet(f"color:{c['attach_text']};background:{c['attach_bg']};border:1px solid {c['attach_border']};border-radius:8px;padding:5px 9px;font-size:11px;")
        if hasattr(self, "mode_badge"):
            self.mode_badge.setStyleSheet(f"color:{c['muted']};font-size:11px;padding:0 6px;")
        if hasattr(self, "shortcut_hint"):
            self.shortcut_hint.setStyleSheet(f"color:{c['muted2']};font-size:10px;padding-right:3px;")
        if hasattr(self, "model_hint") and self.model_hint is not None:
            self.model_hint.setStyleSheet(f"color:{c['muted2']};font-size:10px;padding-left:3px;")
        if hasattr(self, "input"):
            self.input.setStyleSheet(f"""
                QTextEdit {{ color:{c['text']}; background:transparent; border:0; padding:7px 5px; selection-background-color:{c['accent']}; }}
                QTextEdit:disabled {{ color:{c['disabled']}; }}
                QScrollBar:vertical {{ width:8px; margin:2px; background:transparent; }}
                QScrollBar::handle:vertical {{ background:{c['scroll']}; border-radius:4px; min-height:24px; }}
                QScrollBar::handle:vertical:hover {{ background:{c['scroll_hover']}; }}
                QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {{ height:0; }}
                QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical {{ background:transparent; }}
            """)
        if hasattr(self, "mode_badge"):
            self.mode_badge.setStyleSheet(f"color:{c['muted']};font-size:11px;padding:0 6px;")
            self.shortcut_hint.setStyleSheet(f"color:{c['muted2']};font-size:10px;padding-right:3px;")
        if hasattr(self, "depth_slider"):
            self.depth_slider.set_theme(self._theme)
        if hasattr(self, "act_theme"):
            self.act_theme.setText("浅色" if self._theme == "dark" else "深色")
            self.act_theme.setToolTip("切换到浅色主题" if self._theme == "dark" else "切换到深色主题")
        if getattr(self, "_agent_log", None) is not None:
            self._style_agent_log_theme(c)

    # ══════════ 附件处理 ══════════
    def _add_attachment(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "选择要上传的文件", "",
            "所有文件 (*.*);;文本文件 (*.txt *.py *.md);;图片 (*.png *.jpg *.jpeg)"
        )
        if files:
            for f in files:
                if f not in self._attached_files:
                    self._attached_files.append(f)
            self._update_attach_ui()

    def _clear_attachments(self):
        self._attached_files.clear()
        self._update_attach_ui()

    def _update_attach_ui(self):
        if self._attached_files:
            names = [os.path.basename(f) for f in self._attached_files]
            shown = names[:3]
            suffix = f"  等 {len(names)} 个文件" if len(names) > 3 else ""
            self.attach_label.setText("附件  ·  " + "  ·  ".join(shown) + suffix)
            self.attach_row.show()
        else:
            self.attach_label.clear()
            self.attach_row.hide()

    # ══════════ 思考深度选择 ══════════
    def _on_depth_changed(self, name):
        labels = {"fast": "快", "medium": "中", "smarter": "深", "ultra": "极"}
        if hasattr(self, "btn_depth"):
            self.btn_depth.setText(f"思考深度 · {labels.get(name, name)}")
        self.statusBar().showMessage(f"思考深度：{labels.get(name, name)}")

    def _hide_depth_slider(self):
        self.depth_slider.setVisible(not self.depth_slider.isVisible())

    # ══════════════ Agent 日志 & Bash 显示 ══════════════
    def _init_agent_log(self):
        dock = QDockWidget("Agent 日志", self)
        dock.setObjectName("AgentLog")
        dock.setAllowedAreas(Qt.RightDockWidgetArea | Qt.BottomDockWidgetArea)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        top_bar = QWidget()
        self._agent_log_top_bar = top_bar
        top_bar.setStyleSheet("background:#141821;border-bottom:1px solid #282e3a;")
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(6, 2, 6, 2)

        btn_embed = QPushButton("◀ 回到嵌入模式")
        self._agent_log_embed_btn = btn_embed
        btn_embed.setFont(QFont("微软雅黑", 8))
        btn_embed.setStyleSheet(
            "QPushButton{color:#aeb7c8;background:#202531;border:1px solid #303746;"
            "border-radius:7px;padding:5px 9px;}"
            "QPushButton:hover{background:#292f3d;color:#fff;}"
        )
        btn_embed.clicked.connect(lambda: self.findChild(QDockWidget, "AgentLog").hide())
        top_layout.addWidget(btn_embed)
        top_layout.addStretch()
        layout.addWidget(top_bar)

        self._agent_log = QTextEdit()
        self._agent_log.setReadOnly(True)
        self._agent_log.setFont(QFont("Consolas", 9))
        self._agent_log.setStyleSheet(
            "QTextEdit{background:#0d1016;color:#cbd2df;border:0;padding:9px;"
            "selection-background-color:#5f54c9;}"
        )
        self._agent_log.document().setMaximumBlockCount(500)
        layout.addWidget(self._agent_log)

        dock.setWidget(container)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)
        dock.visibilityChanged.connect(self._on_log_visibility)
        dock.hide()
        self._apply_theme(self._theme)

    def _style_agent_log_theme(self, c):
        if getattr(self, "_agent_log_top_bar", None) is not None:
            self._agent_log_top_bar.setStyleSheet(f"background:{c['panel']};border-bottom:1px solid {c['border']};")
        if getattr(self, "_agent_log_embed_btn", None) is not None:
            self._agent_log_embed_btn.setStyleSheet(
                f"QPushButton{{color:{c['muted']};background:{c['panel2']};border:1px solid {c['border2']};border-radius:7px;padding:5px 9px;}}"
                f"QPushButton:hover{{background:{c['attach_bg']};color:{c['text']};}}"
            )
        self._agent_log.setStyleSheet(
            f"QTextEdit{{background:{c['bg']};color:{c['text']};border:0;padding:9px;selection-background-color:{c['accent']};}}"
            f"QScrollBar:vertical{{width:9px;margin:2px;background:transparent;}}"
            f"QScrollBar::handle:vertical{{background:{c['scroll']};border-radius:4px;min-height:28px;}}"
            f"QScrollBar::handle:vertical:hover{{background:{c['scroll_hover']};}}"
            f"QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical{{height:0;}}"
        )

    def _on_log_visibility(self, visible):
        self.act_log.setChecked(visible)

    def _log_agent(self, msg, to_console=True):
        if to_console:
            log.info("%s", msg)
        if self._agent_log:
            from PyQt5.QtCore import QTime
            t = QTime.currentTime().toString("HH:mm:ss")
            colored = msg.replace("[Agent]", '<span style="color:#4D6BFE">[Agent]</span>')
            colored = colored.replace("[Parse]", '<span style="color:#888">[Parse]</span>')
            colored = colored.replace("★", '<span style="color:#f0c040">★</span>')
            colored = colored.replace("✗", '<span style="color:#f44336">✗</span>')
            colored = colored.replace("\n", "<br>")
            self._agent_log.append(f'<span style="color:#666">{t}</span> {colored}')

    def _toggle_agent_log(self, checked):
        dock = self.findChild(QDockWidget, "AgentLog")
        if dock:
            dock.setVisible(checked)

    def _toggle_history_sidebar(self, checked):
        if hasattr(self, 'history_dock'):
            self.history_dock.setVisible(checked)
        self.settings.set("ui.history_sidebar_visible", checked)
        self.settings.save()

    # ══════════════ 授权对话框 ══════════════
    def _request_authorization(self, desc):
        """发起授权请求（由 ToolExecutor 内部调用）"""
        return self._auth_manager.request(desc)

    def _show_auth_dialog(self, desc):
        """自定义授权弹窗，限制内容高度 ≤10 行"""
        dlg = QDialog(self)
        dlg.setWindowTitle("授权请求")
        dlg.setMinimumWidth(420)
        vbox = QVBoxLayout(dlg)

        light = self._theme == "light"
        dialog_bg = "#ffffff" if light else "#141821"
        text_color = "#292d3a" if light else "#f0f3f8"
        muted_color = "#596174" if light else "#cbd2df"
        field_bg = "#f5f6fa" if light else "#0d1016"
        border = "#d7dbe5" if light else "#2c3340"
        soft_bg = "#eef0f5" if light else "#202531"
        soft_hover = "#e4e7ef" if light else "#292f3d"
        accent = "#695be0" if light else "#7668e8"
        accent_hover = "#5b4dd0" if light else "#897bf2"
        dlg.setStyleSheet(f"QDialog{{background:{dialog_bg};color:{text_color};}}")

        provider_label = "AI"
        try:
            provider_key = self.settings.get("network.provider", "deepseek")
            provider_label = (self.settings.get("network.providers", {}) or {}).get(provider_key, {}).get("label", provider_key)
        except Exception:
            pass
        label = QLabel(f"{provider_label} 想要：")
        label.setStyleSheet(f"font-size:15px;font-weight:650;color:{text_color};padding:4px 0;")
        vbox.addWidget(label)

        text = QTextEdit(dlg)
        text.setPlainText(desc)
        text.setReadOnly(True)
        text.setMaximumHeight(text.fontMetrics().lineSpacing() * 10 + 20)
        text.setStyleSheet(f"background:{field_bg};color:{muted_color};border:1px solid {border};border-radius:9px;padding:8px;")
        vbox.addWidget(text)

        hbox = QHBoxLayout()
        hbox.addStretch()
        btn_change = QPushButton("允许AI更改")
        btn_execute = QPushButton("直接执行")
        btn_change.setStyleSheet(f"QPushButton{{color:{muted_color};background:{soft_bg};border:1px solid {border};border-radius:8px;padding:7px 14px;}}QPushButton:hover{{background:{soft_hover};}}")
        btn_execute.setStyleSheet(f"QPushButton{{color:#fff;background:{accent};border:0;border-radius:8px;padding:7px 16px;}}QPushButton:hover{{background:{accent_hover};}}")
        btn_execute.setDefault(True)
        hbox.addWidget(btn_change)
        hbox.addWidget(btn_execute)
        vbox.addLayout(hbox)

        choice = {"value": AuthManager.AI_CHANGE}
        def choose_change():
            choice["value"] = AuthManager.AI_CHANGE
            dlg.accept()
        def choose_execute():
            choice["value"] = AuthManager.DIRECT_EXECUTE
            dlg.accept()
        btn_change.clicked.connect(choose_change)
        btn_execute.clicked.connect(choose_execute)
        dlg.exec()
        return choice["value"]

    # ══════════════ 后台会话管理 ══════════════
    def _send_agent(self):
        """从输入框取文本，启动后台 Agent 执行线程。"""
        prompt = self.input.text().strip()
        if not prompt:
            return
        files = list(self._attached_files)
        self._current_prompt = prompt
        continuing = bool(self._agent_engine and self._agent_engine.waiting_for_user())
        if not continuing:
            self._active_todo_id = None
        user_meta = "你 · Agent 补充信息" if continuing else "你 · Agent"
        self._append_history("user", text=prompt, meta=user_meta)
        self._render_user_question(prompt, meta=user_meta)
        self.input.clear()
        self._clear_attachments()
        log.debug("_set_busy(True)")
        self._set_busy(True)
        log.debug("statusBar showMessage")
        self.statusBar().showMessage("Agent 思考中…（等待 AI 响应）")
        QApplication.processEvents()
        log.debug("processEvents 完成")
        dock = self.findChild(QDockWidget, "AgentLog")
        if dock and self.act_log.isChecked():
            dock.show()

        # 安全超时：QTimer 不带 parent，跨线程安全
        self._agent_timeout_timer = QTimer()
        self._agent_timeout_timer.setSingleShot(True)
        self._agent_timeout_timer.timeout.connect(self._on_agent_timeout)
        self._agent_timeout_timer.start(int(self.settings.get("timeouts.agent_total_seconds", 600)) * 1000)

        def agent_thread():
            try:
                log.info("agent_thread 开始运行 agent")
                answer = self._run_agent(prompt, files if files else None)
                log.info("agent 完成, answer=%s", str(answer)[:100] if answer else "None")
                # 通过信号安全地停止超时定时器（跨线程）
                QTimer.singleShot(0, self._agent_timeout_timer.stop)
                # 通过信号将结果送回 GUI 线程
                self._emit_agent_answer.emit(answer)
            except Exception as e:
                QTimer.singleShot(0, self._agent_timeout_timer.stop)
                import traceback
                log.error("agent_thread 异常: %s", traceback.format_exc())
                self._emit_error.emit(f"Agent 错误: {e}\n{traceback.format_exc()}")
            finally:
                # 通过信号安全地恢复 UI 状态
                QTimer.singleShot(0, self._restore_ui_after_agent)

        threading.Thread(target=agent_thread, daemon=True).start()

    def _on_agent_timeout(self):
        """Agent 超时保护 — 强制恢复 UI 状态"""
        self._set_busy(False)
        self.statusBar().showMessage("⚠️ Agent 超时，请重试")
        seconds = int(self.settings.get("timeouts.agent_total_seconds", 600))
        self.result_queue.put(("error", f"Agent 执行超时（{seconds}秒），可能卡死在工具调用环节"))

    def _handle_agent_answer_from_thread(self, answer):
        """Agent 最终回答始终使用独立 HTML 卡片渲染，不覆盖内部模型调用卡片。"""
        answer = answer or ""
        provider_key = self.settings.get("network.provider", "deepseek")
        provider = (self.settings.get("network.providers", {}) or {}).get(provider_key, {}) or {}
        waiting = bool(self._agent_engine and self._agent_engine.waiting_for_user())
        meta = (f"{provider.get('label', provider_key)} · Agent 需要补充信息"
                if waiting else f"{provider.get('label', provider_key)} · Agent 最终回答")
        self._append_history("assistant", text=answer, html="", meta=meta, thinking=self._last_thinking)
        self._render_answer(answer, content_is_html=False, meta=meta, include_prompt=False)
        if waiting:
            self.statusBar().showMessage("Agent 正在等待你的补充信息；请直接输入答案后再次点击 Agent")
        elif self._active_todo_id:
            self._handle_todo_event({"event": "finish", "items": AgentEngine._build_todo_items(self._current_prompt), "active": 5})

    def _finalize_last_agent_stream(self, answer):
        root_id = self._last_completed_agent_stream_id
        if not root_id and self._agent_stream_ids:
            root_id = next(reversed(self._agent_stream_ids.values()))
        if not root_id:
            return False
        rid_json = json.dumps(root_id)
        answer_json = json.dumps(answer, ensure_ascii=False)
        js = f"""
            (function() {{
                var root=document.getElementById({rid_json}); if(!root)return;
                root.classList.add('agent-final-block');
                var title=root.querySelector('.agent-title');
                var status=root.querySelector('.stream-status');
                var body=root.querySelector('.live-answer');
                var callPanel=root.querySelector('.agent-call-panel');
                var thinking=root.querySelector('.thinking-panel');
                if(title) title.textContent='✦ Agent 正式回答';
                if(status) status.textContent='完成';
                if(callPanel) callPanel.open=true;
                if(thinking && window.collapseThinkingAfterFinish !== false) thinking.open=false;
                if(body) {{
                    if(window.renderRichContent) window.renderRichContent(body,{answer_json},false);
                    else body.innerHTML=window.basicMarkdownToHtml ? window.basicMarkdownToHtml({answer_json}) : {answer_json};
                    body.classList.remove('streaming'); body.classList.add('final-html-card');
                }}
                if(window.scrollChatToBottom) window.scrollChatToBottom();
            }})();
        """
        self.page_obj.runJavaScript(js)
        QTimer.singleShot(80, lambda rid=root_id: self._decorate_rendered_content(rid))
        self._last_completed_agent_stream_id = None
        self._set_busy(False)
        self.statusBar().showMessage("Agent 正式回答已完成")
        return True

    def _handle_agent_round_from_thread(self, text):
        """稍后收尾本轮显示，给 result_queue 中的 stream_end 留出处理时间。"""
        if text:
            QTimer.singleShot(260, lambda value=text: self._finish_agent_round_ui(value))

    def _finish_agent_round_ui(self, text):
        if self._last_completed_agent_stream_id:
            root_id = self._last_completed_agent_stream_id
            self._last_completed_agent_stream_id = None
            self._decorate_rendered_content(root_id)
            return
        if self._agent_stream_ids:
            root_id = next(reversed(self._agent_stream_ids.values()))
            self._decorate_rendered_content(root_id)
            return
        text_json = json.dumps(text, ensure_ascii=False)
        js = f"""
                (function() {{
                    var container = document.getElementById('content');
                    var welcome = document.getElementById('welcome');
                    if (!container) return;
                    if (welcome) welcome.style.display = 'none';
                    var div = document.createElement('div');
                    div.className = 'round-block';
                    var title = document.createElement('div');
                    title.className = 'round-title';
                    title.textContent = '✦ Agent 本轮结果';
                    var body = document.createElement('div');
                    body.className = 'ds-markdown';
                    div.appendChild(title);
                    div.appendChild(body);
                    container.appendChild(div);
                    if (window.renderRichContent) window.renderRichContent(body, {text_json}, false);
                    else body.innerHTML = window.basicMarkdownToHtml ? window.basicMarkdownToHtml({text_json}) : {text_json};
                    if (window.scrollChatToBottom) window.scrollChatToBottom();
                }})();
                """
        self.page_obj.runJavaScript(js)

    def _capture_ui_screenshot_sync(self, label="Agent UI inspection"):
        """工作线程请求 GUI 线程截屏，返回 FILEPATH 供下一轮作为附件上传。"""
        if not self.settings.get("agent.allow_ui_screenshot", True):
            return "设置已禁止 AI 截图检查 UI。"
        with self._screenshot_lock:
            self._screenshot_counter += 1
            request_id = self._screenshot_counter
        event = threading.Event()
        self._screenshot_events[request_id] = event
        self._screenshot_request.emit(request_id, str(label or "Agent UI inspection"))
        timeout = max(5, int(self.settings.get("timeouts.tool_seconds", 60)))
        if not event.wait(timeout=timeout):
            self._screenshot_events.pop(request_id, None)
            return f"截图超时（{timeout}秒）"
        result = self._screenshot_results.pop(request_id, "截图失败：没有返回结果")
        self._screenshot_events.pop(request_id, None)
        return result

    def _handle_screenshot_request(self, request_id, label):
        delay_ms = max(0, int(float(self.settings.get("timeouts.screenshot_delay_seconds", 1)) * 1000))
        def capture():
            try:
                screen = QApplication.primaryScreen()
                if screen is None:
                    raise RuntimeError("未找到可用屏幕")
                folder = self.settings.resolve_path("paths.screenshot_dir", "./Agent_work/screenshots")
                os.makedirs(folder, exist_ok=True)
                safe_label = re.sub(r'[^0-9A-Za-z_\-\u4e00-\u9fff]+', '_', label).strip('_')[:36] or 'ui'
                filename = f"ui_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{safe_label}.png"
                path = os.path.join(folder, filename)
                pixmap = screen.grabWindow(0)
                if pixmap.isNull() or not pixmap.save(path, "PNG"):
                    raise RuntimeError("屏幕图像保存失败")
                self._screenshot_results[request_id] = f"FILEPATH:{path}"
                self._log_agent(f"[UI Check] 截图已保存: {path}", to_console=True)
            except Exception as exc:
                self._screenshot_results[request_id] = f"截图失败：{type(exc).__name__}: {exc}"
            finally:
                event = self._screenshot_events.get(request_id)
                if event:
                    event.set()
        QTimer.singleShot(delay_ms, capture)

    def _handle_error_from_thread(self, msg):
        """从 agent 线程安全地处理错误（在 GUI 线程执行）"""
        self._on_error(msg)

    def _restore_ui_after_agent(self):
        """从 agent 线程安全地恢复 UI 状态（在 GUI 线程执行）"""
        self._set_busy(False)
        self.statusBar().showMessage("Agent 就绪")

    def _start_session(self):
        if self._session_running:
            return
        self._session_running = True
        self._session_thread = threading.Thread(target=self._session_loop, daemon=True)
        self._session_thread.start()
        self._result_timer = QTimer(self)
        self._result_timer.timeout.connect(self._check_results)
        self._result_timer.start(max(50, int(self.settings.get("timeouts.stream_poll_ms", 200))))

    def _start_agent_mode(self):
        self._send_agent()

    def _stop_session(self):
        self._session_running = False
        if self._session_thread and self._session_thread.is_alive():
            self.task_queue.put(None)
            self._session_thread.join(timeout=5)
        self._session_thread = None
        if hasattr(self, '_result_timer'):
            self._result_timer.stop()

    def _session_loop(self):
        """后台线程主循环：维护 Playwright 浏览器会话，处理聊天和 Agent 请求。"""
        asyncio.set_event_loop(loop)
        self._session_loop_ref = loop
        self._session = None
        try:
            self._session = DeepSeekSession(self.settings)
            loop.run_until_complete(self._session.start(headless=bool(self.settings.get("network.headless", True))))
            self.result_queue.put(("session_ready", None))
        except Exception as e:
            self.result_queue.put(("session_error", str(e)))
            loop.close()
            return

        try:
            while self._session_running:
                try:
                    task = self.task_queue.get(timeout=0.5)
                except queue_mod.Empty:
                    # 检查是否有 agent ask 请求
                    try:
                        request = self._agent_ask_queue.get_nowait()
                        req_id, prompt, file_paths = request[:3]
                        hidden_control = bool(request[3]) if len(request) > 3 else False
                        log.debug("处理 agent ask #%d, hidden=%s", req_id, hidden_control)
                        try:
                            def agent_stream_callback(event_type, payload):
                                if hidden_control:
                                    return
                                self.result_queue.put(("stream", {
                                    "channel": "agent", "request_id": req_id,
                                    "event": event_type, "payload": payload
                                }))

                            html, text, code_blocks = loop.run_until_complete(
                                self._session.ask(prompt, file_paths, stream_callback=agent_stream_callback)
                            )
                            log.info("agent ask #%d 完成", req_id)
                            # 通知 ask_sync 结果已就绪
                            event = self._agent_ask_events.get(req_id)
                            if event:
                                self._agent_ask_results[req_id] = (text, code_blocks)
                                self._agent_ask_thinking[req_id] = self._session.last_thinking
                                self._agent_ask_html[req_id] = html
                                event.set()
                        except Exception as e:
                            import traceback
                            log.error("agent ask #%d 异常: %s", req_id, e)
                            log.debug("详细: %s", traceback.format_exc())
                            event = self._agent_ask_events.get(req_id)
                            if event:
                                self._agent_ask_results[req_id] = (None, None)
                                self._agent_ask_html[req_id] = ""
                                event.set()
                    except queue_mod.Empty:
                        pass
                    continue
                if task is None:
                    break
                if isinstance(task, tuple) and task[0] == "new_chat":
                    try:
                        loop.run_until_complete(self._session.new_chat())
                        self.result_queue.put(("new_chat_done", None))
                    except Exception as e:
                        self.result_queue.put(("error", f"新对话失败: {e}"))
                    continue
                if isinstance(task, tuple) and task[0] == "switch_model":
                    try:
                        model_key = task[1] if len(task) > 1 else self.settings.get("network.model", "pro")
                        loop.run_until_complete(self._session.set_model(model_key))
                        self.result_queue.put(("model_switched", model_key))
                    except Exception as e:
                        self.result_queue.put(("error", f"模型切换失败: {e}"))
                    continue

                if isinstance(task, tuple):
                    prompt = task[0]
                    file_paths = task[1] if len(task) > 1 else None
                else:
                    prompt = task
                    file_paths = None

                if not isinstance(prompt, str):
                    raise TypeError(f"prompt 必须是字符串，但得到 {type(prompt)}")

                try:
                    def chat_stream_callback(event_type, payload):
                        self.result_queue.put(("stream", {
                            "channel": "chat", "event": event_type, "payload": payload
                        }))

                    html, text, code_blocks = loop.run_until_complete(
                        self._session.ask(prompt, file_paths, stream_callback=chat_stream_callback)
                    )
                    self.result_queue.put(("answer", (html, text, code_blocks)))
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    self.result_queue.put(("error", f"ask 失败: {e}"))

        finally:
            if self._session:
                loop.run_until_complete(self._session.close())
            loop.close()

    # ══════════════ 发送逻辑 ══════════════
    def _send(self):
        prompt = self.input.text().strip()
        if not prompt:
            return
        files = list(self._attached_files)
        self.input.clear()
        self._clear_attachments()
        self._set_busy(True)
        self.statusBar().showMessage("正在连接当前模型网站…")
        self._append_history("user", text=prompt, meta="你")
        self._active_chat_stream_id = self._begin_stream_message(prompt)
        self._send_prompt(prompt, files if files else None)

    def _send_prompt(self, prompt, file_paths=None):
        self._current_prompt = prompt
        backend_prompt = self._apply_intent_policy(prompt)
        if self._history_context_pending:
            context = self._history_context_for_backend()
            if context:
                backend_prompt = "[恢复的本地会话上下文]\n" + context + "\n\n[当前问题]\n" + backend_prompt
            self._history_context_pending = False
        if file_paths:
            self.task_queue.put((backend_prompt, file_paths))
        else:
            self.task_queue.put(backend_prompt)

    def _ask_backend(self, prompt, file_paths=None):
        self._send_prompt(prompt, file_paths)

    def _new_stream_id(self, prefix="stream"):
        self._stream_counter += 1
        return f"{prefix}-{self._stream_counter}"

    def _begin_stream_message(self, prompt):
        """立即绘制用户消息和空的 AI 卡片，后续只更新该卡片内容。"""
        self._qa_count += 1
        stream_id = self._new_stream_id("chat")
        prompt_json = json.dumps(prompt, ensure_ascii=False)
        sid_json = json.dumps(stream_id)
        provider_key = self.settings.get("network.provider", "deepseek")
        provider = (self.settings.get("network.providers", {}) or {}).get(provider_key, {}) or {}
        model_key = self.settings.get("network.model", "pro")
        model = (provider.get("models", {}) or {}).get(model_key, {}) or {}
        live_meta_json = json.dumps(
            f"{provider.get('label', provider_key)} · {model.get('label', model_key)} · 实时生成",
            ensure_ascii=False
        )
        js = f"""
            (function() {{
                var container = document.getElementById('content');
                var welcome = document.getElementById('welcome');
                if (!container) return;
                if (welcome) welcome.style.display = 'none';
                var section = document.createElement('section');
                section.className = 'qa-block';
                section.id = {sid_json};
                section.innerHTML = `
                  <div class="message-row user">
                    <div class="avatar user-avatar">你</div>
                    <div class="message-content"><div class="message-meta">你</div>
                      <div class="bubble user-bubble"></div></div>
                  </div>
                  <div class="message-row assistant">
                    <div class="avatar ai-avatar">AI</div>
                    <div class="message-content"><div class="message-meta live-meta"></div>
                      <details class="thinking-panel" open>
                        <summary><span class="thinking-dot"></span><span class="thinking-label">等待思考过程…</span></summary>
                        <div class="thinking-text"></div>
                      </details>
                      <div class="bubble assistant-bubble ds-markdown live-answer streaming"></div>
                    </div>
                  </div>`;
                if(window.renderRichContent) window.renderRichContent(section.querySelector('.user-bubble'),{prompt_json},false); else section.querySelector('.user-bubble').textContent = {prompt_json};
                section.querySelector('.live-meta').textContent = {live_meta_json};
                container.appendChild(section);
                if (window.scrollChatToBottom) window.scrollChatToBottom();
            }})();
        """
        self.page_obj.runJavaScript(js)
        return stream_id

    def _ensure_agent_stream(self, request_id):
        if request_id in self._agent_stream_ids:
            return self._agent_stream_ids[request_id]
        stream_id = self._new_stream_id(f"agent-{request_id}")
        self._agent_stream_ids[request_id] = stream_id
        sid_json = json.dumps(stream_id)
        title_json = json.dumps(f"Agent · 模型调用 #{request_id}", ensure_ascii=False)
        js = f"""
            (function() {{
                var container = document.getElementById('content');
                var welcome = document.getElementById('welcome');
                if (!container) return;
                if (welcome) welcome.style.display = 'none';
                var block = document.createElement('div');
                block.id = {sid_json};
                block.className = 'round-block agent-stream-block';
                block.innerHTML = `
                  <details class="agent-call-panel" open>
                    <summary class="round-title"><span class="agent-title"></span><span class="stream-status">实时</span></summary>
                    <div class="agent-call-body">
                      <details class="thinking-panel" open>
                        <summary><span class="thinking-dot"></span><span class="thinking-label">等待思考过程…</span></summary>
                        <div class="thinking-text"></div>
                      </details>
                      <div class="bubble assistant-bubble ds-markdown live-answer streaming"></div>
                    </div>
                  </details>`;
                block.querySelector('.agent-title').textContent = {title_json};
                container.appendChild(block);
                if (window.scrollChatToBottom) window.scrollChatToBottom();
            }})();
        """
        self.page_obj.runJavaScript(js)
        return stream_id

    def _decorate_rendered_content(self, root_id):
        rid_json = json.dumps(root_id)
        js = f"""
            (function() {{
                var node = document.getElementById({rid_json});
                if (!node) return;
                node.querySelectorAll('pre').forEach(function(pre) {{
                    if (pre.classList.contains('thinking-text') || pre.querySelector('.copy-code')) return;
                    var raw = pre.querySelector('code') ? pre.querySelector('code').innerText : pre.innerText;
                    var btn = document.createElement('button');
                    btn.className = 'copy-code';
                    btn.textContent = '复制';
                    btn.onclick = function() {{
                        navigator.clipboard.writeText(raw).then(function() {{
                            btn.textContent = '已复制';
                            setTimeout(function() {{ btn.textContent = '复制'; }}, 1200);
                        }});
                    }};
                    pre.appendChild(btn);
                }});
                node.querySelectorAll('a').forEach(function(a) {{ a.target='_blank'; a.rel='noopener noreferrer'; }});
                try {{
                    if (window.renderMathInElement) {{
                        renderMathInElement(node, {{
                            delimiters: [
                                {{left:'$$', right:'$$', display:true}},
                                {{left:'\\(', right:'\\)', display:false}},
                                {{left:'$', right:'$', display:false}}
                            ], throwOnError:false
                        }});
                    }} else if (window.MathJax && window.MathJax.typesetPromise) {{
                        MathJax.typesetPromise([node]).catch(function() {{}});
                    }}
                }} catch(e) {{}}
            }})();
        """
        self.page_obj.runJavaScript(js)

    def _update_stream_block(self, root_id, event_type, payload):
        if not root_id:
            return
        payload = payload or {}
        if not self.settings.get("ui.render_raw_html", True):
            payload = dict(payload)
            payload["html"] = ""
        rid_json = json.dumps(root_id)
        if event_type == "thinking":
            text = payload.get("text", "")
            self._last_thinking = text
            text_json = json.dumps(text, ensure_ascii=False)
            js = f"""
                (function() {{
                    var root=document.getElementById({rid_json}); if(!root)return;
                    var panel=root.querySelector('.thinking-panel');
                    var body=root.querySelector('.thinking-text');
                    var label=root.querySelector('.thinking-label');
                    var callPanel=root.querySelector('.agent-call-panel');
                    if (callPanel) callPanel.open=true;
                    if ({text_json}) {{
                        panel.style.display='block'; panel.open=true;
                        body.textContent={text_json}; label.textContent='思考中…';
                        body.scrollTop=body.scrollHeight;
                    }}
                    if (window.scrollChatToBottom) window.scrollChatToBottom();
                }})();
            """
            self.page_obj.runJavaScript(js)
        elif event_type == "answer":
            html = payload.get("html", "")
            text = payload.get("text", "")
            html_json = json.dumps(html, ensure_ascii=False)
            text_json = json.dumps(text, ensure_ascii=False)
            js = f"""
                (function() {{
                    var root=document.getElementById({rid_json}); if(!root)return;
                    var body=root.querySelector('.live-answer'); if(!body)return;
                    var callPanel=root.querySelector('.agent-call-panel');
                    if (callPanel) callPanel.open=true;
                    if (window.renderRichContent) {{
                        if ({html_json}) window.renderRichContent(body,{html_json},true);
                        else window.renderRichContent(body,{text_json},false);
                    }} else if ({html_json}) body.innerHTML={html_json};
                    else body.textContent={text_json};
                    body.classList.add('streaming');
                    if (window.scrollChatToBottom) window.scrollChatToBottom();
                }})();
            """
            self.page_obj.runJavaScript(js)
        elif event_type == "end":
            final_html = payload.get("html", "")
            final_text = payload.get("text", "")
            thinking = payload.get("thinking", "")
            self._last_thinking = thinking
            html_json = json.dumps(final_html, ensure_ascii=False)
            text_json = json.dumps(final_text, ensure_ascii=False)
            thinking_json = json.dumps(thinking, ensure_ascii=False)
            js = f"""
                (function() {{
                    var root=document.getElementById({rid_json}); if(!root)return;
                    var body=root.querySelector('.live-answer');
                    if (body) {{
                        if (window.renderRichContent) {{
                            if ({html_json}) window.renderRichContent(body,{html_json},true);
                            else window.renderRichContent(body,{text_json},false);
                        }} else if ({html_json}) body.innerHTML={html_json}; else body.textContent={text_json};
                        body.classList.remove('streaming');
                    }}
                    var panel=root.querySelector('.thinking-panel');
                    var t=root.querySelector('.thinking-text');
                    var label=root.querySelector('.thinking-label');
                    var dot=root.querySelector('.thinking-dot');
                    if ({thinking_json}) {{
                        panel.style.display='block'; t.textContent={thinking_json}; label.textContent='思考过程';
                        if (window.collapseThinkingAfterFinish !== false) panel.open=false;
                    }} else if(panel) panel.style.display='none';
                    if(dot) dot.style.animation='none';
                    var status=root.querySelector('.stream-status'); if(status) status.textContent='完成';
                    var callPanel=root.querySelector('.agent-call-panel');
                    if(callPanel && window.collapseAgentAfterFinish !== false) callPanel.open=false;
                    if (window.scrollChatToBottom) window.scrollChatToBottom();
                }})();
            """
            self.page_obj.runJavaScript(js)
            self._decorate_rendered_content(root_id)

    def _handle_stream_event(self, data):
        channel = data.get("channel")
        event_type = data.get("event")
        payload = data.get("payload") or {}
        if channel == "chat":
            root_id = self._active_chat_stream_id
            if root_id:
                self._update_stream_block(root_id, event_type, payload)
                if event_type in ("thinking", "answer"):
                    self.statusBar().showMessage("当前模型正在实时生成…")
        elif channel == "agent":
            request_id = data.get("request_id")
            root_id = self._ensure_agent_stream(request_id)
            self._update_stream_block(root_id, event_type, payload)
            if event_type == "end":
                self._last_completed_agent_stream_id = root_id

    def _finalize_active_chat_stream(self, html, text):
        root_id = self._active_chat_stream_id
        if not root_id:
            return False
        self._update_stream_block(root_id, "end", {
            "html": html, "text": text, "thinking": self._last_thinking
        })
        self._active_chat_stream_id = None
        self._set_busy(False)
        self.statusBar().showMessage(f"回答 {self._qa_count} 已完成")
        return True

    def get_last_thinking(self):
        """返回最近一次模型调用捕获到的思考文本。"""
        return self._last_thinking

    def _handle_answer(self, html, text, code_blocks):
        if self._event_loop is not None:
            self._text_result = (text, code_blocks)
            self._set_busy(False)
            self._event_loop.quit()
            return
        if self._waiting_text:
            self._text_result = (text, code_blocks)
            self._set_busy(False)
            self._answer_event.set()
            return

        log.debug("AI 纯文本回答:\n%s", text[:2000] if text else "(空)")
        if not self.settings.get("ui.render_raw_html", True):
            html = ""
        self._append_history("assistant", text=text, html=html or "", meta="AI · 最终回答", thinking=self._last_thinking)
        if not self._finalize_active_chat_stream(html, text):
            self._render_answer(html or text, content_is_html=bool(html))

    def _render_answer(self, content, content_is_html=True, meta="AI", include_prompt=True):
        """统一正式回答与模型调用的富文本渲染路径。Agent 底层仍返回纯文本。"""
        try:
            self._set_busy(False)
        except Exception:
            pass
        self._qa_count += 1
        root_id = self._new_stream_id("final")
        root_json = json.dumps(root_id)
        prompt_json = json.dumps(self._current_prompt, ensure_ascii=False)
        content_json = json.dumps(content or "", ensure_ascii=False)
        meta_json = json.dumps(meta, ensure_ascii=False)
        html_flag = "true" if content_is_html else "false"
        include_prompt_js = "true" if include_prompt else "false"
        js = f"""
            (function() {{
                var container=document.getElementById('content');
                var welcome=document.getElementById('welcome');
                if(!container)return;
                if(welcome)welcome.style.display='none';
                var section=document.createElement('section');
                section.className='qa-block'; section.id={root_json};
                if({include_prompt_js}) {{
                    var user=document.createElement('div'); user.className='message-row user';
                    user.innerHTML='<div class="avatar user-avatar">你</div><div class="message-content"><div class="message-meta">你</div><div class="bubble user-bubble user-question"></div></div>';
                    var q=user.querySelector('.user-question'); if(window.renderRichContent)window.renderRichContent(q,{prompt_json},false);else q.textContent={prompt_json};
                    section.appendChild(user);
                }}
                var assistant=document.createElement('div'); assistant.className='message-row assistant';
                assistant.innerHTML='<div class="avatar ai-avatar">AI</div><div class="message-content"><div class="message-meta answer-meta"></div><article class="bubble assistant-bubble ds-markdown final-answer final-html-card"></article></div>';
                assistant.querySelector('.answer-meta').textContent={meta_json}; section.appendChild(assistant); container.appendChild(section);
                var answer=section.querySelector('.final-answer');
                if(window.renderRichContent) window.renderRichContent(answer,{content_json},{html_flag});
                else if({html_flag}) answer.innerHTML={content_json};
                else answer.innerHTML=window.basicMarkdownToHtml ? window.basicMarkdownToHtml({content_json}) : {content_json};
                if(window.scrollChatToBottom) window.scrollChatToBottom();
            }})();
        """
        self.page_obj.runJavaScript(js)
        QTimer.singleShot(80, lambda rid=root_id: self._decorate_rendered_content(rid))
        self.statusBar().showMessage(f"回答 {self._qa_count} 已完成")

    def _render_bash_block(self, cmd, output):
        self.bashRenderSignal.emit(f"CMD:{cmd}\nOUT:{output[:5000]}")

    def _render_bash_block_ui(self, payload):
        prefix = "CMD:"
        suffix = "\nOUT:"
        idx = payload.find(suffix)
        if idx == -1:
            return
        cmd = payload[len(prefix):idx]
        output = payload[idx + len(suffix):]
        cmd_json = json.dumps(cmd, ensure_ascii=False)
        out_json = json.dumps(output[:5000], ensure_ascii=False)
        js = f"""
                (function() {{
                    var container = document.getElementById('content');
                    var welcome = document.getElementById('welcome');
                    if (!container) return;
                    if (welcome) welcome.style.display = 'none';
                    var block = document.createElement('div');
                    block.className = 'terminal-block';
                    var head = document.createElement('div');
                    head.className = 'terminal-head';
                    head.textContent = 'Agent · Terminal';
                    var command = document.createElement('div');
                    command.className = 'terminal-command';
                    command.textContent = '$ ' + {cmd_json};
                    var result = document.createElement('div');
                    result.className = 'terminal-output';
                    result.textContent = {out_json};
                    block.appendChild(head);
                    block.appendChild(command);
                    block.appendChild(result);
                    container.appendChild(block);
                    if (window.scrollChatToBottom) window.scrollChatToBottom();
                }})();
                """
        self.page_obj.runJavaScript(js)

    def _check_results(self):
        if self._checking_results:
            return
        self._checking_results = True
        self._heartbeat_counter += 1
        try:
            # 心跳日志（每 200 次 = ~40秒输出一次，避免刷屏）
            if self._heartbeat_counter % 200 == 0:
                log.debug("_check_results #%d", self._heartbeat_counter)

            # 刷新 UI 以防事件队列积压
            QApplication.processEvents()

            # 处理授权请求（GUI 线程）
            self._auth_manager.process_next()

            # 更新 Agent 状态栏（每 200ms 刷新，timeout=0 表示无超时）
            if self._agent_status:
                self.statusBar().showMessage(self._agent_status, 0)

            # 处理回答结果
            try:
                while True:
                    typ, data = self.result_queue.get_nowait()
                    if typ == "answer":
                        html, text, code_blocks = data
                        self._handle_answer(html, text, code_blocks)
                    elif typ == "stream":
                        self._handle_stream_event(data)
                    elif typ == "error":
                        self._on_error(data)
                    elif typ == "session_error":
                        self._on_session_error(data)
                    elif typ == "session_ready":
                        self._refresh_model_identity()
                        self.statusBar().showMessage("会话已就绪，可以开始对话")
                    elif typ == "model_switched":
                        self.statusBar().showMessage(f"模型模式已应用：{data}")
                    elif typ == "new_chat_done":
                        pass
                    elif typ == "agent_answer":
                        self._handle_agent_answer_from_thread(data or "")
            except queue_mod.Empty:
                pass
        finally:
            self._checking_results = False

    def ask(self, prompt, mode='ui', file_paths=None):
        if mode == 'ui':
            if file_paths:
                if isinstance(file_paths, str):
                    file_paths = [file_paths]
                self._attached_files = list(file_paths)
                self._update_attach_ui()
            self.input.setText(prompt)
            self._send()
            return None
        elif mode in ('text', 'full'):
            # --- 通过共享 queue + Event 调用；流式事件仍会推送到 UI ---
            if not hasattr(self, '_agent_ask_queue'):
                raise RuntimeError("会话未初始化，无法执行 ask")
            with self._ask_counter_lock:
                self._agent_ask_counter += 1
                req_id = self._agent_ask_counter
            event = threading.Event()
            self._agent_ask_events[req_id] = event
            self._agent_ask_queue.put((req_id, prompt, file_paths))

            request_timeout = int(self.settings.get("timeouts.agent_request_seconds", 600))
            if not event.wait(timeout=request_timeout):
                self._agent_ask_events.pop(req_id, None)
                raise TimeoutError(f"ask 超时（{request_timeout}秒）")

            result = self._agent_ask_results.pop(req_id, (None, None))
            thinking = self._agent_ask_thinking.pop(req_id, "")
            self._last_thinking = thinking
            self._agent_ask_events.pop(req_id, None)
            if mode == 'full':
                return {"thinking": thinking, "text": result[0], "code_blocks": result[1]}
            return result
        else:
            raise ValueError("mode 必须是 'ui'、'text' 或 'full'")

    def _set_busy(self, busy):
        self.btn_send.setEnabled(not busy)
        self.input.setEnabled(not busy)
        if self.provider_combo is not None:
            self.provider_combo.setEnabled(not busy)
        if self.model_combo is not None:
            self.model_combo.setEnabled(not busy)
        if hasattr(self, "history_list"):
            self.history_list.setEnabled(not busy)
        self.progress.setVisible(busy)
        # 切换发送按钮和暂停按钮的显示状态
        if hasattr(self, 'btn_pause'):
            self.btn_pause.setVisible(busy)
        if hasattr(self, 'act_pause'):
            self.act_pause.setVisible(busy)
        if busy:
            self._agent_round_current = 0

    def _on_agent_progress(self, current, maximum):
        self._agent_round_current = current
        self._agent_round_max = maximum
        if maximum > 0 and current <= maximum:
            self.progress.setRange(0, maximum)
            self.progress.setValue(current)
            self.progress.setFormat(f"Agent: {current}/{maximum}")
        else:
            self.progress.setRange(0, 0)
            self.progress.setFormat("")

    def _on_pause(self):
        """暂停当前 AI 生成或 Agent 执行。"""
        log.info("用户点击暂停")
        # 1. 取消 Agent（如果有）
        if self._agent_engine:
            self._agent_engine.cancel()
        # 2. 取消 DeepSeekSession 正在进行的 ask()
        if hasattr(self, '_session_loop_ref'):
            loop = getattr(self, '_session_loop_ref', None)
            if loop and hasattr(self, '_session') and self._session:
                try:
                    loop.call_soon_threadsafe(self._session.cancel)
                except Exception:
                    pass
        # 3. 停止超时定时器
        if hasattr(self, '_agent_timeout_timer') and self._agent_timeout_timer:
            try:
                self._agent_timeout_timer.stop()
            except Exception:
                pass
        # 4. 清除流式事件队列，防止暂停后仍渲染内容
        try:
            while True:
                self.result_queue.get_nowait()
        except queue_mod.Empty:
            pass
        # 5. 恢复 UI 状态：隐藏暂停按钮，显示发送按钮
        self._set_busy(False)
        self.statusBar().showMessage("⏸ 已暂停")

    def _on_error(self, msg):
        if self._active_chat_stream_id:
            rid = json.dumps(self._active_chat_stream_id)
            msg_json = json.dumps(str(msg), ensure_ascii=False)
            self.page_obj.runJavaScript(f"""
                (function(){{var r=document.getElementById({rid});if(!r)return;
                var b=r.querySelector('.live-answer');if(b){{b.textContent='生成失败：'+{msg_json};b.classList.remove('streaming');}}}})();
            """)
            self._active_chat_stream_id = None
        self._set_busy(False)
        self.statusBar().showMessage(f"错误: {msg}")
        if "未登录" in msg or "登录" in msg:
            self.statusBar().showMessage("请先点击「登录」按钮完成登录")

    def _on_session_error(self, msg):
        self._set_busy(False)
        self.statusBar().showMessage(f"会话启动失败: {msg}")
        self._session_running = False
        QMessageBox.warning(self, "会话错误", f"无法启动当前模型网站会话：{msg}\n\n请先点击「登录」按钮登录后重试。")

    def _do_login(self):
        self.statusBar().showMessage("正在打开浏览器进行登录…")

        def login_thread():
            try:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                loop.run_until_complete(self._login_async())
                loop.close()
                self.statusBar().showMessage("✅ 登录成功！正在重启会话…")
                QTimer.singleShot(0, self._restart_session_after_login)
            except Exception as e:
                self.statusBar().showMessage(f"登录失败: {e}")

        threading.Thread(target=login_thread, daemon=True).start()

    async def _login_async(self):
        adapter = DeepSeekSession(self.settings)
        provider_label = adapter.provider.get("label", adapter.provider_key)
        async with async_playwright() as p:
            ctx = await p.chromium.launch_persistent_context(
                user_data_dir=adapter._profile_dir(),
                headless=False,
                args=["--disable-blink-features=AutomationControlled"],
            )
            pages = ctx.pages
            page = pages[0] if pages else await ctx.new_page()
            await page.goto(
                adapter._provider_url(),
                timeout=int(self.settings.get("timeouts.page_navigation_ms", 60000))
            )
            selectors = adapter.provider.get("input_selectors", ["textarea"]) or ["textarea"]
            logged_in = False
            for _ in range(600):
                await asyncio.sleep(0.5)
                for selector in selectors:
                    try:
                        item = page.locator(selector).first
                        if await item.count() > 0 and await item.is_visible():
                            logged_in = True
                            break
                    except Exception:
                        continue
                if logged_in:
                    break
            if not logged_in:
                await ctx.close()
                raise RuntimeError(f"{provider_label} 登录超时或输入框选择器失效")
            await asyncio.sleep(1)
            await ctx.close()

    def _restart_session_after_login(self):
        self._stop_session()
        while not self.task_queue.empty():
            try:
                self.task_queue.get_nowait()
            except queue_mod.Empty:
                break
        self._start_session()

    def _copy_text(self):
        self.page_obj.runJavaScript(
            "document.getElementById('content').innerText",
            lambda text: (
                QApplication.clipboard().setText(text or ""),
                self.statusBar().showMessage("已复制纯文本到剪贴板"),
            )
        )

    def _clear(self):
        self.page_obj.runJavaScript(
            "var c=document.getElementById('content'); if(c)c.innerHTML='';"
            "var w=document.getElementById('welcome'); if(w)w.style.display='flex';"
        )
        self._qa_count = 0
        self._active_chat_stream_id = None
        self._agent_stream_ids.clear()
        self._last_completed_agent_stream_id = None
        self._last_thinking = ""
        self._active_todo_id = None
        if self._agent_engine is not None:
            self._agent_engine.reset_dialog_state()
        self._history_context_pending = False
        self._current_history_id = self.history_store.create_session(self._history_model_key())
        self._refresh_history_sidebar()
        self.task_queue.put(("new_chat",))
        self.statusBar().showMessage("已开启新对话")


def _esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def ask_deepseek(prompt, mode='ui', window=None, file_paths=None):
    global _hidden_window

    if window is not None:
        return window.ask(prompt, mode, file_paths)

    app = QApplication.instance()
    if app is not None:
        for widget in app.topLevelWidgets():
            if isinstance(widget, MainWindow):
                win = widget
                if mode == 'ui' and not win.isVisible():
                    win.show()
                return win.ask(prompt, mode, file_paths)

    if app is None:
        app = QApplication(sys.argv if sys.argv else [''])
        app.setApplicationName("多模型 AI Agent 工作台")

    if _hidden_window is None:
        _hidden_window = MainWindow(visible=False)

    if mode == 'ui':
        _hidden_window.show()
        _hidden_window.raise_()
        _hidden_window.ask(prompt, mode='ui')
        return None
    else:
        return _hidden_window.ask(prompt, mode='text', file_paths=file_paths)


def main():
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    app.setApplicationName("多模型 AI Agent 工作台")
    app.setStyle("Fusion")
    app.setFont(QFont("微软雅黑", 10))
    app.setStyleSheet("""
        QToolTip { padding:5px; }
        QMenu { padding:5px; }
        QMenu::item { padding:6px 20px; border-radius:6px; }
    """)

    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()