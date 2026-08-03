import logging
import os
import sys
from logging import Logger
from typing import Optional

# ---------- 1. 全局常量 ----------
_FORMAT = "%(asctime)s %(levelname)-8s [%(name)s:%(lineno)d] %(message)s"
_DATE_FORMAT = "%m-%d %H:%M:%S"
_ENV_VAR = "FRAMEWORK_LOG_LEVEL"  # 支持环境变量控制日志级别，方便调试不改代码

# 颜色码，终端输出更醒目（推理框架跑起来日志量大，颜色能救命）
_COLORS = {
    "DEBUG": "\033[36m",     # 青色
    "INFO": "\033[32m",      # 绿色
    "WARNING": "\033[33m",   # 黄色
    "ERROR": "\033[31m",     # 红色
    "CRITICAL": "\033[41m",  # 红底
}
_RESET = "\033[0m"


class ColorFormatter(logging.Formatter):
    def format(self, record):
        color = _COLORS.get(record.levelname, "")
        message = super().format(record)
        # 只在终端输出时上色，写文件时不要 ANSI 码污染日志
        if sys.stderr.isatty():
            return f"{color}{message}{_RESET}"
        return message


# ---------- 2. Logger 工厂 ----------
_ROOT_NAME = "framework"
_configured = False


def _configure_root_logger():
    global _configured
    if _configured:
        return
    root = logging.getLogger(_ROOT_NAME)
    level_name = os.environ.get(_ENV_VAR, "DEBUG").upper()
    root.setLevel(getattr(logging, level_name, logging.DEBUG))
    root.propagate = False  # 防止和 root logger 重复打印

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(ColorFormatter(_FORMAT, datefmt=_DATE_FORMAT))
    root.addHandler(handler)

    # 可选：同时写文件（不带颜色码），用于事后分析
    log_file = os.environ.get("FRAMEWORK_LOG_FILE")
    if log_file:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATE_FORMAT))
        root.addHandler(file_handler)

    _configured = True


def init_logger(name: str) -> Logger:
    """
    每个模块用 init_logger(__name__) 拿自己的 logger，
    但都挂在同一个 root 下，统一由环境变量控制级别。
    """
    _configure_root_logger()
    if not name.startswith(_ROOT_NAME):
        name = f"{_ROOT_NAME}.{name}"
    return logging.getLogger(name)