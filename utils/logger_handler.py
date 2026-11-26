"""项目统一日志配置。"""

import logging
import os
from datetime import datetime

from utils.path_tool import get_abs_path


LOG_ROOT = get_abs_path("logs")
os.makedirs(LOG_ROOT, exist_ok=True)

LOG_FORMAT = (
    "%(asctime)s - %(name)s - %(levelname)s - "
    "%(filename)s:%(lineno)d - %(message)s"
)


def get_logger(
    name: str = "agent",
    console_level: int = logging.INFO,
    file_level: int = logging.DEBUG,
    log_file: str | None = None,
) -> logging.Logger:
    """创建同时输出到控制台和文件的日志记录器。"""
    current_logger = logging.getLogger(name)
    current_logger.setLevel(logging.DEBUG)
    if current_logger.handlers:
        return current_logger

    formatter = logging.Formatter(LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")

    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_level)
    console_handler.setFormatter(formatter)
    current_logger.addHandler(console_handler)

    if log_file is None:
        date_suffix = datetime.now().strftime("%Y%m%d")
        log_file = os.path.join(LOG_ROOT, f"{name}_{date_suffix}.log")

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(file_level)
    file_handler.setFormatter(formatter)
    current_logger.addHandler(file_handler)
    return current_logger


logger = get_logger()
