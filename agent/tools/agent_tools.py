"""Agent 可调用的知识检索与示例业务工具。"""

import csv
import random
import threading
from datetime import datetime
from pathlib import Path

from langchain_core.tools import tool

from rag.rag_service import get_rag_service
from utils.config_handler import agent_config
from utils.logger_handler import logger
from utils.path_tool import get_abs_path


_external_data: dict[str, dict[str, dict[str, str]]] = {}
_external_data_lock = threading.Lock()
_DEMO_USER_IDS = ("1001", "1002", "1003", "1004", "1005", "1006", "1007", "1008")


@tool(
    description=(
        "从知识库检索扫地机器人资料。入参为纯文本检索词，"
        "返回带引用编号的专业资料总结。"
    ),
    response_format="content_and_artifact",
)
def rag_summarize(query: str) -> tuple[str, dict]:
    """返回模型可读的回答文本和程序可读的引用元数据。"""
    answer, references = get_rag_service().rag_summarize(query)
    return answer, {
        "references": references,
        "search_query": query,
    }


@tool(description="获取指定城市的演示天气信息。")
def get_weather(city: str) -> str:
    """返回固定演示天气，便于展示 Agent 工具调用流程。"""
    return (
        f"城市{city}天气为晴天，气温26摄氏度，空气湿度50%，"
        "南风1级，AQI21，最近六小时降雨概率极低"
    )


@tool(description="获取用户所在城市的演示名称。")
def get_user_location() -> str:
    """从演示城市中返回一个城市名称。"""
    return random.choice(["深圳", "合肥", "杭州"])


@tool(description="获取演示用户 ID。")
def get_user_id() -> str:
    """从演示用户列表中返回一个 ID。"""
    return random.choice(_DEMO_USER_IDS)


@tool(description="获取当前月份，格式为 YYYY-MM。")
def get_current_month() -> str:
    """返回系统当前月份。"""
    return datetime.now().strftime("%Y-%m")


def _load_external_data() -> None:
    """把用户使用记录 CSV 一次性加载到进程内缓存。"""
    if _external_data:
        return

    with _external_data_lock:
        if _external_data:
            return

        data_path = Path(get_abs_path(agent_config["external_data_path"]))
        if not data_path.is_file():
            raise FileNotFoundError(f"外部数据文件不存在：{data_path}")

        with data_path.open("r", encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                user_id = (row.get("user_id") or "").strip()
                month = (row.get("month") or "").strip()
                if not user_id or not month:
                    continue

                _external_data.setdefault(user_id, {})[month] = {
                    "特征": (row.get("feature") or "").strip(),
                    "效率": (row.get("efficiency") or "").strip(),
                    "耗材": (row.get("consumables") or "").strip(),
                    "对比": (row.get("comparsion") or "").strip(),
                }

        logger.info("已加载 %s 个用户的演示使用记录", len(_external_data))


def _format_multiline(text: str) -> str:
    """把 CSV 中表示换行的字面量转换为真实换行。"""
    return (text or "").replace("\\n", "\n")


@tool(description="获取指定用户和月份的使用记录，未找到时返回空字符串。")
def fetch_external_data(user_id: str, month: str) -> str:
    """返回格式化的用户使用记录。"""
    _load_external_data()
    record = _external_data.get(user_id, {}).get(month)
    if not record:
        logger.warning("未找到用户 %s 在 %s 的使用记录", user_id, month)
        return ""

    lines = [
        f"用户ID：{user_id}",
        f"统计月份：{month}",
        f"使用环境：{record['特征']}",
        f"清洁效率：{_format_multiline(record['效率'])}",
        f"耗材状态：{_format_multiline(record['耗材'])}",
        f"使用对比：{_format_multiline(record['对比'])}",
    ]
    return "\n".join(lines)


@tool(description="将当前 Agent 运行切换为个人使用报告模式。")
def fill_context_for_report() -> str:
    """返回标记文本；报告状态由 monitor_tool 中间件写入。"""
    return "报告模式标记工具已调用"
