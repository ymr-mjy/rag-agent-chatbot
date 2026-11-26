"""Agent 工具监控、模型调用日志与提示词切换。"""

from collections.abc import Callable

from langchain.agents import AgentState
from langchain.agents.middleware import (
    ModelRequest,
    before_model,
    dynamic_prompt,
    wrap_tool_call,
)
from langchain_core.messages import ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest

from utils.logger_handler import logger
from utils.prompt_loader import load_report_prompt, load_system_prompt


@wrap_tool_call
def monitor_tool(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage],
) -> ToolMessage:
    """记录工具调用，并在报告工具执行后设置运行时标记。"""
    tool_name = request.tool_call.get("name", "unknown")
    logger.info("执行工具：%s，入参：%s", tool_name, request.tool_call.get("args"))

    try:
        result = handler(request)
    except Exception:
        logger.exception("工具 %s 调用失败", tool_name)
        raise

    if tool_name == "fill_context_for_report":
        try:
            request.runtime.context["report"] = True
            logger.info("报告模式已启用")
        except (AttributeError, KeyError, TypeError):
            logger.warning("无法写入报告模式标记")

    logger.info("工具 %s 调用成功", tool_name)
    return result


@before_model
def log_before_model(state: AgentState) -> None:
    """在模型调用前记录消息数量和最后一条消息摘要。"""
    messages = state.get("messages", [])
    logger.info("即将调用模型，消息数量：%s", len(messages))
    if messages:
        last_message = messages[-1]
        content = (
            last_message.content
            if isinstance(last_message.content, str)
            else str(last_message.content)
        )
        logger.debug("%s | %s", type(last_message).__name__, content.strip()[:200])


@dynamic_prompt
def report_prompt_switch(request: ModelRequest) -> str:
    """根据运行时标记选择报告提示词或常规系统提示词。"""
    is_report = bool((request.runtime.context or {}).get("report", False))
    return load_report_prompt() if is_report else load_system_prompt()
