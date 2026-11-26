"""提示词模板加载与缓存。"""

from functools import lru_cache

from utils.config_handler import prompts_config
from utils.logger_handler import logger
from utils.path_tool import get_abs_path


def _read_prompt(config_key: str) -> str:
    """按配置键读取提示词文件。"""
    try:
        relative_path = prompts_config[config_key]
    except KeyError as exc:
        logger.error("提示词配置缺少字段：%s", config_key)
        raise ValueError(f"提示词配置缺少字段：{config_key}") from exc

    try:
        with open(get_abs_path(relative_path), "r", encoding="utf-8") as file:
            return file.read()
    except OSError as exc:
        logger.exception("读取提示词失败：%s", relative_path)
        raise RuntimeError(f"读取提示词失败：{relative_path}") from exc


@lru_cache(maxsize=1)
def load_system_prompt() -> str:
    """加载 Agent 系统提示词。"""
    return _read_prompt("main_prompt_path")


@lru_cache(maxsize=1)
def load_rag_prompt() -> str:
    """加载 RAG 总结提示词。"""
    return _read_prompt("rag_summarize")


@lru_cache(maxsize=1)
def load_report_prompt() -> str:
    """加载报告生成提示词。"""
    return _read_prompt("report_prompt_path")


@lru_cache(maxsize=1)
def load_query_rewrite_prompt() -> str:
    """加载检索查询改写提示词。"""
    return _read_prompt("query_rewrite")


def reload_prompts() -> None:
    """清空提示词缓存，使修改后的模板在下次调用时生效。"""
    load_system_prompt.cache_clear()
    load_rag_prompt.cache_clear()
    load_report_prompt.cache_clear()
    load_query_rewrite_prompt.cache_clear()
