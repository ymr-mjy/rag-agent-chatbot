"""多轮追问的检索查询改写。"""

from functools import lru_cache

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from model.factory import chat_model
from utils.config_handler import rag_config
from utils.logger_handler import logger
from utils.prompt_loader import load_query_rewrite_prompt


_FOLLOW_UP_MARKERS = (
    "它",
    "这个",
    "那个",
    "这类",
    "那类",
    "这款",
    "那款",
    "刚才",
    "上面",
    "上述",
    "前面",
    "还有",
    "另外",
    "同样",
    "然后呢",
    "还有呢",
    "那呢",
    "怎么样",
    "多久",
    "多大",
    "多少钱",
)


def _last_user_question(history: list[dict[str, str]] | None) -> str:
    """返回历史中最近一条用户问题。"""
    for item in reversed(history or []):
        content = str(item.get("content", "")).strip()
        if item.get("role") == "user" and content:
            return content
    return ""


def is_follow_up_question(
    question: str,
    history: list[dict[str, str]] | None,
) -> bool:
    """根据指代词和历史判断当前问题是否为追问。"""
    current = question.strip()
    if not current or not _last_user_question(history):
        return False
    if any(marker in current for marker in _FOLLOW_UP_MARKERS):
        return True
    return len(current) <= 12


def _format_history(history: list[dict[str, str]] | None) -> str:
    """把最近消息整理成查询改写提示词需要的文本。"""
    max_messages = int(rag_config.get("query_rewrite_history_messages", 6))
    lines: list[str] = []
    for item in (history or [])[-max_messages:]:
        role = item.get("role")
        content = str(item.get("content", "")).strip()
        if role in {"user", "assistant"} and content:
            label = "用户" if role == "user" else "助手"
            lines.append(f"{label}：{content[:500]}")
    return "\n".join(lines) or "无"


@lru_cache(maxsize=1)
def _get_rewrite_chain():
    """构建并缓存查询改写链。"""
    prompt = PromptTemplate.from_template(load_query_rewrite_prompt())
    return prompt | chat_model | StrOutputParser()


def _clean_rewrite(text: str) -> str:
    """清理模型输出中的引号、前缀和多余空白。"""
    if not isinstance(text, str):
        return ""
    cleaned = text.strip().strip("\"'“”‘’`")
    for prefix in ("检索查询：", "检索词：", "查询：", "问题："):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):].strip()
    cleaned = " ".join(cleaned.split())
    return cleaned if 0 < len(cleaned) <= 120 else ""


def build_retrieval_query(
    question: str,
    history: list[dict[str, str]] | None,
) -> str:
    """生成独立检索问题；模型失败时使用确定性的上下文拼接结果。"""
    question = question.strip()
    if (
        not rag_config.get("enable_query_rewrite", True)
        or not is_follow_up_question(question, history)
    ):
        return question

    try:
        rewritten = _clean_rewrite(
            _get_rewrite_chain().invoke(
                {
                    "history": _format_history(history),
                    "question": question,
                }
            )
        )
        if rewritten:
            logger.info("追问已改写：%r -> %r", question, rewritten)
            return rewritten
    except Exception:
        logger.warning("查询改写模型调用失败，使用回退查询", exc_info=True)

    previous = _last_user_question(history)
    return f"上一轮问题：{previous}\n当前追问：{question}"
