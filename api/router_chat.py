"""问答接口与会话历史管理。"""

import threading
from collections import defaultdict, deque

from fastapi import APIRouter, HTTPException

from agent.react_agent import get_react_agent
from api.schemas import ChatRequest, ChatResponse
from rag.query_rewriter import build_retrieval_query
from rag.rag_service import get_rag_service
from utils.logger_handler import logger


chat_router = APIRouter()
MAX_SESSION_MESSAGES = 10

# 会话历史保存在当前进程内，服务重启后会清空。
_session_history: dict[str, deque[dict[str, str]]] = defaultdict(
    lambda: deque(maxlen=MAX_SESSION_MESSAGES)
)
_history_lock = threading.Lock()


def _get_history(session_id: str) -> list[dict[str, str]]:
    """复制当前会话历史，避免请求处理期间被其他线程修改。"""
    with _history_lock:
        return list(_session_history[session_id])


def _save_history(session_id: str, question: str, answer: str) -> None:
    """在会话历史中追加一轮用户问题与助手回答。"""
    with _history_lock:
        history = _session_history[session_id]
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer})


@chat_router.post("/ask", response_model=ChatResponse)
def chat_ask(request: ChatRequest) -> ChatResponse:
    """执行纯 RAG 或 Agent 问答，并保存本轮会话。"""
    history = _get_history(request.session_id)

    try:
        if request.use_agent:
            result = get_react_agent().execute_with_references(
                request.question,
                history,
            )
            answer = result.answer
            reference_docs = list(result.reference_docs)
        else:
            search_query = build_retrieval_query(request.question, history)
            answer, reference_docs = get_rag_service().rag_summarize(
                request.question,
                k=request.top_k,
                search_query=search_query,
            )
    except Exception:
        logger.exception(
            "问答处理失败 session=%s question=%r",
            request.session_id,
            request.question,
        )
        raise HTTPException(status_code=500, detail="服务处理失败，请稍后重试。")

    _save_history(request.session_id, request.question, answer)
    return ChatResponse(
        answer=answer,
        reference_docs=reference_docs,
        session_id=request.session_id,
    )
