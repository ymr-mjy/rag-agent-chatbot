"""API 请求与响应数据结构。"""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """一次问答请求。"""

    question: str = Field(min_length=1, max_length=2_000, description="用户问题")
    session_id: str = Field(
        default="default",
        min_length=1,
        max_length=128,
        description="用于区分不同会话的标识",
    )
    top_k: int = Field(default=4, ge=1, le=20, description="返回的参考片段数量")
    use_agent: bool = Field(default=False, description="是否启用工具调用 Agent")


class ChatResponse(BaseModel):
    """一次问答响应。"""

    answer: str
    reference_docs: list[str] = Field(
        default_factory=list,
        description="与回答引用编号对应的参考片段",
    )
    session_id: str = "default"
