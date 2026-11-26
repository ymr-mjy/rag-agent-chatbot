"""FastAPI 服务入口。"""

from fastapi import FastAPI

from api.router_chat import chat_router


app = FastAPI(
    title="扫地机器人 RAG Agent",
    description="支持纯 RAG 与 ReAct Agent 两种问答模式的智能客服服务。",
    version="1.0.0",
)
app.include_router(chat_router, prefix="/chat", tags=["问答接口"])


@app.get("/", tags=["系统"])
def health_check() -> dict[str, str]:
    """返回服务状态和接口文档地址。"""
    return {"message": "服务已启动", "docs": "/docs"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
