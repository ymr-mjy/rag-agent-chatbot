"""通义千问对话模型与 Embedding 模型的创建入口。"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from utils.config_handler import rag_config
from utils.logger_handler import logger


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env", override=False)

DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "").strip()
if not DASHSCOPE_API_KEY:
    logger.warning(
        "未配置 DASHSCOPE_API_KEY，模型请求将无法正常工作。"
        "请在 .env 或系统环境变量中配置该值。"
    )


def create_chat_model() -> BaseChatModel:
    """创建支持流式输出的对话模型。"""
    kwargs = {
        "model": rag_config["chat_model_name"],
        "streaming": True,
    }
    if DASHSCOPE_API_KEY:
        kwargs["api_key"] = DASHSCOPE_API_KEY
    return ChatTongyi(**kwargs)


def create_embedding_model() -> Embeddings:
    """创建文档与查询共用的文本向量模型。"""
    kwargs = {"model": rag_config["embedding_model_name"]}
    if DASHSCOPE_API_KEY:
        kwargs["dashscope_api_key"] = DASHSCOPE_API_KEY
    return DashScopeEmbeddings(**kwargs)


chat_model = create_chat_model()
embed_model = create_embedding_model()
