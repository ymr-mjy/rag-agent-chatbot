"""向量检索与模型总结服务。"""

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from model.factory import chat_model
from rag.reranker import rerank_documents
from rag.vector_store import get_vector_store_service
from utils.config_handler import chroma_config
from utils.logger_handler import logger
from utils.prompt_loader import load_rag_prompt


class RagSummarizeService:
    """完成文档检索、上下文组织和答案生成。"""

    def __init__(self) -> None:
        self.vector_service = get_vector_store_service()
        self.chain = (
            PromptTemplate(template=load_rag_prompt())
            | chat_model
            | StrOutputParser()
        )

    def retrieve_docs(
        self,
        query: str,
        k: int | None = None,
    ) -> list[Document]:
        """检索相关文档片段，并按配置决定是否执行重排。"""
        target_k = k or chroma_config["k"]
        if chroma_config.get("enable_rerank", False):
            candidates = self.vector_service.get_retriever(
                chroma_config.get("fetch_k", target_k)
            ).invoke(query)
            documents = rerank_documents(query, candidates, target_k)
        else:
            documents = self.vector_service.get_retriever(target_k).invoke(query)

        logger.info("检索查询 %r 返回 %s 条片段", query, len(documents))
        return documents

    @staticmethod
    def _format_context(documents: list[Document]) -> str:
        """把文档片段组织为带来源和编号的模型上下文。"""
        blocks: list[str] = []
        for index, document in enumerate(documents, start=1):
            text = document.page_content.strip()
            if not text:
                continue
            source = document.metadata.get("source", "未知来源")
            blocks.append(f"【参考资料{index}｜来源：{source}】\n{text}")
        return "\n\n".join(blocks)

    def rag_summarize(
        self,
        query: str,
        k: int | None = None,
        search_query: str | None = None,
    ) -> tuple[str, list[str]]:
        """根据检索结果生成回答，并返回稳定的引用列表。"""
        documents = self.retrieve_docs(search_query or query, k)
        if not documents:
            logger.warning("未检索到资料，query=%r", query)
            return "抱歉，知识库中没有检索到相关资料，请换个说法再试。", []

        answer = self.chain.invoke(
            {
                "input": query,
                "context": self._format_context(documents),
            }
        )
        references = [
            f"[{index}] {document.metadata.get('source', '未知来源')}："
            f"{document.page_content.strip()[:200]}"
            for index, document in enumerate(documents, start=1)
        ]
        return answer, references


_rag_service: RagSummarizeService | None = None


def get_rag_service() -> RagSummarizeService:
    """返回进程内复用的 RAG 服务实例。"""
    global _rag_service
    if _rag_service is None:
        _rag_service = RagSummarizeService()
    return _rag_service


if __name__ == "__main__":
    service = get_rag_service()
    result, sources = service.rag_summarize("小户型适合哪种扫地机器人？")
    print(result)
    for source in sources:
        print(source)
