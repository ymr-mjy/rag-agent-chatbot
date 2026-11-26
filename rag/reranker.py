"""可选的文档重排模块。"""

from functools import lru_cache

from utils.config_handler import chroma_config
from utils.logger_handler import logger


@lru_cache(maxsize=None)
def _get_reranker(model_name: str):
    """延迟加载并缓存重排模型。"""
    from FlagEmbedding import FlagReranker

    logger.info("正在加载重排模型：%s", model_name)
    return FlagReranker(model_name, use_fp16=False)


def rerank_documents(query: str, documents: list, top_n: int) -> list:
    """使用重排模型按问题相关性排序候选片段。"""
    if not documents:
        return []

    model_name = chroma_config.get("reranker_model", "BAAI/bge-reranker-base")
    try:
        reranker = _get_reranker(model_name)
        pairs = [[query, document.page_content] for document in documents]
        scores = reranker.compute_score(pairs)
        if isinstance(scores, (int, float)):
            scores = [scores]

        ranked = sorted(
            zip(scores, documents),
            key=lambda item: item[0],
            reverse=True,
        )
        results = []
        for score, document in ranked[:top_n]:
            document.metadata["rerank_score"] = round(float(score), 4)
            results.append(document)

        logger.info(
            "重排完成，候选 %s 条，保留 %s 条",
            len(documents),
            len(results),
        )
        return results
    except Exception:
        logger.warning("重排失败，按向量检索顺序返回候选片段", exc_info=True)
        return documents[:top_n]
