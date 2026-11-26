"""清空并重建本地 Chroma 知识库。"""

from pathlib import Path

from rag.vector_store import VectorStoreService
from utils.config_handler import chroma_config
from utils.logger_handler import logger
from utils.path_tool import get_abs_path


def main() -> int:
    """删除旧向量集合，重新加载 data/external 下的知识文件。"""
    # 清空文件指纹，确保所有源文档重新进入向量库。
    md5_path = Path(get_abs_path(chroma_config["md5_hex"]))
    md5_path.parent.mkdir(parents=True, exist_ok=True)
    md5_path.write_text("", encoding="utf-8")

    service = VectorStoreService()
    old_count = service.count()
    logger.info("旧集合片段数：%s", old_count)
    if old_count > 0:
        service.drop_collection()

    service.load_document()
    new_count = service.count()
    logger.info("重建完成，当前片段数：%s", new_count)
    if new_count <= 0:
        logger.error("知识库为空，请检查 data/external 目录和日志")
        return 1

    retriever = service.get_retriever()
    for question in ("小户型适合哪种扫地机器人", "主刷多久需要更换"):
        documents = retriever.invoke(question)
        print(f"[{question}] 召回 {len(documents)} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
