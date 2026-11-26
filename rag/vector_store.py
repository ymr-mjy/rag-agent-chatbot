"""Chroma 向量库创建、入库与检索。"""

from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from model.factory import embed_model
from utils.config_handler import chroma_config
from utils.file_handler import (
    get_file_md5_hex,
    listdir_with_allowed_type,
    load_file_document,
)
from utils.logger_handler import logger
from utils.path_tool import get_abs_path


class VectorStoreService:
    """管理 Chroma 集合、文档切块与检索器。"""

    def __init__(self) -> None:
        self.persist_directory = get_abs_path(chroma_config["persist_directory"])
        self.vector_store = self._create_store()
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chroma_config["chunk_size"],
            chunk_overlap=chroma_config["chunk_overlap"],
            separators=chroma_config["separators"],
            length_function=len,
        )
        self.md5_file_path = Path(get_abs_path(chroma_config["md5_hex"]))
        self.processed_md5 = self._load_md5_set()

    def _create_store(self) -> Chroma:
        """按配置创建 Chroma 客户端。"""
        return Chroma(
            collection_name=chroma_config["collection_name"],
            embedding_function=embed_model,
            persist_directory=self.persist_directory,
        )

    def _load_md5_set(self) -> set[str]:
        """读取已经入库的文件指纹。"""
        self.md5_file_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.md5_file_path.exists():
            self.md5_file_path.touch()
            return set()
        return {
            line.strip()
            for line in self.md5_file_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }

    def _save_md5(self, fingerprint: str) -> None:
        """追加并缓存新文件的 MD5。"""
        with self.md5_file_path.open("a", encoding="utf-8") as file:
            file.write(fingerprint + "\n")
        self.processed_md5.add(fingerprint)

    def get_retriever(self, k: int | None = None):
        """创建相似度检索器。"""
        search_type = chroma_config.get("search_type", "similarity")
        search_kwargs = {"k": k or chroma_config["k"]}

        if search_type == "mmr":
            search_kwargs["fetch_k"] = chroma_config.get("fetch_k", 12)
            search_kwargs["lambda_mult"] = chroma_config.get("lambda_mult", 0.5)
        elif search_type == "similarity_score_threshold":
            search_kwargs["score_threshold"] = chroma_config.get(
                "score_threshold",
                0.3,
            )
        else:
            search_type = "similarity"

        return self.vector_store.as_retriever(
            search_type=search_type,
            search_kwargs=search_kwargs,
        )

    def load_document(self) -> None:
        """扫描知识目录，按 MD5 去重后切块写入向量库。"""
        data_directory = get_abs_path(chroma_config["data_path"])
        files = listdir_with_allowed_type(
            data_directory,
            tuple(chroma_config["allow_knowledge_file_type"]),
        )
        logger.info("发现 %s 个知识文件", len(files))

        added = skipped = failed = 0
        for file_path in files:
            fingerprint = get_file_md5_hex(file_path)
            if fingerprint is None:
                failed += 1
                continue
            if fingerprint in self.processed_md5:
                skipped += 1
                continue

            try:
                documents: list[Document] = load_file_document(file_path)
                if not documents:
                    failed += 1
                    continue

                source_name = Path(file_path).name
                for document in documents:
                    document.metadata["source"] = source_name

                chunks = self.splitter.split_documents(documents)
                if not chunks:
                    failed += 1
                    continue

                self.vector_store.add_documents(chunks)
                self._save_md5(fingerprint)
                added += 1
                logger.info("%s 已写入 %s 个片段", source_name, len(chunks))
            except Exception:
                failed += 1
                logger.exception("知识文件加载失败：%s", file_path)

        logger.info(
            "知识库更新完成：新增 %s，跳过 %s，失败 %s",
            added,
            skipped,
            failed,
        )

    def drop_collection(self) -> None:
        """删除当前集合并重新创建空集合。"""
        logger.warning("正在删除向量集合：%s", chroma_config["collection_name"])
        self.vector_store.delete_collection()
        self.vector_store = self._create_store()

    def count(self) -> int:
        """返回当前集合中的向量数量。"""
        try:
            return self.vector_store._collection.count()
        except Exception:
            logger.exception("读取向量数量失败")
            return -1


_vector_store_service: VectorStoreService | None = None


def get_vector_store_service() -> VectorStoreService:
    """返回进程内复用的向量库服务实例。"""
    global _vector_store_service
    if _vector_store_service is None:
        _vector_store_service = VectorStoreService()
    return _vector_store_service


if __name__ == "__main__":
    service = get_vector_store_service()
    service.load_document()
    print(f"当前知识库片段数：{service.count()}")
