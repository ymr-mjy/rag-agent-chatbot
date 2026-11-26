"""文档读取、文件扫描与 MD5 指纹计算。"""

import hashlib
import os
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document

from utils.logger_handler import logger


def get_file_md5_hex(file_path: str) -> str | None:
    """分块计算完整文件内容的 MD5 值。"""
    path = Path(file_path)
    if not path.is_file():
        logger.error("MD5 计算失败，文件不存在：%s", file_path)
        return None

    md5 = hashlib.md5()
    try:
        with path.open("rb") as file:
            while chunk := file.read(4096):
                md5.update(chunk)
    except OSError:
        logger.exception("MD5 计算失败：%s", file_path)
        return None
    return md5.hexdigest()


def listdir_with_allowed_type(
    path: str,
    allowed_type: tuple[str, ...],
) -> tuple[str, ...]:
    """按文件名顺序返回目录中指定后缀的文件。"""
    directory = Path(path)
    if not directory.is_dir():
        logger.error("知识目录不存在：%s", path)
        return ()

    suffixes = tuple(f".{suffix.lower().lstrip('.')}" for suffix in allowed_type)
    files = (
        item
        for item in sorted(directory.iterdir())
        if item.is_file() and item.suffix.lower() in suffixes
    )
    return tuple(str(item) for item in files)


def pdf_loader(filepath: str) -> list[Document]:
    """读取 PDF 文档。"""
    return PyPDFLoader(filepath).load()


def txt_loader(filepath: str) -> list[Document]:
    """读取 UTF-8 文本文件。"""
    return TextLoader(filepath, encoding="utf-8").load()


LOADER_MAP = {
    ".txt": txt_loader,
    ".md": txt_loader,
    ".pdf": pdf_loader,
}


def load_file_document(filepath: str) -> list[Document]:
    """根据文件后缀选择加载器。"""
    suffix = os.path.splitext(filepath)[1].lower()
    loader = LOADER_MAP.get(suffix)
    if loader is None:
        logger.warning("不支持的文件类型：%s（%s）", suffix, filepath)
        return []
    return loader(filepath)
