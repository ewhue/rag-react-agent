"""
文件处理工具 - 文件加载、MD5去重
"""
import os
import hashlib
from utils.logger_handler import logger
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader


def get_file_md5_hex(filepath: str) -> str | None:
    """
    获取文件的 MD5 十六进制字符串，用于去重判断
    采用分片读取，避免大文件耗尽内存
    """
    if not os.path.exists(filepath):
        logger.error(f"[md5计算] 文件 {filepath} 不存在")
        return None
    if not os.path.isfile(filepath):
        logger.error(f"[md5计算] 路径 {filepath} 不是文件")
        return None

    md5_obj = hashlib.md5()
    chunk_size = 4096  # 4KB 分片

    try:
        with open(filepath, "rb") as f:
            while chunk := f.read(chunk_size):
                md5_obj.update(chunk)
        md5_hex = md5_obj.hexdigest()
        logger.debug(f"[md5计算] {os.path.basename(filepath)} -> {md5_hex}")
        return md5_hex
    except Exception as e:
        logger.error(f"[md5计算] 计算文件 {filepath} MD5 失败: {str(e)}")
        return None


def load_file_as_documents(filepath: str) -> list[Document]:
    """
    根据文件类型加载文件，返回 LangChain Document 列表
    支持: .pdf / .txt / .md
    """
    ext = os.path.splitext(filepath)[-1].lower()
    filename = os.path.basename(filepath)
    docs = []

    try:
        if ext == ".pdf":
            loader = PyPDFLoader(filepath)
            docs = loader.load()
            logger.info(f"[文件加载] PDF 文件 {filename} -> {len(docs)} 页")
        elif ext in (".txt", ".md"):
            loader = TextLoader(filepath, encoding="utf-8")
            docs = loader.load()
            logger.info(f"[文件加载] 文本文件 {filename} -> {len(docs)} 段")
        else:
            logger.warning(f"[文件加载] 不支持的文件类型: {ext}，跳过 {filename}")
    except Exception as e:
        logger.error(f"[文件加载] 加载 {filename} 失败: {str(e)}")

    # 为每个文档添加来源元信息
    for doc in docs:
        doc.metadata["source"] = filename

    return docs
