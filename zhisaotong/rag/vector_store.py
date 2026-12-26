"""
向量存储服务 - 管理知识库文档的向量化与检索
"""
import os

try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter

from utils.config_handler import chroma_conf, rag_conf
from utils.path_tool import get_abs_path, get_data_dir
from utils.file_handler import get_file_md5_hex, load_file_as_documents
from utils.logger_handler import logger
from model.factory import embed_model


class VectorStoreService:
    """向量库服务：负责文档加载、向量化、持久化与检索"""

    def __init__(self):
        self._embed_model = embed_model()
        self._persist_dir = get_abs_path(chroma_conf["persist_directory"])
        os.makedirs(self._persist_dir, exist_ok=True)

        # 文本分割器
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chroma_conf["chunk_size"],
            chunk_overlap=chroma_conf["chunk_overlap"],
            separators=[chroma_conf["separator"], "。", "！", "？", "\n", " ", ""],
            length_function=len,
        )

        # 加载或创建向量库
        self.vector_store = Chroma(
            collection_name=chroma_conf.get("collection_name", "robot_knowledge"),
            embedding_function=self._embed_model,
            persist_directory=self._persist_dir,
        )
        logger.info(f"[VectorStore] 初始化完成，持久化目录: {self._persist_dir}")

    def get_retriever(self):
        """获取检索器"""
        return self.vector_store.as_retriever(
            search_kwargs={"k": chroma_conf.get("k", 4)}
        )

    def load_document(self):
        """
        扫描数据目录，将新文件（MD5去重）向量化并存入向量库
        """
        data_dir = get_data_dir()
        supported_ext = rag_conf.get("supported_extensions", [".txt", ".pdf", ".md"])
        new_files = 0
        skip_files = 0

        for filename in os.listdir(data_dir):
            filepath = os.path.join(data_dir, filename)
            ext = os.path.splitext(filename)[-1].lower()

            if not os.path.isfile(filepath) or ext not in supported_ext:
                continue

            # MD5 去重检查
            md5_hex = get_file_md5_hex(filepath)
            if md5_hex is None:
                continue

            if self._check_md5_hex(md5_hex):
                logger.debug(f"[VectorStore] {filename} 已处理，跳过")
                skip_files += 1
                continue

            # 加载并分割文档
            docs = load_file_as_documents(filepath)
            if not docs:
                continue

            chunks = self._splitter.split_documents(docs)
            if not chunks:
                continue

            # 存入向量库
            self.vector_store.add_documents(chunks)
            self._save_md5_hex(md5_hex)
            new_files += 1
            logger.info(f"[VectorStore] ✅ {filename} -> {len(chunks)} 个文本块已入库")

        logger.info(f"[VectorStore] 加载完成: 新增 {new_files} 个文件，跳过 {skip_files} 个文件")

    def _check_md5_hex(self, md5_for_check: str) -> bool:
        """检查 MD5 是否已处理过"""
        md5_store_path = get_abs_path(chroma_conf["md5_hex_store"])
        if not os.path.exists(md5_store_path):
            # 文件不存在，创建空文件
            os.makedirs(os.path.dirname(md5_store_path), exist_ok=True)
            with open(md5_store_path, "w", encoding="utf-8"):
                pass
            return False
        with open(md5_store_path, "r", encoding="utf-8") as f:
            for line in f.readlines():
                if line.strip() == md5_for_check:
                    return True
        return False

    def _save_md5_hex(self, md5_hex: str):
        """将新 MD5 记录保存到文件"""
        md5_store_path = get_abs_path(chroma_conf["md5_hex_store"])
        os.makedirs(os.path.dirname(md5_store_path), exist_ok=True)
        with open(md5_store_path, "a", encoding="utf-8") as f:
            f.write(md5_hex + "\n")
