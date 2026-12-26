"""
RAG 服务 - 基于向量检索增强生成
"""
import functools
import threading

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough

from rag.vector_store import VectorStoreService
from model.factory import chat_model
from utils.prompt_loader import load_rag_prompts
from utils.logger_handler import logger


class RagSummarizeService:
    """RAG 总结服务：检索相关知识后由 LLM 生成精准答案"""

    def __init__(self):
        self.vector_store = VectorStoreService()
        self.model = chat_model()
        self.retriever = self.vector_store.get_retriever()
        self.prompt_text = self._load_prompt_text()
        self.prompt_template = PromptTemplate.from_template(self.prompt_text)
        self.chain = self._init_chain()
        logger.info("[RagService] 初始化完成")

    def _load_prompt_text(self) -> str:
        """加载 RAG 提示词模板"""
        try:
            return load_rag_prompts()
        except Exception as e:
            logger.warning(f"[RagService] 提示词加载失败，使用默认模板: {e}")
            return (
                "你是专业的扫地机器人知识助手。\n"
                "请根据以下检索到的资料回答用户问题，如资料中没有相关信息请如实说明。\n\n"
                "参考资料：\n{context}\n\n"
                "用户问题：{question}\n\n"
                "请用中文给出专业、简洁的回答："
            )

    def _init_chain(self):
        """构建 RAG Chain"""
        def format_docs(docs):
            texts = []
            for i, doc in enumerate(docs, 1):
                source = doc.metadata.get("source", "未知来源")
                texts.append(f"[{i}] 来源：{source}\n{doc.page_content}")
            return "\n\n".join(texts)

        chain = (
            {
                "context": self.retriever | format_docs,
                "question": RunnablePassthrough(),
            }
            | self.prompt_template
            | self.model
            | StrOutputParser()
        )
        return chain

    def retrieve_docs(self, query: str) -> list:
        """直接检索相关文档（不经过 LLM）"""
        logger.debug(f"[RagService] 检索关键词: {query}")
        docs = self.retriever.invoke(query)
        logger.debug(f"[RagService] 检索到 {len(docs)} 条文档")
        return docs

    def rag_summarize(self, query: str) -> str:
        """
        核心方法：检索 + 总结，返回基于知识库的专业回答
        """
        logger.info(f"[RagService] RAG 查询: {query}")
        try:
            result = self.chain.invoke(query)
            logger.debug(f"[RagService] 生成回答长度: {len(result)}")
            return result
        except Exception as e:
            logger.error(f"[RagService] RAG 总结失败: {str(e)}")
            return f"抱歉，知识库检索时遇到了问题，请稍后再试。错误信息：{str(e)}"


_rag_service_lock = threading.Lock()


@functools.lru_cache(maxsize=1)
def _build_cached_rag_service() -> RagSummarizeService:
    """内部受保护的 lru_cache 工厂，确保 RagSummarizeService 单例只初始化一次"""
    return RagSummarizeService()


def get_rag_service() -> RagSummarizeService:
    """
    获取线程安全的 RagSummarizeService 单例实例。
    通过 threading.Lock + @functools.lru_cache(maxsize=1) 池化实例，
    避免每次调用 rag_summarize 工具时重复初始化 Embedding 模型与 ChromaDB 客户端。
    """
    with _rag_service_lock:
        return _build_cached_rag_service()


def reset_rag_service_cache() -> None:
    """清理 RagSummarizeService 单例缓存（用于知识库更新或测试环境重置）"""
    with _rag_service_lock:
        _build_cached_rag_service.cache_clear()


get_rag_service.cache_clear = reset_rag_service_cache
get_rag_service.cache_info = _build_cached_rag_service.cache_info
