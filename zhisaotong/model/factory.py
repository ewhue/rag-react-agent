"""
模型工厂 - 统一创建 LLM 和 Embedding 模型实例
支持 OpenAI / DashScope(Qwen) / 智谱GLM
"""
import os
from utils.config_handler import agent_conf
from utils.logger_handler import logger


def chat_model():
    """
    创建聊天模型实例
    根据 config/agent.yml 中的 provider 自动选择
    """
    from langchain_openai import ChatOpenAI

    llm_conf = agent_conf.get("llm", {})
    provider = llm_conf.get("provider", "openai")
    model_name = llm_conf.get("model_name", "gpt-4o-mini")
    temperature = llm_conf.get("temperature", 0.7)
    max_tokens = llm_conf.get("max_tokens", 2000)
    streaming = llm_conf.get("streaming", True)

    # 根据 provider 设置不同的 base_url
    base_url_map = {
        "dashscope": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "zhipu": "https://open.bigmodel.cn/api/paas/v4/",
        "openai": None,
    }

    api_key_map = {
        "dashscope": os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY"),
        "zhipu": os.getenv("ZHIPU_API_KEY") or os.getenv("OPENAI_API_KEY"),
        "openai": os.getenv("OPENAI_API_KEY"),
    }

    base_url = llm_conf.get("base_url") or base_url_map.get(provider)
    api_key = api_key_map.get(provider, os.getenv("OPENAI_API_KEY"))

    kwargs = dict(
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        streaming=streaming,
        api_key=api_key,
    )
    if base_url:
        kwargs["base_url"] = base_url

    logger.info(f"[ModelFactory] 创建 ChatModel: provider={provider}, model={model_name}")
    return ChatOpenAI(**kwargs)


def embed_model():
    """
    创建向量嵌入模型实例
    优先使用 DashScope text-embedding；若不可用则回退到 OpenAI
    """
    provider = agent_conf.get("llm", {}).get("provider", "openai")

    if provider == "dashscope" and os.getenv("DASHSCOPE_API_KEY"):
        try:
            from langchain_community.embeddings import DashScopeEmbeddings
            logger.info("[ModelFactory] 使用 DashScope Embedding: text-embedding-v2")
            return DashScopeEmbeddings(model="text-embedding-v2")
        except Exception as e:
            logger.warning(f"[ModelFactory] DashScope Embedding 初始化失败，回退 OpenAI: {e}")

    from langchain_openai import OpenAIEmbeddings
    logger.info("[ModelFactory] 使用 OpenAI Embedding: text-embedding-3-small")
    return OpenAIEmbeddings(model="text-embedding-3-small")
