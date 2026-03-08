"""
提示词加载工具 - 从文件加载各类 Prompt
"""
from utils.config_handler import prompts_conf
from utils.path_tool import get_abs_path
from utils.logger_handler import logger


def load_system_prompts() -> str:
    """加载主 Agent 系统提示词"""
    try:
        system_prompt_path = get_abs_path(prompts_conf["main_prompt_path"])
    except KeyError:
        logger.error("[load_system_prompts] yaml 配置中没有 main_prompt_path")
        raise
    try:
        with open(system_prompt_path, "r", encoding="utf-8") as f:
            content = f.read()
        logger.debug(f"[load_system_prompts] 加载成功，长度: {len(content)} 字符")
        return content
    except Exception as e:
        logger.error(f"[load_system_prompts] 加载失败: {str(e)}")
        raise


def load_rag_prompts() -> str:
    """加载 RAG 总结提示词"""
    try:
        rag_prompt_path = get_abs_path(prompts_conf["rag_summarize_prompt_path"])
    except KeyError:
        logger.error("[load_rag_prompts] yaml 配置中没有 rag_summarize_prompt_path")
        raise
    try:
        with open(rag_prompt_path, "r", encoding="utf-8") as f:
            content = f.read()
        logger.debug(f"[load_rag_prompts] 加载成功，长度: {len(content)} 字符")
        return content
    except Exception as e:
        logger.error(f"[load_rag_prompts] 加载失败: {str(e)}")
        raise


def load_report_prompts() -> str:
    """加载使用报告生成提示词"""
    try:
        report_prompt_path = get_abs_path(prompts_conf["report_prompt_path"])
    except KeyError:
        logger.error("[load_report_prompts] yaml 配置中没有 report_prompt_path")
        raise
    try:
        with open(report_prompt_path, "r", encoding="utf-8") as f:
            content = f.read()
        logger.debug(f"[load_report_prompts] 加载成功，长度: {len(content)} 字符")
        return content
    except Exception as e:
        logger.error(f"[load_report_prompts] 加载失败: {str(e)}")
        raise
