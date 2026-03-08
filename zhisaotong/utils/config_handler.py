"""
配置文件加载工具 - 统一读取 YAML 配置
"""
import yaml
import os
from utils.path_tool import get_abs_path


def load_yaml(filename: str) -> dict:
    """加载 config 目录下的 yaml 配置文件"""
    config_path = get_abs_path(os.path.join("config", filename))
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# 全局配置对象（模块加载时一次性读取）
agent_conf = load_yaml("agent.yml")
chroma_conf = load_yaml("chroma.yml")
prompts_conf = load_yaml("prompts.yml")
rag_conf = load_yaml("rag.yml")
