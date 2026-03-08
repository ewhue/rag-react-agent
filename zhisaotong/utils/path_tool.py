"""
路径工具 - 统一处理相对/绝对路径
"""
import os

# 项目根目录（此文件的上一级目录）
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_abs_path(relative_path: str) -> str:
    """将相对于项目根目录的路径转换为绝对路径"""
    return os.path.join(BASE_DIR, relative_path)


def get_data_dir() -> str:
    """获取数据目录绝对路径"""
    return get_abs_path("data")


def get_prompts_dir() -> str:
    """获取提示词目录绝对路径"""
    return get_abs_path("prompts")
