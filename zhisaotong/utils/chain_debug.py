"""
链路调试工具 - 用于开发阶段调试 LangChain 组件
"""
import time
from typing import Any
from utils.logger_handler import logger


class ChainDebugger:
    """LangChain 链路调试器"""
    
    def __init__(self, name: str = "Chain"):
        self.name = name
        self._start_time = None
    
    def start(self):
        self._start_time = time.time()
        logger.debug(f"[ChainDebug:{self.name}] ⏱️ 开始执行")
    
    def log_step(self, step: str, data: Any = None):
        elapsed = round((time.time() - self._start_time) * 1000, 1) if self._start_time else 0
        logger.debug(f"[ChainDebug:{self.name}] [{elapsed}ms] {step}: {str(data)[:200] if data else ''}")
    
    def end(self, result: Any = None):
        elapsed = round((time.time() - self._start_time) * 1000, 1) if self._start_time else 0
        logger.debug(f"[ChainDebug:{self.name}] ✅ 执行完成 | 总耗时: {elapsed}ms")
        return result
