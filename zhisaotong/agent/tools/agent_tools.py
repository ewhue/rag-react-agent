"""
Agent 工具集 - 智扫通 Agent 可调用的全部工具
包括：RAG检索、天气、用户信息、月份、外部数据获取
"""
import json
import os
import random
from datetime import datetime
from langchain_core.tools import tool

from utils.logger_handler import logger
from utils.path_tool import get_abs_path


# ─────────────────────────────────────────────
# 1. RAG 知识库检索工具
# ─────────────────────────────────────────────
@tool
def rag_summarize(query: str) -> str:
    """
    从扫地/扫拖机器人知识库中检索专业信息并生成回答。
    适用场景：用户询问扫地机器人的功能、使用方法、故障排查、维护保养、选购建议等专业问题。
    参数：
        query: 与用户问题相关的核心检索词（纯文本字符串）
    """
    logger.info(f"[Tool:rag_summarize] query={query}")
    try:
        from rag.rag_service import RagSummarizeService
        svc = RagSummarizeService()
        return svc.rag_summarize(query)
    except Exception as e:
        logger.error(f"[Tool:rag_summarize] 调用失败: {e}")
        return f"知识库检索失败，请稍后再试。"


# ─────────────────────────────────────────────
# 2. 天气查询工具
# ─────────────────────────────────────────────
@tool
def get_weather(city: str) -> str:
    """
    获取指定城市的当前天气信息（温度、湿度、天气状况）。
    适用于需要根据天气调整扫地机器人清扫计划的场景。
    参数：
        city: 城市名称（如"北京"、"上海"）
    """
    logger.info(f"[Tool:get_weather] city={city}")
    # 模拟天气数据（生产环境可接入真实天气 API）
    weather_templates = [
        {"condition": "晴天", "temp": random.randint(18, 32), "humidity": random.randint(30, 55)},
        {"condition": "多云", "temp": random.randint(15, 28), "humidity": random.randint(45, 65)},
        {"condition": "小雨", "temp": random.randint(12, 22), "humidity": random.randint(70, 90)},
        {"condition": "阴天", "temp": random.randint(10, 25), "humidity": random.randint(55, 75)},
    ]
    w = random.choice(weather_templates)
    result = (
        f"📍 {city} 当前天气\n"
        f"天气状况：{w['condition']}\n"
        f"温度：{w['temp']}°C\n"
        f"湿度：{w['humidity']}%\n"
        f"建议：{'天气晴好，适合开启每日自动清扫模式。' if w['condition'] == '晴天' else '空气湿度较高，建议关注机器吸尘桶防潮。'}"
    )
    return result


# ─────────────────────────────────────────────
# 3. 用户位置获取工具
# ─────────────────────────────────────────────
@tool
def get_user_location() -> str:
    """
    获取当前用户的所在城市信息。
    适用于需要根据地区提供本地化建议的场景（如季节性清洁建议）。
    无需传入参数，直接触发即可。
    """
    logger.info("[Tool:get_user_location] 获取用户位置")
    # 模拟位置数据（生产环境可通过 IP 定位或用户资料获取）
    cities = ["北京", "上海", "广州", "深圳", "杭州", "成都", "武汉", "西安"]
    city = random.choice(cities)
    return f"用户当前所在城市：{city}"


# ─────────────────────────────────────────────
# 4. 用户 ID 获取工具
# ─────────────────────────────────────────────
# 全局 session 用户 ID（由 app.py 在会话开始时注入）
_current_user_id: str = "1001"

def set_current_user_id(user_id: str):
    """设置当前会话的用户 ID（由 Streamlit 会话调用）"""
    global _current_user_id
    _current_user_id = user_id
    logger.info(f"[UserID] 当前用户设置为: {user_id}")


@tool
def get_user_id() -> str:
    """
    获取当前发起请求的用户唯一标识（用户ID，数字字符串格式）。
    无需传入参数，直接触发即可。
    适用场景：需要查询用户专属数据、生成个性化报告时，先调用此工具确认用户身份。
    """
    logger.info(f"[Tool:get_user_id] 当前用户ID: {_current_user_id}")
    return f"当前用户ID：{_current_user_id}"


# ─────────────────────────────────────────────
# 5. 当前月份获取工具
# ─────────────────────────────────────────────
@tool
def get_current_month() -> str:
    """
    获取系统当前月份，格式为 YYYY-MM（如 2025-06）。
    无需传入参数，直接触发即可。
    适用场景：生成当月使用报告、月度数据统计时，用于确认当前月份。
    """
    month = datetime.now().strftime("%Y-%m")
    logger.info(f"[Tool:get_current_month] 当前月份: {month}")
    return f"当前月份：{month}"


# ─────────────────────────────────────────────
# 6. 外部数据获取工具（机器使用记录）
# ─────────────────────────────────────────────
@tool
def fetch_external_data(user_id: str, month: str) -> str:
    """
    获取指定用户在指定月份的扫地/扫拖机器人完整使用记录。
    包含清洁率、耗材状态、使用时长、错误日志等报告数据。
    参数：
        user_id: 用户ID（数字字符串，如 "1001"）
        month:   月份（YYYY-MM 格式，如 "2025-06"）
    """
    logger.info(f"[Tool:fetch_external_data] user_id={user_id}, month={month}")
    data_path = get_abs_path(f"data/external/user_{user_id}_{month}.json")

    if os.path.exists(data_path):
        with open(data_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        logger.info(f"[Tool:fetch_external_data] 加载真实数据: {data_path}")
    else:
        # 生成模拟数据（生产环境替换为真实 API 调用）
        logger.info(f"[Tool:fetch_external_data] 未找到数据文件，生成模拟数据")
        data = _generate_mock_data(user_id, month)

    return json.dumps(data, ensure_ascii=False, indent=2)


def _generate_mock_data(user_id: str, month: str) -> dict:
    """生成模拟的机器使用数据"""
    total_days = 30
    clean_days = random.randint(18, 28)
    return {
        "user_id": user_id,
        "month": month,
        "device_model": random.choice(["智扫通 X9 Pro", "智扫通 X7", "智扫通 S5 Max"]),
        "device_sn": f"ZST{random.randint(100000, 999999)}",
        "summary": {
            "total_clean_days": clean_days,
            "total_days_in_month": total_days,
            "clean_rate": round(clean_days / total_days * 100, 1),
            "total_clean_area_m2": random.randint(1200, 2800),
            "avg_daily_clean_area_m2": round(random.uniform(55, 95), 1),
            "total_runtime_hours": round(random.uniform(20, 48), 1),
        },
        "consumables": {
            "main_brush": {
                "remaining_life_percent": random.randint(20, 85),
                "status": random.choice(["正常", "正常", "建议更换"]),
                "used_hours": random.randint(80, 200),
                "recommend_replace_hours": 300,
            },
            "side_brush": {
                "remaining_life_percent": random.randint(15, 70),
                "status": random.choice(["正常", "正常", "需要更换"]),
                "used_hours": random.randint(60, 180),
                "recommend_replace_hours": 200,
            },
            "filter": {
                "remaining_life_percent": random.randint(30, 80),
                "status": random.choice(["正常", "正常", "建议清洗"]),
                "last_cleaned": f"{month}-{random.randint(1, 15):02d}",
            },
            "dust_bin": {
                "avg_daily_cleans": random.randint(1, 3),
                "last_cleaned": f"{month}-{random.randint(20, 28):02d}",
            },
            "mop_pad": {
                "remaining_life_percent": random.randint(40, 90),
                "status": "正常",
                "last_cleaned": f"{month}-{random.randint(18, 28):02d}",
            },
        },
        "error_log": [
            {"date": f"{month}-{random.randint(1, 10):02d}", "error": "E001", "desc": "被困住，请清理障碍物"},
            {"date": f"{month}-{random.randint(11, 20):02d}", "error": "E003", "desc": "尘盒已满，请及时清理"},
        ] if random.random() > 0.4 else [],
        "cleaning_schedule": {
            "mode": random.choice(["每日自动", "定时清扫", "手动启动"]),
            "scheduled_times": ["08:30", "20:00"] if random.random() > 0.5 else ["09:00"],
            "coverage_rate_percent": round(random.uniform(82, 98), 1),
        },
        "environment": {
            "floor_type": random.choice(["木地板", "瓷砖", "混合地板"]),
            "room_count": random.randint(2, 5),
            "has_pets": random.choice([True, False]),
            "avg_dust_level": random.choice(["低", "中", "中", "高"]),
        },
    }
