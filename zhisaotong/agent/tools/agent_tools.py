"""
Agent 工具集 - 智扫通 Agent 可调用的全部工具
包括：RAG检索、天气查询、用户位置、用户ID、当前月份、结构化设备遥测与维保记录
"""
import contextvars
import hashlib
import json
import os
import urllib.parse
import urllib.request
from contextlib import contextmanager
from datetime import datetime
from typing import Any
from langchain_core.tools import tool

from agent.tools.middleware import monitor_tool
from utils.logger_handler import logger
from utils.path_tool import get_abs_path


# ─────────────────────────────────────────────
# 确定性离线数据夹具与辅助计算函数
# ─────────────────────────────────────────────
_CITY_WEATHER_FIXTURES: dict[str, dict[str, Any]] = {
    "北京": {"condition": "晴天", "temperature_c": 21, "humidity_percent": 38},
    "上海": {"condition": "多云", "temperature_c": 23, "humidity_percent": 62},
    "广州": {"condition": "小雨", "temperature_c": 26, "humidity_percent": 79},
    "深圳": {"condition": "多云", "temperature_c": 27, "humidity_percent": 74},
    "杭州": {"condition": "阴天", "temperature_c": 22, "humidity_percent": 68},
    "成都": {"condition": "阴天", "temperature_c": 20, "humidity_percent": 72},
    "武汉": {"condition": "晴天", "temperature_c": 24, "humidity_percent": 52},
    "西安": {"condition": "晴天", "temperature_c": 19, "humidity_percent": 41},
    "合肥": {"condition": "多云", "temperature_c": 22, "humidity_percent": 58},
    "南京": {"condition": "多云", "temperature_c": 21, "humidity_percent": 60},
}

_USER_LOCATION_FIXTURES: dict[str, dict[str, str]] = {
    "1001": {"city": "北京", "region": "华北", "climate_hint": "干燥多尘，建议关注边刷与HEPA滤网积灰"},
    "1002": {"city": "上海", "region": "华东", "climate_hint": "空气湿度偏高，湿拖后请及时晾干拖布防异味"},
    "1003": {"city": "深圳", "region": "华南", "climate_hint": "潮湿多雨季节建议适当降低拖地出水量并定期除潮"},
}

_FALLBACK_CITIES: list[dict[str, str]] = [
    {"city": "杭州", "region": "华东", "climate_hint": "季节交替灰尘增多，建议开启每日定时巡航清扫"},
    {"city": "成都", "region": "西南", "climate_hint": "湿度偏高，建议每次拖地后清洗并通风晾干拖布"},
    {"city": "武汉", "region": "华中", "climate_hint": "注意清理阳台与玄关带入的细砂粒，保护主刷胶条"},
    {"city": "合肥", "region": "华东", "climate_hint": "建议定期擦拭激光雷达窗口与悬崖传感器保持导航精度"},
]

_USER_DEVICE_PROFILES: dict[str, dict[str, Any]] = {
    "1001": {"device_model": "智扫通 X7", "device_sn": "ZST145554", "floor_type": "瓷砖", "room_count": 4, "has_pets": True, "avg_dust_level": "中"},
    "1002": {"device_model": "智扫通 S5 Max", "device_sn": "ZST537305", "floor_type": "混合地板", "room_count": 2, "has_pets": False, "avg_dust_level": "低"},
    "1003": {"device_model": "智扫通 X9 Pro", "device_sn": "ZST434051", "floor_type": "木地板", "room_count": 3, "has_pets": True, "avg_dust_level": "中"},
}


def _stable_digest(key: str) -> bytes:
    """生成用于离线确定性数据夹具的稳定哈希摘要（无任何随机性）"""
    return hashlib.sha256(key.encode("utf-8")).digest()


def _fetch_json_from_env_url(url: str, params: dict[str, str], token_env: str = "") -> dict[str, Any] | None:
    """若配置了外部 HTTP 数据源 URL，则发起只读 GET 请求并解析 JSON"""
    if not url:
        return None
    query = urllib.parse.urlencode(params)
    sep = "&" if "?" in url else "?"
    full_url = f"{url}{sep}{query}" if query else url
    headers = {"Accept": "application/json", "User-Agent": "ZhiSaoTong-Agent/1.0"}
    token = os.getenv(token_env, "").strip() if token_env else ""
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(full_url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=5) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"外部接口返回非 JSON 对象: {type(payload).__name__}")
    return payload


def _build_weather_advice(condition: str, humidity: int) -> dict[str, Any]:
    """根据温湿度与天气状况计算确定性清扫建议"""
    if humidity >= 70 or "雨" in condition:
        return {
            "dehumidify_needed": True,
            "recommended_mode": "标准吸尘 + 低水量湿拖",
            "advice": "空气湿度较高，建议降低湿拖出水量并及时清理尘盒滤网防潮结块。",
        }
    if condition == "晴天" and humidity <= 55:
        return {
            "dehumidify_needed": False,
            "recommended_mode": "每日自动强力清扫",
            "advice": "天气晴好干燥，适合开启每日自动全屋清扫并保持通风晾干拖布。",
        }
    return {
        "dehumidify_needed": False,
        "recommended_mode": "标准日常巡航清扫",
        "advice": "环境条件适中，按常规定时清扫计划执行即可。",
    }


def compute_telemetry_diagnostics(record: dict[str, Any]) -> dict[str, Any]:
    """
    基于设备遥测与耗材记录计算结构化诊断指标与维护告警。
    所有指标均由输入字段确定性推导，不依赖随机数。
    """
    summary = record.get("summary") or {}
    consumables = record.get("consumables") or {}
    error_log = record.get("error_log") or []
    schedule = record.get("cleaning_schedule") or {}

    clean_days = float(summary.get("total_clean_days", 0) or 0)
    total_days = float(summary.get("total_days_in_month", 30) or 30)
    total_area = float(summary.get("total_clean_area_m2", 0) or 0)
    runtime_hours = float(summary.get("total_runtime_hours", 0) or 0)
    coverage_rate = float(schedule.get("coverage_rate_percent", 0) or 0)

    computed_clean_rate = round(clean_days / total_days * 100, 1) if total_days > 0 else 0.0
    efficiency_m2_per_h = round(total_area / runtime_hours, 2) if runtime_hours > 0 else 0.0
    avg_hours_per_clean_day = round(runtime_hours / clean_days, 2) if clean_days > 0 else 0.0

    life_values: list[float] = []
    alerts: list[dict[str, str]] = []
    tracked_parts = [
        ("main_brush", "主刷"),
        ("side_brush", "边刷"),
        ("filter", "过滤网"),
        ("mop_pad", "拖布"),
    ]
    for key, label in tracked_parts:
        part = consumables.get(key)
        if not isinstance(part, dict):
            continue
        rem = part.get("remaining_life_percent")
        status_text = str(part.get("status", "正常"))
        if isinstance(rem, (int, float)):
            life_values.append(float(rem))
            if rem <= 25:
                alerts.append({
                    "component": key,
                    "severity": "critical",
                    "reason": f"{label}剩余寿命仅 {rem}%（状态：{status_text}），建议立即更换或深度清洁",
                })
            elif rem <= 40 or status_text != "正常":
                alerts.append({
                    "component": key,
                    "severity": "warning",
                    "reason": f"{label}剩余寿命 {rem}%（状态：{status_text}），建议纳入本月重点维护",
                })
        elif status_text != "正常":
            alerts.append({
                "component": key,
                "severity": "warning",
                "reason": f"{label}状态提示为“{status_text}”，建议检查",
            })

    for err in error_log:
        if isinstance(err, dict):
            code = err.get("error", "UNKNOWN")
            desc = err.get("desc", "")
            alerts.append({
                "component": "device_error",
                "severity": "warning",
                "reason": f"故障记录 {code}（{err.get('date', '')}）：{desc}",
            })

    if 0 < coverage_rate < 85.0:
        alerts.append({
            "component": "navigation",
            "severity": "warning",
            "reason": f"清扫覆盖率 {coverage_rate}% 偏低，建议检查地面障碍物与传感器清洁情况",
        })

    # 可选硬件控制安全阈值校验（向后兼容未上报字段）
    safety_recommendations: list[str] = []
    motor_current_a = record.get("motor_current_a")
    if isinstance(motor_current_a, (int, float)) and float(motor_current_a) > 2.8:
        alerts.append({
            "component": "motor_stall",
            "severity": "critical",
            "reason": f"主刷/驱动电机峰值电流 {motor_current_a:.2f}A 超过 2.8A 安全阈值，疑似机械堵转",
        })
        safety_recommendations.append("触发 PWM 占空比限幅并执行 500ms 反转退绕保护，若连续 3 次堵转则停机告警")

    battery_temp_c = record.get("battery_temp_c")
    if isinstance(battery_temp_c, (int, float)) and float(battery_temp_c) > 52.0:
        alerts.append({
            "component": "battery_thermal",
            "severity": "critical",
            "reason": f"电池包温度 {battery_temp_c:.1f}°C 超过 52.0°C 上限，存在热降额风险",
        })
        safety_recommendations.append("强制切换至低功耗回充模式并限制吸力档位功率降额运行")

    health_index = round(sum(life_values) / len(life_values), 1) if life_values else 100.0
    has_critical = any(a["severity"] == "critical" for a in alerts)
    if has_critical or health_index < 45.0:
        overall_status = "建议维护"
    elif alerts or health_index < 70.0:
        overall_status = "需关注"
    else:
        overall_status = "良好"

    result_diag = {
        "computed_clean_rate_percent": computed_clean_rate,
        "cleaning_efficiency_m2_per_hour": efficiency_m2_per_h,
        "avg_runtime_hours_per_clean_day": avg_hours_per_clean_day,
        "consumable_health_index": health_index,
        "error_count": len(error_log),
        "maintenance_alerts": alerts,
        "overall_health_status": overall_status,
    }
    if safety_recommendations:
        result_diag["safety_recommendations"] = safety_recommendations
    return result_diag


def build_deterministic_telemetry_fixture(user_id: str, month: str) -> dict[str, Any]:
    """
    基于 (user_id, month) 的确定性哈希构建可复现离线遥测与维保记录夹具。
    绝不使用随机数，并显式标注 data_source='deterministic fixture'。
    """
    digest = _stable_digest(f"telemetry:{user_id}:{month}")
    profile = _USER_DEVICE_PROFILES.get(user_id)
    if profile is None:
        models = ["智扫通 X9 Pro", "智扫通 X7", "智扫通 S5 Max"]
        floors = ["木地板", "瓷砖", "混合地板"]
        dust_levels = ["低", "中", "高"]
        sn_num = 100000 + (int.from_bytes(digest[0:3], "big") % 900000)
        profile = {
            "device_model": models[digest[3] % len(models)],
            "device_sn": f"ZST{sn_num}",
            "floor_type": floors[digest[4] % len(floors)],
            "room_count": 2 + (digest[5] % 4),
            "has_pets": bool(digest[6] % 2),
            "avg_dust_level": dust_levels[digest[7] % len(dust_levels)],
        }

    total_days = 30
    clean_days = 18 + (digest[8] % 11)  # 18..28
    avg_area = round(60.0 + (digest[9] % 30) + (digest[10] % 10) * 0.1, 1)
    total_area = round(clean_days * avg_area)
    total_runtime = round(total_area / (55.0 + (digest[11] % 20)), 1)

    main_used = 70 + (digest[12] % 180)
    main_rec = 300
    main_life = max(10, round((1.0 - main_used / main_rec) * 100))

    side_used = 50 + (digest[13] % 120)
    side_rec = 200
    side_life = max(10, round((1.0 - side_used / side_rec) * 100))

    filter_life = 25 + (digest[14] % 65)
    mop_life = 35 + (digest[15] % 60)

    error_log: list[dict[str, str]] = []
    if digest[16] % 2 == 0:
        error_log.append({
            "date": f"{month}-{1 + (digest[17] % 12):02d}",
            "error": "E001",
            "desc": "机器被困/无法移动，请清除地面障碍物",
        })
    if digest[18] % 3 == 0:
        error_log.append({
            "date": f"{month}-{14 + (digest[19] % 14):02d}",
            "error": "E003",
            "desc": "尘盒已满，请及时清空并清理滤网",
        })

    return {
        "user_id": user_id,
        "month": month,
        "data_source": "deterministic fixture",
        "is_simulated": True,
        "device_model": profile["device_model"],
        "device_sn": profile["device_sn"],
        "summary": {
            "total_clean_days": clean_days,
            "total_days_in_month": total_days,
            "clean_rate": round(clean_days / total_days * 100, 1),
            "total_clean_area_m2": total_area,
            "avg_daily_clean_area_m2": avg_area,
            "total_runtime_hours": total_runtime,
        },
        "consumables": {
            "main_brush": {
                "remaining_life_percent": main_life,
                "status": "建议更换" if main_life <= 30 else "正常",
                "used_hours": main_used,
                "recommend_replace_hours": main_rec,
            },
            "side_brush": {
                "remaining_life_percent": side_life,
                "status": "需要更换" if side_life <= 30 else "正常",
                "used_hours": side_used,
                "recommend_replace_hours": side_rec,
            },
            "filter": {
                "remaining_life_percent": filter_life,
                "status": "建议清洗" if filter_life <= 45 else "正常",
                "last_cleaned": f"{month}-{5 + (digest[20] % 10):02d}",
            },
            "dust_bin": {
                "avg_daily_cleans": 1 + (digest[21] % 3),
                "last_cleaned": f"{month}-{20 + (digest[22] % 8):02d}",
            },
            "mop_pad": {
                "remaining_life_percent": mop_life,
                "status": "建议更换" if mop_life <= 35 else "正常",
                "last_cleaned": f"{month}-{18 + (digest[23] % 10):02d}",
            },
        },
        "error_log": error_log,
        "cleaning_schedule": {
            "mode": ["每日自动", "定时清扫"][digest[24] % 2],
            "scheduled_times": ["08:30", "20:00"] if digest[25] % 2 == 0 else ["09:00"],
            "coverage_rate_percent": round(84.0 + (digest[26] % 150) * 0.1, 1),
        },
        "environment": {
            "floor_type": profile["floor_type"],
            "room_count": profile["room_count"],
            "has_pets": profile["has_pets"],
            "avg_dust_level": profile["avg_dust_level"],
        },
    }


# ─────────────────────────────────────────────
# 1. RAG 知识库检索工具
# ─────────────────────────────────────────────
@tool
@monitor_tool
def rag_summarize(query: str) -> str:
    """
    从扫地/扫拖机器人知识库中检索专业信息并生成回答。
    适用场景：用户询问扫地机器人的功能、使用方法、故障排查、维护保养、选购建议等专业问题。
    参数：
        query: 与用户问题相关的核心检索词（纯文本字符串）
    """
    logger.info(f"[Tool:rag_summarize] query={query}")
    from rag.rag_service import get_rag_service

    svc = get_rag_service()
    return svc.rag_summarize(query)


# ─────────────────────────────────────────────
# 2. 天气查询工具
# ─────────────────────────────────────────────
@tool
@monitor_tool
def get_weather(city: str) -> str:
    """
    获取指定城市的天气与环境湿度信息，并生成清扫模式建议。
    支持通过环境变量 ZST_WEATHER_API_URL 或 ZST_WEATHER_DATA_FILE 接入真实数据源；
    未配置外部数据源时返回可复现的 deterministic fixture。
    参数：
        city: 城市名称（如"北京"、"上海"）
    """
    city_clean = city.strip() or "北京"
    logger.info(f"[Tool:get_weather] city={city_clean}")

    weather_data: dict[str, Any] | None = None
    data_source = "deterministic fixture"
    is_simulated = True

    api_url = os.getenv("ZST_WEATHER_API_URL") or os.getenv("WEATHER_API_URL") or ""
    if api_url:
        try:
            payload = _fetch_json_from_env_url(api_url, {"city": city_clean}, token_env="ZST_WEATHER_API_TOKEN")
            if payload:
                weather_data = {
                    "condition": payload.get("condition", "多云"),
                    "temperature_c": payload.get("temperature_c", payload.get("temp", 22)),
                    "humidity_percent": payload.get("humidity_percent", payload.get("humidity", 55)),
                }
                data_source = "external_api"
                is_simulated = False
        except Exception as exc:
            logger.warning(f"[Tool:get_weather] 外部天气接口请求失败，回退至离线夹具: {exc}")

    weather_file = os.getenv("ZST_WEATHER_DATA_FILE", "").strip()
    if weather_data is None and weather_file and os.path.exists(weather_file):
        with open(weather_file, "r", encoding="utf-8") as f:
            file_map = json.load(f)
        if isinstance(file_map, dict) and city_clean in file_map:
            entry = file_map[city_clean]
            weather_data = {
                "condition": entry.get("condition", "多云"),
                "temperature_c": entry.get("temperature_c", entry.get("temp", 22)),
                "humidity_percent": entry.get("humidity_percent", entry.get("humidity", 55)),
            }
            data_source = "env_file"
            is_simulated = False

    if weather_data is None:
        if city_clean in _CITY_WEATHER_FIXTURES:
            weather_data = dict(_CITY_WEATHER_FIXTURES[city_clean])
        else:
            digest = _stable_digest(f"weather:{city_clean}")
            conditions = ["晴天", "多云", "阴天", "小雨"]
            weather_data = {
                "condition": conditions[digest[0] % len(conditions)],
                "temperature_c": 14 + (digest[1] % 16),
                "humidity_percent": 35 + (digest[2] % 50),
            }

    advice = _build_weather_advice(
        str(weather_data["condition"]),
        int(weather_data["humidity_percent"]),
    )
    result = {
        "city": city_clean,
        "data_source": data_source,
        "is_simulated": is_simulated,
        **weather_data,
        **advice,
    }
    return json.dumps(result, ensure_ascii=False, indent=2)


# ─────────────────────────────────────────────
# 3. 用户位置获取工具
# ─────────────────────────────────────────────
@tool
@monitor_tool
def get_user_location() -> str:
    """
    获取当前用户的所在城市与环境特征。
    支持通过环境变量 ZST_USER_LOCATION 覆盖；离线时基于用户画像返回确定性夹具。
    无需传入参数，直接触发即可。
    """
    uid = get_current_user_id()
    logger.info(f"[Tool:get_user_location] 获取用户位置 user_id={uid}")
    env_city = os.getenv("ZST_USER_LOCATION", "").strip()
    if env_city:
        payload = {
            "user_id": uid,
            "city": env_city,
            "region": "自定义",
            "climate_hint": "已通过环境变量 ZST_USER_LOCATION 接入用户所在城市配置。",
            "data_source": "env_override",
            "is_simulated": False,
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    profile = _USER_LOCATION_FIXTURES.get(uid)
    if profile is None:
        digest = _stable_digest(f"location:{uid}")
        profile = _FALLBACK_CITIES[digest[0] % len(_FALLBACK_CITIES)]

    payload = {
        "user_id": uid,
        **profile,
        "data_source": "deterministic fixture",
        "is_simulated": True,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


# ─────────────────────────────────────────────
# 4. 用户 ID 获取工具（基于 ContextVar 实现协程与线程并发隔离）
# ─────────────────────────────────────────────
_current_user_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "zst_current_user_id",
    default="1001",
)


def get_current_user_id() -> str:
    """获取当前异步任务/线程上下文绑定的用户 ID。"""
    return _current_user_id_var.get()


def set_current_user_id(user_id: str) -> contextvars.Token[str]:
    """设置当前上下文的用户 ID 并返回可重置的 ContextVar Token。"""
    token = _current_user_id_var.set(str(user_id))
    logger.info(f"[UserID] 当前上下文用户设置为: {user_id}")
    return token


@contextmanager
def user_context(user_id: str):
    """在作用域内安全绑定并自动恢复 user_id 上下文，彻底杜绝并发串号。"""
    token = _current_user_id_var.set(str(user_id))
    try:
        yield str(user_id)
    finally:
        _current_user_id_var.reset(token)


@tool
@monitor_tool
def get_user_id() -> str:
    """
    获取当前发起请求的用户唯一标识（用户ID，数字字符串格式）。
    无需传入参数，直接触发即可。
    适用场景：需要查询用户专属数据、生成个性化报告时，先调用此工具确认用户身份。
    """
    uid = get_current_user_id()
    logger.info(f"[Tool:get_user_id] 当前用户ID: {uid}")
    return f"当前用户ID：{uid}"


# ─────────────────────────────────────────────
# 5. 当前月份获取工具
# ─────────────────────────────────────────────
@tool
@monitor_tool
def get_current_month() -> str:
    """
    获取系统当前月份，格式为 YYYY-MM（如 2026-02）。
    支持通过环境变量 ZST_CURRENT_MONTH 指定基准月份以便可复现回放。
    """
    month = os.getenv("ZST_CURRENT_MONTH", "").strip() or datetime.now().strftime("%Y-%m")
    logger.info(f"[Tool:get_current_month] 当前月份: {month}")
    return f"当前月份：{month}"


# ─────────────────────────────────────────────
# 6. 外部数据获取工具（结构化遥测与维保记录）
# ─────────────────────────────────────────────
@tool
@monitor_tool
def fetch_external_data(user_id: str, month: str) -> str:
    """
    获取指定用户在指定月份的扫地/扫拖机器人结构化遥测与维保记录，
    并计算清洁效率、耗材健康指数与维护告警等诊断指标。
    支持环境变量 ZST_TELEMETRY_API_URL 或 ZST_TELEMETRY_DIR 接入真实数据源；
    本地缺少记录时回退至可复现的 deterministic fixture。
    参数：
        user_id: 用户ID（数字字符串，如 "1001"）
        month:   月份（YYYY-MM 格式，如 "2026-02"）
    """
    safe_user_id = os.path.basename(user_id.strip())
    safe_month = os.path.basename(month.strip())
    logger.info(f"[Tool:fetch_external_data] user_id={safe_user_id}, month={safe_month}")

    data: dict[str, Any] | None = None

    # 1. 优先尝试通过环境变量接入真实外部遥测 API
    telemetry_api_url = os.getenv("ZST_TELEMETRY_API_URL", "").strip()
    if telemetry_api_url:
        try:
            payload = _fetch_json_from_env_url(
                telemetry_api_url,
                {"user_id": safe_user_id, "month": safe_month},
                token_env="ZST_TELEMETRY_API_TOKEN",
            )
            if payload:
                data = dict(payload)
                data.setdefault("user_id", safe_user_id)
                data.setdefault("month", safe_month)
                data["data_source"] = "external_api"
                data["is_simulated"] = False
                logger.info("[Tool:fetch_external_data] 已从外部 API 加载真实遥测数据")
        except Exception as exc:
            logger.warning(f"[Tool:fetch_external_data] 外部遥测 API 请求失败，尝试本地数据: {exc}")

    # 2. 次优先加载本地结构化设备记录 JSON
    if data is None:
        telemetry_dir = os.getenv("ZST_TELEMETRY_DIR", "").strip() or get_abs_path("data/external")
        data_path = os.path.join(telemetry_dir, f"user_{safe_user_id}_{safe_month}.json")
        if os.path.exists(data_path):
            with open(data_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            data.setdefault("data_source", "local_telemetry_record")
            data.setdefault("is_simulated", False)
            logger.info(f"[Tool:fetch_external_data] 加载本地遥测记录: {data_path}")

    # 3. 离线回退：确定性可复现夹具（严禁随机生成）
    if data is None:
        logger.info("[Tool:fetch_external_data] 未找到实测记录，使用 deterministic fixture")
        data = build_deterministic_telemetry_fixture(safe_user_id, safe_month)

    # 4. 附加结构化诊断指标计算
    data["diagnostics"] = compute_telemetry_diagnostics(data)
    return json.dumps(data, ensure_ascii=False, indent=2)
