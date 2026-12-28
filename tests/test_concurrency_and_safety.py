"""
并发上下文隔离、否定路由防护、降级协议字段与物理安全诊断单元测试。
"""
import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage

from agent import react_agent as react_agent_module
from agent.react_agent import ReactAgent
from agent.tools import agent_tools
from agent.tools.middleware import monitor_tool, report_prompt_switch


def test_threadpool_user_context_isolation():
    """多线程并发调用 get_user_id / get_user_location 零串号。"""
    expected_cities = {"1001": "北京", "1002": "上海", "1003": "深圳"}

    def worker(uid: str) -> tuple[str, str, str]:
        with agent_tools.user_context(uid):
            res_id = agent_tools.get_user_id.invoke({})
            loc = json.loads(agent_tools.get_user_location.invoke({}))
            return uid, res_id, loc["city"]

    user_ids = ["1001", "1002", "1003"] * 10
    with ThreadPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(worker, user_ids))

    for uid, res_id, city in results:
        assert res_id == f"当前用户ID：{uid}"
        assert city == expected_cities[uid]


def test_asyncio_gather_user_context_isolation():
    """单线程异步事件循环并发调度下，ContextVar 按协程任务隔离，绝不串号。"""

    async def task_fn(uid: str, delay: float) -> tuple[str, str, str]:
        with agent_tools.user_context(uid):
            await asyncio.sleep(delay)
            uid_text = agent_tools.get_user_id.invoke({})
            await asyncio.sleep(delay / 2)
            loc = json.loads(agent_tools.get_user_location.invoke({}))
            return uid, uid_text, loc["user_id"]

    async def run_all():
        tasks = [
            task_fn("1001", 0.02),
            task_fn("1002", 0.005),
            task_fn("1003", 0.01),
            task_fn("1002", 0.015),
            task_fn("1001", 0.008),
            task_fn("1003", 0.004),
        ]
        return await asyncio.gather(*tasks)

    outputs = asyncio.run(run_all())
    for uid, uid_text, loc_uid in outputs:
        assert uid_text == f"当前用户ID：{uid}"
        assert loc_uid == uid


def test_react_agent_execute_stream_isolates_user_id(monkeypatch):
    class ContextReadingExecutor:
        def stream(self, inputs: dict):
            uid = agent_tools.get_current_user_id()
            yield {"output": f"uid={uid}|{inputs['input']}", "messages": [AIMessage(content=uid)]}

    monkeypatch.setattr(react_agent_module, "chat_model", lambda: MagicMock())
    monkeypatch.setattr(react_agent_module, "load_system_prompts", lambda: "MAIN")
    monkeypatch.setattr(react_agent_module, "load_report_prompts", lambda: "REPORT")
    monkeypatch.setattr(ReactAgent, "_build_agent", lambda self, p: ContextReadingExecutor())

    agent = ReactAgent()
    assert agent._build_agent  # sanity check

    def run_for(uid: str) -> str:
        return agent.execute("查询我的状态", user_id=uid)

    with ThreadPoolExecutor(max_workers=6) as pool:
        outs = list(pool.map(run_for, ["1001", "1002", "1003", "1001", "1002", "1003"]))

    assert outs == [
        "uid=1001|查询我的状态",
        "uid=1002|查询我的状态",
        "uid=1003|查询我的状态",
        "uid=1001|查询我的状态",
        "uid=1002|查询我的状态",
        "uid=1003|查询我的状态",
    ]
    # 离开作用域后默认上下文保持不变
    assert agent_tools.get_current_user_id() == "1001"


def test_report_prompt_switch_respects_negations():
    assert report_prompt_switch("别生成本月报告，快查 E003 报错原因") == ("main", False)
    assert report_prompt_switch("不用做月报了，主刷吸力下降怎么办") == ("main", False)
    assert report_prompt_switch("请生成我本月的使用报告") == ("report", True)
    assert report_prompt_switch("查看上月耗材报告") == ("report", True)


def test_monitor_tool_fallback_includes_retryable_and_error_code():
    @monitor_tool
    def failing_op() -> str:
        raise TimeoutError("gateway timed out")

    payload = json.loads(failing_op())
    assert payload["status"] == "error"
    assert payload["retryable"] is False
    assert payload["error_code"] == "TOOL_TIMEOUTERROR"


def test_telemetry_diagnostics_flags_motor_stall_and_thermal_overload():
    diag = agent_tools.compute_telemetry_diagnostics({
        "summary": {"total_clean_days": 20, "total_days_in_month": 30, "total_clean_area_m2": 1400, "total_runtime_hours": 20},
        "consumables": {"main_brush": {"remaining_life_percent": 80, "status": "正常"}},
        "cleaning_schedule": {"coverage_rate_percent": 94.0},
        "motor_current_a": 3.45,
        "battery_temp_c": 56.2,
    })
    comps = {a["component"] for a in diag["maintenance_alerts"]}
    assert "motor_stall" in comps
    assert "battery_thermal" in comps
    assert diag["overall_health_status"] == "建议维护"
    assert len(diag["safety_recommendations"]) == 2
