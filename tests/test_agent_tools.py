"""
离线单元测试：验证 @monitor_tool 观测与异常兜底、get_rag_service 单例缓存、
确定性结构化工具与遥测诊断、以及 ReactAgent 流式过滤与双 Executor 缓存逻辑。
全程不依赖外部 LLM API Key 或网络服务。
"""
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agent import react_agent as react_agent_module
from agent.react_agent import ALL_TOOLS, ReactAgent
from agent.tools import agent_tools
from agent.tools.middleware import (
    clear_tool_traces,
    get_tool_metrics_summary,
    get_tool_traces,
    monitor_tool,
)
from rag import rag_service as rag_service_module


@pytest.fixture(autouse=True)
def _reset_observability_and_caches():
    """每个测试前后重置内存 trace 队列、RAG 单例缓存与默认用户 ID"""
    clear_tool_traces()
    rag_service_module.reset_rag_service_cache()
    agent_tools.set_current_user_id("1001")
    yield
    clear_tool_traces()
    rag_service_module.reset_rag_service_cache()
    agent_tools.set_current_user_id("1001")


# ─────────────────────────────────────────────
# 1. @monitor_tool 观测、计时与异常兜底测试
# ─────────────────────────────────────────────
class TestMonitorTool:
    def test_records_duration_and_preserves_metadata(self):
        @monitor_tool
        def sample_add(x: int, y: int) -> int:
            """Add two integers."""
            time.sleep(0.005)
            return x + y

        assert sample_add.__name__ == "sample_add"
        assert sample_add.__doc__ == "Add two integers."

        result = sample_add(2, 3)
        assert result == 5

        traces = get_tool_traces()
        assert len(traces) == 1
        rec = traces[0]
        assert rec["tool"] == "sample_add"
        assert rec["status"] == "success"
        assert isinstance(rec["duration_ms"], float)
        assert rec["duration_ms"] >= 1.0
        assert rec["error"] is None
        assert rec["error_type"] is None

    def test_exception_fallback_returns_structured_json_without_crashing(self):
        @monitor_tool
        def broken_tool(query: str) -> str:
            raise RuntimeError(f"upstream timeout for {query}")

        raw = broken_tool("吸力下降")
        payload = json.loads(raw)
        assert payload["status"] == "error"
        assert payload["tool"] == "broken_tool"
        assert payload["error_type"] == "RuntimeError"
        assert "upstream timeout" in payload["message"]
        assert payload["duration_ms"] >= 0

        traces = get_tool_traces()
        assert len(traces) == 1
        assert traces[0]["status"] == "error"
        assert traces[0]["error_type"] == "RuntimeError"

    def test_metrics_summary_and_limit_snapshot(self):
        @monitor_tool
        def ok_tool() -> str:
            return "ok"

        @monitor_tool
        def fail_tool() -> str:
            raise ValueError("bad input")

        ok_tool()
        ok_tool()
        fail_tool()

        assert len(get_tool_traces(limit=2)) == 2
        assert get_tool_traces(limit=0) == []

        summary = get_tool_metrics_summary()
        assert summary["total_calls"] == 3
        assert summary["success_count"] == 2
        assert summary["error_count"] == 1
        assert summary["by_tool"]["ok_tool"]["calls"] == 2
        assert summary["by_tool"]["fail_tool"]["errors"] == 1

    def test_all_registered_tools_emit_traces(self, monkeypatch):
        fake_svc = MagicMock()
        fake_svc.rag_summarize.return_value = "知识库回答：请清理尘盒与滤网。"
        monkeypatch.setattr(rag_service_module, "get_rag_service", lambda: fake_svc)

        assert len(ALL_TOOLS) == 6
        agent_tools.rag_summarize.invoke({"query": "吸力下降"})
        agent_tools.get_weather.invoke({"city": "北京"})
        agent_tools.get_user_location.invoke({})
        agent_tools.get_user_id.invoke({})
        agent_tools.get_current_month.invoke({})
        agent_tools.fetch_external_data.invoke({"user_id": "1001", "month": "2026-02"})

        traces = get_tool_traces()
        traced_names = [t["tool"] for t in traces]
        assert traced_names == [
            "rag_summarize",
            "get_weather",
            "get_user_location",
            "get_user_id",
            "get_current_month",
            "fetch_external_data",
        ]
        assert all(t["status"] == "success" for t in traces)


# ─────────────────────────────────────────────
# 2. RagSummarizeService 单例缓存测试
# ─────────────────────────────────────────────
class TestRagServiceSingleton:
    def test_get_rag_service_initializes_once_sequentially_and_concurrently(self, monkeypatch):
        init_calls = 0
        init_lock = threading.Lock()

        class FakeRagService:
            def __init__(self):
                nonlocal init_calls
                time.sleep(0.02)
                with init_lock:
                    init_calls += 1
                self.instance_id = init_calls

            def rag_summarize(self, query: str) -> str:
                return f"[{self.instance_id}] {query}"

        monkeypatch.setattr(rag_service_module, "RagSummarizeService", FakeRagService)
        rag_service_module.reset_rag_service_cache()

        with ThreadPoolExecutor(max_workers=8) as pool:
            instances = list(
                pool.map(lambda _: rag_service_module.get_rag_service(), range(16))
            )

        assert init_calls == 1
        assert len({id(inst) for inst in instances}) == 1
        info = rag_service_module.get_rag_service.cache_info()
        assert info.misses == 1
        assert info.hits == 15

        # reset 后允许重新构建一次新单例
        rag_service_module.reset_rag_service_cache()
        new_inst = rag_service_module.get_rag_service()
        assert init_calls == 2
        assert new_inst is not instances[0]

    def test_rag_summarize_tool_reuses_singleton_and_handles_init_failure(self, monkeypatch):
        init_calls = 0

        class FakeRagService:
            def __init__(self):
                nonlocal init_calls
                init_calls += 1

            def rag_summarize(self, query: str) -> str:
                return f"摘要:{query}"

        monkeypatch.setattr(rag_service_module, "RagSummarizeService", FakeRagService)
        rag_service_module.reset_rag_service_cache()

        outputs = [agent_tools.rag_summarize.invoke({"query": f"问题{i}"}) for i in range(5)]
        assert init_calls == 1
        assert outputs == [f"摘要:问题{i}" for i in range(5)]

        # 模拟知识库初始化失败时，@monitor_tool 返回结构化降级 JSON 而不崩溃
        rag_service_module.reset_rag_service_cache()

        def failing_service():
            raise ConnectionError("ChromaDB unavailable")

        monkeypatch.setattr(rag_service_module, "RagSummarizeService", failing_service)
        err_payload = json.loads(agent_tools.rag_summarize.invoke({"query": "报错"}))
        assert err_payload["status"] == "error"
        assert err_payload["tool"] == "rag_summarize"
        assert err_payload["error_type"] == "ConnectionError"


# ─────────────────────────────────────────────
# 3. 确定性工具、环境变量接入与结构化诊断测试
# ─────────────────────────────────────────────
class TestDeterministicTools:
    def test_weather_and_location_are_deterministic_and_env_configurable(self, monkeypatch, tmp_path):
        w_known_1 = json.loads(agent_tools.get_weather.invoke({"city": "上海"}))
        w_known_2 = json.loads(agent_tools.get_weather.invoke({"city": "上海"}))
        assert w_known_1 == w_known_2
        assert w_known_1["data_source"] == "deterministic fixture"
        assert w_known_1["is_simulated"] is True

        w_unknown_1 = json.loads(agent_tools.get_weather.invoke({"city": "苏州"}))
        w_unknown_2 = json.loads(agent_tools.get_weather.invoke({"city": "苏州"}))
        assert w_unknown_1 == w_unknown_2
        assert w_unknown_1["data_source"] == "deterministic fixture"

        # 通过本地文件环境变量覆盖天气数据源
        weather_file = tmp_path / "weather.json"
        weather_file.write_text(
            json.dumps({"合肥": {"condition": "小雨", "temperature_c": 16, "humidity_percent": 82}}, ensure_ascii=False),
            encoding="utf-8",
        )
        monkeypatch.setenv("ZST_WEATHER_DATA_FILE", str(weather_file))
        w_env = json.loads(agent_tools.get_weather.invoke({"city": "合肥"}))
        assert w_env["data_source"] == "env_file"
        assert w_env["is_simulated"] is False
        assert w_env["dehumidify_needed"] is True

        # 用户位置确定性与环境变量覆盖
        agent_tools.set_current_user_id("1002")
        loc_1 = json.loads(agent_tools.get_user_location.invoke({}))
        loc_2 = json.loads(agent_tools.get_user_location.invoke({}))
        assert loc_1 == loc_2
        assert loc_1["city"] == "上海"
        assert loc_1["data_source"] == "deterministic fixture"

        monkeypatch.setenv("ZST_USER_LOCATION", "合肥")
        loc_env = json.loads(agent_tools.get_user_location.invoke({}))
        assert loc_env["city"] == "合肥"
        assert loc_env["data_source"] == "env_override"
        assert loc_env["is_simulated"] is False

    def test_fetch_external_data_loads_local_and_deterministic_fixture_with_diagnostics(self, monkeypatch):
        # 1. 本地已有 JSON 遥测文件
        local_rec = json.loads(
            agent_tools.fetch_external_data.invoke({"user_id": "1001", "month": "2026-02"})
        )
        assert local_rec["data_source"] == "local_telemetry_record"
        assert local_rec["is_simulated"] is False
        diag = local_rec["diagnostics"]
        assert diag["computed_clean_rate_percent"] == 60.0
        assert diag["cleaning_efficiency_m2_per_hour"] == round(2292 / 42.6, 2)
        assert diag["error_count"] == 2
        assert diag["overall_health_status"] in ("良好", "需关注", "建议维护")

        # 2. 缺失月份回退到完全可复现的 deterministic fixture
        sim_1 = json.loads(
            agent_tools.fetch_external_data.invoke({"user_id": "1001", "month": "2026-09"})
        )
        sim_2 = json.loads(
            agent_tools.fetch_external_data.invoke({"user_id": "1001", "month": "2026-09"})
        )
        assert sim_1 == sim_2
        assert sim_1["data_source"] == "deterministic fixture"
        assert sim_1["is_simulated"] is True
        assert sim_1["diagnostics"]["consumable_health_index"] > 0

        # 3. 环境变量接入外部遥测 API（离线桩验证）
        monkeypatch.setenv("ZST_TELEMETRY_API_URL", "https://telemetry.example.invalid/api")
        monkeypatch.setattr(
            agent_tools,
            "_fetch_json_from_env_url",
            lambda url, params, token_env="": {
                "user_id": params["user_id"],
                "month": params["month"],
                "summary": {
                    "total_clean_days": 25,
                    "total_days_in_month": 30,
                    "total_clean_area_m2": 2000,
                    "total_runtime_hours": 25.0,
                },
                "consumables": {
                    "main_brush": {"remaining_life_percent": 90, "status": "正常"},
                    "side_brush": {"remaining_life_percent": 85, "status": "正常"},
                    "filter": {"remaining_life_percent": 80, "status": "正常"},
                    "mop_pad": {"remaining_life_percent": 88, "status": "正常"},
                },
                "error_log": [],
                "cleaning_schedule": {"coverage_rate_percent": 95.0},
            },
        )
        api_rec = json.loads(
            agent_tools.fetch_external_data.invoke({"user_id": "1001", "month": "2026-09"})
        )
        assert api_rec["data_source"] == "external_api"
        assert api_rec["is_simulated"] is False
        assert api_rec["diagnostics"]["overall_health_status"] == "良好"
        assert api_rec["diagnostics"]["cleaning_efficiency_m2_per_hour"] == 80.0


# ─────────────────────────────────────────────
# 4. ReactAgent 流式过滤与双 Executor 缓存测试
# ─────────────────────────────────────────────
class TestReactAgentStreamAndCaching:
    def test_extract_final_stream_text_filters_intermediate_chunks(self):
        # 过滤 Tool Calling 调度块与 ToolMessage 原始输出块
        action_chunk = {
            "actions": [MagicMock()],
            "messages": [AIMessage(content="internal tool dispatch", tool_calls=[{"name": "get_weather", "args": {"city": "北京"}, "id": "c1"}])],
        }
        step_chunk = {
            "steps": [MagicMock()],
            "messages": [ToolMessage(content='{"city":"北京","temp":21}', tool_call_id="c1")],
        }
        raw_tool_msg_chunk = {
            "messages": [
                HumanMessage(content="user q"),
                SystemMessage(content="sys"),
                ToolMessage(content="RAW_TOOL_OUTPUT", tool_call_id="c1"),
                AIMessage(content="", tool_calls=[{"name": "x", "args": {}, "id": "c2"}]),
            ]
        }
        final_output_chunk = {
            "output": "北京今天晴天，适合开启自动清扫。",
            "messages": [AIMessage(content="北京今天晴天，适合开启自动清扫。")],
        }
        final_msg_only_chunk = {
            "messages": [AIMessage(content="纯助手补充回复")]
        }

        assert ReactAgent.extract_final_stream_text(action_chunk) == ""
        assert ReactAgent.extract_final_stream_text(step_chunk) == ""
        assert ReactAgent.extract_final_stream_text(raw_tool_msg_chunk) == ""
        assert ReactAgent.extract_final_stream_text(final_output_chunk) == "北京今天晴天，适合开启自动清扫。"
        assert ReactAgent.extract_final_stream_text(final_msg_only_chunk) == "纯助手补充回复"

    def test_execute_stream_filters_leaks_and_caches_dual_executors(self, monkeypatch):
        build_prompts: list[str] = []

        class FakeExecutor:
            def __init__(self, mode_tag: str):
                self.mode_tag = mode_tag

            def stream(self, inputs: dict):
                yield {
                    "actions": ["call_tool"],
                    "messages": [AIMessage(content="SHOULD_NOT_LEAK_ACTION", tool_calls=[{"name": "get_user_id", "args": {}, "id": "1"}])],
                }
                yield {
                    "steps": ["obs"],
                    "messages": [ToolMessage(content="SHOULD_NOT_LEAK_TOOL_JSON", tool_call_id="1")],
                }
                yield {
                    "output": f"[{self.mode_tag}] {inputs['input']}",
                    "messages": [AIMessage(content=f"[{self.mode_tag}] {inputs['input']}")],
                }

        monkeypatch.setattr(react_agent_module, "chat_model", lambda: MagicMock())
        monkeypatch.setattr(react_agent_module, "load_system_prompts", lambda: "MAIN_PROMPT")
        monkeypatch.setattr(react_agent_module, "load_report_prompts", lambda: "REPORT_PROMPT")

        def fake_build(self, system_prompt: str):
            build_prompts.append(system_prompt)
            tag = "report" if system_prompt == "REPORT_PROMPT" else "main"
            return FakeExecutor(tag)

        monkeypatch.setattr(ReactAgent, "_build_agent", fake_build)

        agent = ReactAgent()
        assert build_prompts == ["MAIN_PROMPT"]

        # 第一次走主问答模式：复用 main executor，且不泄漏中间状态块
        res_qa_1 = "".join(agent.execute_stream("吸力下降怎么办？"))
        assert res_qa_1 == "[main] 吸力下降怎么办？"
        assert "SHOULD_NOT_LEAK" not in res_qa_1
        assert len(build_prompts) == 1

        # 切换到报告模式：首次构建并缓存 report executor
        res_rep_1 = "".join(agent.execute_stream("请生成我本月的使用报告"))
        assert res_rep_1 == "[report] 请生成我本月的使用报告"
        assert "SHOULD_NOT_LEAK" not in res_rep_1
        assert build_prompts == ["MAIN_PROMPT", "REPORT_PROMPT"]

        # 来回多次切换模式，不再重复调用 _build_agent
        res_qa_2 = agent.execute("主刷多久换？")
        res_rep_2 = agent.execute("查看上月耗材报告")
        assert res_qa_2 == "[main] 主刷多久换？"
        assert res_rep_2 == "[report] 查看上月耗材报告"
        assert len(build_prompts) == 2
