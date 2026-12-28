"""Unit tests for the pure SystemOne ProactiveJudge implementation."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_package_modules():
    """Load group_window and proactive_judge as a lightweight package without importing __init__.py."""
    pkg_name = "_qq_chat_bot_sysone_testpkg"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(REPO_ROOT)]
        sys.modules[pkg_name] = pkg

    def _load(mod_short: str):
        full_name = f"{pkg_name}.{mod_short}"
        if full_name in sys.modules:
            return sys.modules[full_name]
        spec = importlib.util.spec_from_file_location(full_name, REPO_ROOT / f"{mod_short}.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full_name] = mod
        spec.loader.exec_module(mod)
        return mod

    gw = _load("group_window")
    pj = _load("proactive_judge")
    return gw, pj


gw_mod, pj_mod = _load_package_modules()
WindowEntry = gw_mod.WindowEntry
ActiveTurnContext = pj_mod.ActiveTurnContext
BusyRelationDecision = pj_mod.BusyRelationDecision
JudgeDecision = pj_mod.JudgeDecision
JudgeModelConfig = pj_mod.JudgeModelConfig
ProactiveConfig = pj_mod.ProactiveConfig
ProactiveJudge = pj_mod.ProactiveJudge
RouteDecision = pj_mod.RouteDecision


def _make_entry(
    seq: int,
    content: str,
    *,
    role: str = "user",
    sender_id: str = "U001",
    sender_name: str = "Alice",
    ts: float = 1000.0,
    cached_images: list[dict[str, str]] | None = None,
) -> Any:
    return WindowEntry(
        seq=seq,
        ts=ts,
        sender_id=sender_id,
        role=role,
        content=content,
        sender_name=sender_name,
        cached_images=cached_images or [],
    )


def _make_mock_client(handler):
    transport = httpx.MockTransport(handler)
    return httpx.AsyncClient(transport=transport)


def _base_config(**overrides) -> Any:
    jm = JudgeModelConfig(
        base_url="https://opencode.ai/zen/go/v1",
        api_key="test-key-not-real",
        model="gemini-decision-2",
        timeout=8.0,
        circuit_breaker_cooldown_seconds=60.0,
    )
    cfg = ProactiveConfig(
        enabled=True,
        heat=50,
        judge_model=jm,
        **overrides,
    )
    return cfg


def test_config_from_dict_defaults_and_overrides():
    cfg = ProactiveConfig.from_dict({})
    assert cfg.judge_model.model == "gemini-decision-2"
    assert cfg.judge_model.timeout == 8.0
    assert cfg.judge_model.systemone_url == "https://opencode.ai/zen/go/v1/systemone"
    assert cfg.judge_model.bot_addressed_min_confidence == 0.70
    assert cfg.judge_model.bot_addressed_floor_score == 80
    assert cfg.judge_model.rel_seq_threshold == 0.50
    assert cfg.judge_model.circuit_breaker_cooldown_seconds == 60.0
    assert cfg.max_delivered_messages == 12
    assert cfg.max_undelivered_messages == 15
    assert cfg.busy_debounce_seconds == 3.0
    assert cfg.queue_ack_text == "收到，手上任务做完回你"
    assert cfg.recovery_enabled is True
    assert cfg.recovery_max_age_seconds == 600.0
    assert cfg.recovery_startup_delay_seconds == 5.0
    assert cfg.recovery_max_attempts == 1
    assert cfg.direct_agy_enabled is True
    assert cfg.direct_agy_polish_with_main is True
    assert cfg.direct_agy_timeout_seconds == 600.0
    assert cfg.direct_agy_admin_use_host is False

    cfg2 = ProactiveConfig.from_dict(
        {
            "enabled": True,
            "heat": 60,
            "busy_debounce_seconds": 2.5,
            "max_delivered_messages": 10,
            "max_undelivered_messages": 12,
            "queue_ack_text": "",
            "recovery_enabled": False,
            "recovery_max_age_seconds": 300.0,
            "recovery_startup_delay_seconds": 2.5,
            "recovery_max_attempts": 2,
            "direct_agy_enabled": False,
            "direct_agy_polish_with_main": False,
            "direct_agy_timeout_seconds": 300.0,
            "direct_agy_admin_use_host": True,
            "judge_model": {
                "base_url": "https://example.test/v1/systemone",
                "model": "jev-1.16",
                "proxy": "http://127.0.0.1:8118",
                "bot_addressed_floor_score": 85,
            },
        }
    )
    assert cfg2.queue_ack_text == ""
    assert cfg2.busy_debounce_seconds == 2.5
    assert cfg2.max_delivered_messages == 10
    assert cfg2.max_undelivered_messages == 12
    assert cfg2.recovery_enabled is False
    assert cfg2.recovery_max_age_seconds == 300.0
    assert cfg2.recovery_startup_delay_seconds == 2.5
    assert cfg2.recovery_max_attempts == 2
    assert cfg2.direct_agy_enabled is False
    assert cfg2.direct_agy_polish_with_main is False
    assert cfg2.direct_agy_timeout_seconds == 300.0
    assert cfg2.direct_agy_admin_use_host is True
    assert cfg2.judge_model.systemone_url == "https://example.test/v1/systemone"
    assert cfg2.judge_model.proxy == "http://127.0.0.1:8118"
    assert cfg2.judge_model.bot_addressed_floor_score == 85


def test_evaluate_idle_systemone_and_bot_floor_boost():
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://opencode.ai/zen/go/v1/systemone"
        assert "User-Agent" in request.headers
        assert request.headers["Authorization"] == "Bearer test-key-not-real"
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        return httpx.Response(
            200,
            json={
                "model": "gemini-decision-2",
                "answers": {
                    "addressed_to": {"type": "choice", "choice": "bot", "confidence": 0.85},
                    "should_reply": {"type": "noul", "noul": 0.25},
                    "intent": {"type": "choice", "choice": "chat", "confidence": 0.92},
                    "route": {"type": "choice", "choice": "quick_chat", "confidence": 0.96},
                    "rel_1": {"type": "noul", "noul": 0.12},
                    "rel_2": {"type": "noul", "noul": 0.88},
                },
            },
        )

    async def _run():
        client = _make_mock_client(handler)
        judge = ProactiveJudge(_base_config(), http_client=client)
        delivered = [_make_entry(0, "知道啦，以后叫他 Bob", role="bot", sender_name="小诗")]
        undel = [
            _make_entry(1, "今晚吃啥"),
            _make_entry(2, "别叫他 Bob 了"),
            _make_entry(3, "叫他老王"),
        ]
        dec = await judge.evaluate("G1", delivered, undel, now=2000.0)
        assert dec.should_reply is True
        assert dec.score == 80  # boosted from 25 -> 80 because addressed_to=bot conf=0.85 >= 0.70
        assert dec.addressed_to == "bot"
        assert dec.intent == "chat"
        assert dec.route == "quick_chat"
        assert dec.route_confidence == 0.96
        assert dec.relevant_seqs == [2]
        assert dec.degraded is False
        assert "[bot_floor]" in dec.reason
        assert set(captured[0]["questions"].keys()) == {
            "addressed_to",
            "should_reply",
            "intent",
            "route",
            "rel_1",
            "rel_2",
        }
        await client.aclose()

    asyncio.run(_run())


def test_context_slicing_limits_without_any_character_truncation():
    captured_states: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_states.append(body["state"])
        return httpx.Response(
            200,
            json={
                "answers": {
                    "addressed_to": {"type": "choice", "choice": "group", "confidence": 0.8},
                    "should_reply": {"type": "noul", "noul": 0.1},
                    "intent": {"type": "choice", "choice": "chat", "confidence": 0.9},
                }
            },
        )

    async def _run():
        client = _make_mock_client(handler)
        judge = ProactiveJudge(_base_config(), http_client=client)
        long_history = "HIST_" + ("A" * 1500) + "_ENDHIST"
        long_latest = "LATEST_" + ("B" * 1500) + "_ENDLATEST"
        long_caption = "CAP_" + ("C" * 600) + "_ENDCAP"

        delivered = [_make_entry(i, f"hist-{i}" if i < 20 else long_history, role="user") for i in range(1, 21)]
        undel = [_make_entry(100 + i, f"undel-{i}") for i in range(1, 20)]
        undel.append(
            _make_entry(
                120,
                long_latest,
                cached_images=[{"caption": long_caption}],
            )
        )

        await judge.evaluate("G1", delivered, undel, now=2000.0)
        state = captured_states[0]
        # Only last 12 delivered (seq 9..20) and last 15 undelivered (seq 106..120)
        assert "hist-8" not in state
        assert "hist-9" in state
        assert "[#105 " not in state
        assert "[#106 " in state
        # Zero character truncation on history, latest message, and image caption
        assert long_history in state
        assert long_latest in state
        assert long_caption in state
        await client.aclose()

    asyncio.run(_run())


def test_evaluate_while_busy_direct_mention_vs_non_mention_and_no_truncation():
    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        rel = "new_topic" if "ignore" not in body["questions"]["relation"]["criteria"] else "followup"
        return httpx.Response(
            200,
            json={
                "answers": {
                    "relation": {"type": "choice", "choice": rel, "confidence": 0.96},
                    "intent": {"type": "choice", "choice": "task", "confidence": 0.95},
                    "rel_10": {"type": "noul", "noul": 0.80},
                }
            },
        )

    async def _run():
        client = _make_mock_client(handler)
        judge = ProactiveJudge(_base_config(), http_client=client)
        long_trigger = "TRIGGER_" + ("X" * 1200) + "_ENDTRIGGER"
        active = ActiveTurnContext(
            turn_id="t1",
            group_id="G1",
            msg_id="m1",
            speaker_id="U1",
            speaker_label="Owner",
            trigger_text=long_trigger,
            intent="task",
            started_at=1980.0,
        )
        prior = [_make_entry(10, "霜焰基础伤害砍了20%")]
        cur = _make_entry(11, "@小诗 顺便看下 20 级魔力消耗")

        # Direct mention: relation criteria must ONLY have followup & new_topic
        dec1 = await judge.evaluate_while_busy(
            "G1", active, [], prior, is_direct_mention=True, current_msg=cur, now=2000.0
        )
        assert dec1.relation == "new_topic"
        assert dec1.intent == "task"
        assert dec1.relevant_seqs == [10]
        assert dec1.degraded is False
        assert set(captured_payloads[0]["questions"]["relation"]["criteria"].keys()) == {
            "followup",
            "new_topic",
        }
        assert long_trigger in captured_payloads[0]["state"]

        # Non-mention: relation criteria must include followup, new_topic, ignore
        dec2 = await judge.evaluate_while_busy(
            "G1", active, [], prior + [cur], is_direct_mention=False, now=2000.0
        )
        assert dec2.relation == "followup"
        assert dec2.relevant_seqs == [10]
        assert set(captured_payloads[1]["questions"]["relation"]["criteria"].keys()) == {
            "followup",
            "new_topic",
            "ignore",
        }
        await client.aclose()

    asyncio.run(_run())


def test_classify_and_filter_and_classify_intent():
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        ans: dict[str, Any] = {
            "intent": {"type": "choice", "choice": "task", "confidence": 0.99},
        }
        if "rel_3" in body["questions"]:
            ans["rel_3"] = {"type": "noul", "noul": 0.91}
            ans["rel_4"] = {"type": "noul", "noul": 0.15}
        return httpx.Response(200, json={"answers": ans})

    async def _run():
        client = _make_mock_client(handler)
        judge = ProactiveJudge(_base_config(), http_client=client)
        intent_only = await judge.classify_intent("Alice", "查下明天天气", now=2000.0)
        assert intent_only == "task"
        assert list(calls[0]["questions"].keys()) == ["intent"]

        prior = [_make_entry(3, "霜焰蓝贴改动"), _make_entry(4, "今晚海底捞")]
        intent, seqs = await judge.classify_and_filter("G1", [], prior, "Owner", "帮我算算加强还是削弱", now=2000.0)
        assert intent == "task"
        assert seqs == [3]
        await client.aclose()

    asyncio.run(_run())


def test_circuit_breaker_and_all_four_degradation_paths():
    call_count = 0
    mode = {"status": 500}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if mode["status"] == 200:
            return httpx.Response(
                200,
                json={
                    "answers": {
                        "intent": {"type": "choice", "choice": "chat", "confidence": 0.95},
                    }
                },
            )
        return httpx.Response(mode["status"], text="upstream error")

    async def _run():
        client = _make_mock_client(handler)
        judge = ProactiveJudge(_base_config(), http_client=client)
        active = ActiveTurnContext("t1", "G1", "m1", "U1", "Owner", "查天气", intent="task", started_at=990.0)
        prior = [
            _make_entry(1, "old", ts=500.0),
            _make_entry(2, "recent-1", ts=950.0),
            _make_entry(3, "recent-2", ts=980.0),
        ]

        # 1) 3 consecutive 500s open circuit breaker
        d1 = await judge.evaluate("G1", [], [_make_entry(4, "hi", ts=1000.0)], now=1000.0)
        assert d1.should_reply is False and d1.degraded is True and d1.skipped_reason == "judge_degraded"
        assert judge.circuit_breaker_open(now=1000.0) is False

        b_non = await judge.evaluate_while_busy(
            "G1", active, [], [_make_entry(4, "hi", ts=1001.0)], is_direct_mention=False, now=1001.0
        )
        assert b_non.relation == "ignore" and b_non.degraded is True
        assert judge.consume_pending_recheck("G1") is True
        assert judge.circuit_breaker_open(now=1001.0) is False

        b_at = await judge.evaluate_while_busy(
            "G1", active, [], prior, is_direct_mention=True, current_msg="@小诗 新问题", now=1002.0
        )
        assert b_at.relation == "new_topic" and b_at.intent == "task" and b_at.degraded is True
        assert b_at.relevant_seqs == [2, 3]
        assert judge.circuit_breaker_open(now=1002.0) is True  # opened after 3rd failure
        assert call_count == 3

        # 2) While circuit is open (within 60s), zero HTTP requests are made; idle @ degrades safely
        intent, seqs = await judge.classify_and_filter("G1", [], prior, "Bob", "帮查下", now=1010.0)
        assert intent == "task"
        assert seqs == [2, 3]
        assert call_count == 3  # no HTTP call while open

        # 3) After 60s cooldown, half-open probe fails -> re-opens for 120s (exponential backoff)
        _ = await judge.classify_intent("Bob", "你好", now=1063.0)
        assert call_count == 4
        assert judge.circuit_breaker_open(now=1063.0 + 119.0) is True
        assert judge.circuit_breaker_open(now=1063.0 + 121.0) is False

        # 4) After 120s cooldown, half-open probe succeeds -> resets breaker
        mode["status"] = 200
        recovered = await judge.classify_intent("Bob", "你好", now=1063.0 + 125.0)
        assert recovered == "chat"
        assert judge.circuit_breaker_open(now=1063.0 + 126.0) is False

        # 5) HTTP 429 immediately trips breaker on first failure
        mode["status"] = 429
        _ = await judge.classify_intent("Bob", "你好", now=1300.0)
        assert judge.circuit_breaker_open(now=1301.0) is True
        await client.aclose()

    asyncio.run(_run())


def test_judge_eval_cases_json_has_idle_and_busy_cases():
    data = json.loads((REPO_ROOT / "tests" / "judge_eval_cases.json").read_text(encoding="utf-8"))
    assert len(data["cases"]) >= 15
    busy_ids = [c["id"] for c in data.get("busy_cases", [])]
    assert busy_ids == ["I01", "I02", "I03", "I04", "I05"]


def test_config_from_dict_accepts_frozen_mapping_proxy_and_tuples():
    frozen = types.MappingProxyType(
        {
            "enabled": True,
            "heat": 55,
            "bot_names": ("小诗", "Xiaoshi"),
            "queue_ack_text": "稍等回你",
            "recovery_enabled": False,
            "recovery_max_age_seconds": 900.0,
            "recovery_startup_delay_seconds": 8.0,
            "recovery_max_attempts": 3,
            "direct_agy_enabled": False,
            "direct_agy_polish_with_main": False,
            "direct_agy_timeout_seconds": 420.0,
            "direct_agy_admin_use_host": True,
            "vision_model": types.MappingProxyType({"model": "glm-5.3-flash", "tags": ("a", "b")}),
            "judge_model": types.MappingProxyType(
                {
                    "base_url": "https://opencode.ai/zen/go/v1",
                    "model": "gemini-decision-2",
                    "extra_headers": types.MappingProxyType({"x-opencode-session": "frozen-test"}),
                    "context": types.MappingProxyType(
                        {"max_delivered_messages": 12, "max_undelivered_messages": 15}
                    ),
                }
            ),
            "groups": types.MappingProxyType(
                {
                    "G_FROZEN": types.MappingProxyType(
                        {"enabled": True, "heat": 65, "smart_context_filter": True}
                    )
                }
            ),
        }
    )
    cfg = ProactiveConfig.from_dict(frozen)
    assert cfg.enabled is True
    assert cfg.heat == 55
    assert cfg.bot_names == ["小诗", "Xiaoshi"]
    assert cfg.queue_ack_text == "稍等回你"
    assert cfg.vision_model == {"model": "glm-5.3-flash", "tags": ["a", "b"]}
    assert isinstance(cfg.vision_model, dict)
    assert cfg.judge_model.extra_headers == {"x-opencode-session": "frozen-test"}
    assert cfg.groups["G_FROZEN"].heat == 65
    assert cfg.max_delivered_messages == 12
    assert cfg.max_undelivered_messages == 15
    assert cfg.recovery_enabled is False
    assert cfg.recovery_max_age_seconds == 900.0
    assert cfg.recovery_startup_delay_seconds == 8.0
    assert cfg.recovery_max_attempts == 3
    assert cfg.direct_agy_enabled is False
    assert cfg.direct_agy_polish_with_main is False
    assert cfg.direct_agy_timeout_seconds == 420.0
    assert cfg.direct_agy_admin_use_host is True


def test_classify_for_dispatch_three_way_routes_and_agy_prefix_and_degradation():
    calls: list[dict[str, Any]] = []
    mode = {"route": "agy_task", "intent": "task", "status": 200}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if mode["status"] != 200:
            return httpx.Response(mode["status"], text="boom")
        ans: dict[str, Any] = {
            "intent": {"type": "choice", "choice": mode["intent"], "confidence": 0.95},
            "route": {"type": "choice", "choice": mode["route"], "confidence": 0.97},
        }
        if "rel_5" in body["questions"]:
            ans["rel_5"] = {"type": "noul", "noul": 0.85}
            ans["rel_6"] = {"type": "noul", "noul": 0.10}
        return httpx.Response(200, json={"answers": ans})

    async def _run():
        client = _make_mock_client(handler)
        judge = ProactiveJudge(_base_config(), http_client=client)
        prior = [
            _make_entry(5, "PoE2 0.4.0 霜焰蓝贴改动", ts=1950.0),
            _make_entry(6, "今晚吃海底捞", ts=1980.0),
        ]

        # 1) agy_task with rel_seq in single SystemOne call
        r1 = await judge.classify_for_dispatch("G1", [], prior, "Owner", "帮我算算加强还是削弱", now=2000.0)
        assert isinstance(r1, RouteDecision)
        assert r1.route == "agy_task"
        assert r1.route_confidence == 0.97
        assert r1.intent == "task"
        assert r1.relevant_seqs == [5]
        assert r1.degraded is False
        assert set(calls[0]["questions"].keys()) == {"intent", "route", "rel_5", "rel_6"}
        assert set(calls[0]["questions"]["route"]["criteria"].keys()) == {
            "quick_chat",
            "agy_task",
            "hermes_native",
        }

        # 2) hermes_native
        mode.update({"route": "hermes_native", "intent": "task"})
        r2 = await judge.classify_for_dispatch("G1", [], [], "Owner", "帮我设明天9点提醒", now=2001.0)
        assert r2.route == "hermes_native"
        assert r2.route_confidence == 0.97
        assert r2.relevant_seqs == []

        # 3) quick_chat
        mode.update({"route": "quick_chat", "intent": "chat"})
        r3 = await judge.classify_for_dispatch("G1", [], [], "Carol", "今晚吃啥好呀", now=2002.0)
        assert r3.route == "quick_chat"
        assert r3.intent == "chat"

        # 4) Explicit /agy prefix with no prior -> zero HTTP call, forces agy_task
        prev_calls = len(calls)
        r4 = await judge.classify_for_dispatch("G1", [], [], "Bob", "/agy 查猎首价格", now=2003.0)
        assert len(calls) == prev_calls
        assert r4.route == "agy_task"
        assert r4.route_confidence == 1.0
        assert r4.intent == "task"
        assert r4.degraded is False

        # 5) SystemOne degradation -> normal @ defaults to quick_chat; /agy prefix still forces agy_task
        mode["status"] = 500
        r5 = await judge.classify_for_dispatch("G1", [], prior, "Bob", "帮我查猎首", now=2004.0)
        assert r5.degraded is True
        assert r5.route == "quick_chat"
        assert r5.route_confidence == 0.0
        assert r5.relevant_seqs == [5, 6]

        r6 = await judge.classify_for_dispatch("G1", [], prior, "Bob", "/agy 帮我查猎首", now=2005.0)
        assert r6.degraded is True
        assert r6.route == "agy_task"
        assert r6.route_confidence == 1.0
        assert r6.relevant_seqs == [5, 6]

        # 6) Busy evaluate_while_busy also parses route and honors /agy prefix on degradation
        active = ActiveTurnContext("t1", "G1", "m1", "U1", "Owner", "查天气", intent="task", started_at=1990.0)
        b_deg = await judge.evaluate_while_busy(
            "G1", active, [], prior, is_direct_mention=True, current_msg="/agy 查镜子价格", now=2006.0
        )
        assert b_deg.degraded is True
        assert b_deg.relation == "new_topic"
        assert b_deg.route == "agy_task"
        assert b_deg.route_confidence == 1.0

        await client.aclose()

    asyncio.run(_run())


