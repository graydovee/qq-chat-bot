"""Unit tests for qq-chat-bot enhanced features:
- GroupWindowStore (TTL, max_messages, anti-duplication high-water mark, persistence)
- ReplyLimiter (passive TTL/cap -> proactive fallback, proactive QPM guard)
- ProactiveJudge (heat 0-100 mapping, on/off short-circuit, Judge JSON parsing,
  back-to-back conversation with cooldown=0, per-minute cap, runtime persistence)
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from unittest import mock

import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load_pkg_module(mod_name: str):
    """Import modules from qq-chat-bot under a clean synthetic package name."""
    pkg = "qq_chat_bot_testpkg"
    if pkg not in sys.modules:
        import types
        p = types.ModuleType(pkg)
        p.__path__ = [str(ROOT)]
        sys.modules[pkg] = p
    full = f"{pkg}.{mod_name}"
    if full in sys.modules:
        return sys.modules[full]
    spec = importlib.util.spec_from_file_location(full, ROOT / f"{mod_name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full] = mod
    spec.loader.exec_module(mod)
    return mod


gw_mod = _load_pkg_module("group_window")
rl_mod = _load_pkg_module("reply_limiter")
pj_mod = _load_pkg_module("proactive_judge")

GroupWindowStore = gw_mod.GroupWindowStore
ReplyLimiter = rl_mod.ReplyLimiter
ProactiveConfig = pj_mod.ProactiveConfig
ProactiveJudge = pj_mod.ProactiveJudge
heat_to_threshold = pj_mod.heat_to_threshold
_parse_judge_json = pj_mod._parse_judge_json


# ── GroupWindowStore tests ──


class TestGroupWindowStore:
    def test_anti_duplication_high_water_mark(self):
        store = GroupWindowStore(max_messages=20, ttl_seconds=1800)
        t0 = 1000.0
        store.record_message("g1", "u1", "M1", msg_id="id1", ts=t0)
        store.record_message("g1", "u2", "M2", msg_id="id2", ts=t0 + 1)
        store.record_message("g1", "u1", "M3", msg_id="id3", ts=t0 + 2)

        # First consumption (triggered by id3): should return ONLY M1, M2
        batch1 = store.consume_for_main("g1", exclude_msg_id="id3", now=t0 + 3)
        assert [e.content for e in batch1] == ["M1", "M2"]

        # Immediate second consumption without new messages: MUST be empty
        assert store.consume_for_main("g1", now=t0 + 4) == []

        # Bot reply recorded: visible to Judge, NEVER returned to main
        store.record_message("g1", "bot", "小诗回复1", role="bot", ts=t0 + 5)

        # New group messages M4, M5 arrive
        store.record_message("g1", "u2", "M4", msg_id="id4", ts=t0 + 6)
        store.record_message("g1", "u1", "M5", msg_id="id5", ts=t0 + 7)

        # Judge view sees delivered (M1..M3 + bot) AND undelivered (M4, M5)
        delivered, undelivered = store.get_judge_view("g1", now=t0 + 8)
        assert [e.content for e in delivered] == ["M1", "M2", "M3"]
        assert [e.content for e in undelivered] == ["小诗回复1", "M4", "M5"]

        # Second consumption (triggered by id5): ONLY M4 (M1..M3 NOT repeated, bot reply NOT included)
        batch2 = store.consume_for_main("g1", exclude_msg_id="id5", now=t0 + 9)
        assert [e.content for e in batch2] == ["M4"]

    def test_ttl_and_max_messages_pruning(self):
        store = GroupWindowStore(max_messages=3, ttl_seconds=60)
        store.record_message("g1", "u1", "old", msg_id="m0", ts=100.0)
        store.record_message("g1", "u1", "a", msg_id="m1", ts=200.0)
        store.record_message("g1", "u1", "b", msg_id="m2", ts=210.0)
        store.record_message("g1", "u1", "c", msg_id="m3", ts=220.0)
        store.record_message("g1", "u1", "d", msg_id="m4", ts=230.0)

        recent = store.peek_recent("g1", now=235.0)
        assert [e.content for e in recent] == ["b", "c", "d"]

        # After TTL expires for b (210 < 275-60=215)
        recent2 = store.peek_recent("g1", now=275.0)
        assert [e.content for e in recent2] == ["c", "d"]

    def test_msg_id_deduplication_and_persistence(self, tmp_path):
        p = tmp_path / "windows.json"
        store1 = GroupWindowStore(max_messages=10, ttl_seconds=3600, persist_path=p)
        now = 1_796_900_000.0
        store1.record_message("g1", "u1", "hello", msg_id="dup1", ts=now)
        store1.record_message("g1", "u1", "hello", msg_id="dup1", ts=now + 1)
        assert len(store1.peek_recent("g1", now=now + 2)) == 1
        store1.consume_for_main("g1", now=now + 2)

        # Reload from disk (simulate gateway restart)
        with mock.patch("time.time", return_value=now + 10):
            store2 = GroupWindowStore(max_messages=10, ttl_seconds=3600, persist_path=p)
        assert store2.consume_for_main("g1", now=now + 11) == []
        store2.record_message("g1", "u2", "after-restart", msg_id="m2", ts=now + 12)
        got = store2.consume_for_main("g1", now=now + 13)
        assert [e.content for e in got] == ["after-restart"]


# ── ReplyLimiter tests ──


class TestReplyLimiter:
    def test_passive_cap_and_ttl_fallback(self):
        rl = ReplyLimiter(passive_ttl_seconds=100, passive_max_replies=2)
        rl.note_inbound("msg1", now=1000.0)
        assert rl.resolve_reply_to("msg1", now=1010.0) == ("msg1", None)
        assert rl.resolve_reply_to("msg1", now=1020.0) == ("msg1", None)
        # 3rd reply exceeds cap -> falls back to proactive (None)
        eff, reason = rl.resolve_reply_to("msg1", now=1030.0)
        assert eff is None and "limit" in (reason or "")

        # Expired msg_id -> falls back to proactive (None)
        rl.note_inbound("msg2", now=1000.0)
        eff2, reason2 = rl.resolve_reply_to("msg2", now=1200.0)
        assert eff2 is None and "expired" in (reason2 or "")

    def test_proactive_qpm_guard(self):
        rl = ReplyLimiter(proactive_qpm_per_group=2)
        assert rl.allow_proactive_send("g1", now=100.0) is True
        assert rl.allow_proactive_send("g1", now=110.0) is True
        assert rl.allow_proactive_send("g1", now=120.0) is False
        assert rl.allow_proactive_send("g1", now=165.0) is True


# ── ProactiveJudge tests ──


class TestProactiveJudge:
    def test_heat_to_threshold(self):
        assert heat_to_threshold(0) == 101
        assert heat_to_threshold(1) == 95
        assert heat_to_threshold(30) == 70
        assert heat_to_threshold(50) == 50
        assert heat_to_threshold(80) == 20
        assert heat_to_threshold(100) == 5

    def test_parse_judge_json(self):
        assert _parse_judge_json('{"score": 82, "reason": "在问小诗", "reply_hint": "简短回答"}') == (82, "在问小诗", "简短回答")
        s, r, _ = _parse_judge_json('```json\n{"score": 45, "reason": "闲聊"}\n```')
        assert s == 45 and r == "闲聊"
        assert _parse_judge_json("garbage")[0] == 0

    def test_disabled_or_heat_zero_makes_zero_llm_calls(self):
        called = False

        def handler(request):
            nonlocal called
            called = True
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"score": 99}'}}]})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        cfg = ProactiveConfig(enabled=False, heat=50)
        judge = ProactiveJudge(cfg, http_client=client)
        store = GroupWindowStore()
        store.record_message("g1", "u1", "小诗在吗", msg_id="m1")
        deliv, undeliv = store.get_judge_view("g1")

        dec = asyncio.run(judge.evaluate("g1", deliv, undeliv))
        assert dec.should_reply is False and dec.skipped_reason == "proactive_disabled"
        assert called is False

        judge.set_enabled(True, group_id="g1")
        judge.set_heat(0, group_id="g1")
        dec2 = asyncio.run(judge.evaluate("g1", deliv, undeliv))
        assert dec2.should_reply is False and dec2.skipped_reason == "heat_zero"
        assert called is False
        asyncio.run(client.aclose())

    def test_judge_heat_threshold_and_zero_cooldown_followup(self, tmp_path):
        scores = iter([65, 85, 85])

        def handler(request):
            sc = next(scores)
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": json.dumps({"score": sc, "reason": "ok", "reply_hint": "接一句"})}}]},
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        cfg = ProactiveConfig.from_dict({
            "enabled": True,
            "heat": 30,  # threshold = 70
            "cooldown_seconds": 0,
            "max_proactive_per_minute": 2,
            "judge_model": {"api_key": "test-key", "model": "deepseek-v4.1-flash"},
        })
        rt_path = tmp_path / "runtime.json"
        judge = ProactiveJudge(cfg, runtime_state_path=rt_path, http_client=client)
        store = GroupWindowStore()
        store.record_message("g1", "u1", "聊聊架构", msg_id="m1", ts=1000.0)
        deliv, undeliv = store.get_judge_view("g1", now=1001.0)

        # score=65 < threshold=70 -> no reply
        d1 = asyncio.run(judge.evaluate("g1", deliv, undeliv, now=1001.0))
        assert d1.should_reply is False and d1.score == 65

        # score=85 >= 70 -> reply!
        d2 = asyncio.run(judge.evaluate("g1", deliv, undeliv, now=1005.0))
        assert d2.should_reply is True and d2.score == 85

        # 3 seconds later with cooldown_seconds=0: back-to-back follow-up still replies!
        d3 = asyncio.run(judge.evaluate("g1", deliv, undeliv, now=1008.0))
        assert d3.should_reply is True

        # 3rd reply within 60s hits max_proactive_per_minute=2 safety cap
        d4 = asyncio.run(judge.evaluate("g1", deliv, undeliv, now=1010.0))
        assert d4.should_reply is False and d4.skipped_reason == "per_minute_cap"

        # Runtime overrides persist across restart
        judge.set_heat(75, group_id="g1")
        judge2 = ProactiveJudge(cfg, runtime_state_path=rt_path)
        assert judge2.effective_heat("g1") == 75
        asyncio.run(client.aclose())
