"""Unit tests for qq-chat-bot features:
- GroupWindowStore (TTL, max_messages, anti-duplication high-water mark, persistence)
- ReplyLimiter (passive TTL/cap -> proactive fallback, proactive QPM guard)
- PermissionManager (sandbox modes, agy bridge, subagent pinning, turn-level monotonic least-privilege)
- QQTransport busy routing (topic-aware followup interrupt vs new_topic FIFO queue, queue_ack_text,
  same-sender merge, non-@ silent recheck, control command bypass, mid-turn send no premature unlock)
- Humanize & ImageDescriber
- hermes_sdk Plugin + TestHost integration (runs full TestHost when hermes_sdk is installed)
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import types
from pathlib import Path
from unittest import mock

import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load_pkg_module(mod_name: str):
    """Import modules from qq-chat-bot under a clean synthetic package name."""
    pkg = "qq_chat_bot_testpkg"
    if pkg not in sys.modules:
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
perm_mod = _load_pkg_module("permissions")
hum_mod = _load_pkg_module("humanize")
img_mod = _load_pkg_module("image_describer")
agent_runner_mod = _load_pkg_module("agent_runner")
agy_mod = _load_pkg_module("agy_runner")
tools_mod = _load_pkg_module("tools")
adapter_mod = _load_pkg_module("adapter")

GroupWindowStore = gw_mod.GroupWindowStore
ReplyLimiter = rl_mod.ReplyLimiter
ProactiveConfig = pj_mod.ProactiveConfig
ProactiveJudge = pj_mod.ProactiveJudge
ActiveTurnContext = pj_mod.ActiveTurnContext
BusyRelationDecision = pj_mod.BusyRelationDecision
RouteDecision = pj_mod.RouteDecision
heat_to_threshold = pj_mod.heat_to_threshold
AgentRunResult = agent_runner_mod.AgentRunResult
ExternalAgentRunner = agent_runner_mod.ExternalAgentRunner
WarmSessionRecord = agent_runner_mod.WarmSessionRecord
register_agent_runner = agent_runner_mod.register_agent_runner
unregister_agent_runner = agent_runner_mod.unregister_agent_runner
create_agent_runner = agent_runner_mod.create_agent_runner
AgyAgentRunner = agy_mod.AgyAgentRunner
AgyRunner = agy_mod.AgyRunner
AgyRunResult = agy_mod.AgyRunResult
PermissionManager = perm_mod.PermissionManager
extract_member_key = perm_mod.extract_member_key
split_chat_reply = hum_mod.split_chat_reply
compute_typing_delay = hum_mod.compute_typing_delay
VisionModelConfig = img_mod.VisionModelConfig
ImageDescriber = img_mod.ImageDescriber
QQTransport = adapter_mod.QQTransport
PlatformSettings = adapter_mod.PlatformSettings
Outbound = adapter_mod.Outbound
Receipt = adapter_mod.Receipt


# ── GroupWindowStore tests ──


class TestGroupWindowStore:
    def test_anti_duplication_high_water_mark(self):
        store = GroupWindowStore(max_messages=20, ttl_seconds=1800)
        t0 = 1000.0
        store.record_message("g1", "u1", "M1", msg_id="id1", ts=t0)
        store.record_message("g1", "u2", "M2", msg_id="id2", ts=t0 + 1)
        store.record_message("g1", "u1", "M3", msg_id="id3", ts=t0 + 2)

        batch1 = store.consume_for_main("g1", exclude_msg_id="id3", now=t0 + 3)
        assert [e.content for e in batch1] == ["M1", "M2"]
        assert store.consume_for_main("g1", now=t0 + 4) == []

        store.record_message("g1", "bot", "小诗回复1", role="bot", ts=t0 + 5)
        store.record_message("g1", "u2", "M4", msg_id="id4", ts=t0 + 6)
        store.record_message("g1", "u1", "M5", msg_id="id5", ts=t0 + 7)

        delivered, undelivered = store.get_judge_view("g1", now=t0 + 8)
        assert [e.content for e in delivered] == ["M1", "M2", "M3", "小诗回复1"]
        assert [e.content for e in undelivered] == ["M4", "M5"]

        batch2 = store.consume_for_main("g1", exclude_msg_id="id5", now=t0 + 9)
        assert [e.content for e in batch2] == ["M4"]

    def test_ttl_and_max_messages_pruning(self):
        store = GroupWindowStore(max_messages=3, ttl_seconds=60)
        store.record_message("g1", "u1", "old", msg_id="m0", ts=100.0)
        store.record_message("g1", "u1", "a", msg_id="m1", ts=200.0)
        store.record_message("g1", "u1", "b", msg_id="m2", ts=210.0)
        store.record_message("g1", "u1", "c", msg_id="m3", ts=220.0)
        store.record_message("g1", "u1", "d", msg_id="m4", ts=230.0)

        assert [e.content for e in store.peek_recent("g1", now=235.0)] == ["b", "c", "d"]
        assert [e.content for e in store.peek_recent("g1", now=275.0)] == ["c", "d"]

    def test_selective_consume_keeps_unselected_unread_and_dedups(self, tmp_path):
        store = GroupWindowStore(max_messages=20, ttl_seconds=1800, persist_path=tmp_path / "win.json")
        store.record_message("g1", "USER_AAA111", "今晚去吃火锅吗", msg_id="m1", ts=1000.0, sender_name="群友A")
        store.record_message("g1", "USER_BBB222", "1.0 蓝贴霜焰加强了", msg_id="m2", ts=1010.0, sender_name="Owner")
        store.record_message("g1", "USER_AAA111", "七点半门口见", msg_id="m3", ts=1020.0, sender_name="群友A")
        store.record_message("g1", "USER_BBB222", "小诗帮我分析下霜焰", msg_id="m4", ts=1030.0, sender_name="Owner")

        picked = store.consume_for_main("g1", exclude_msg_id="m4", selected_seqs=[2], now=1035.0)
        assert [e.seq for e in picked] == [2]

        delivered, undelivered = store.get_judge_view("g1", now=1040.0)
        assert [e.seq for e in delivered] == [2, 4]
        assert [e.seq for e in undelivered] == [1, 3]

        store.record_message("g1", "USER_AAA111", "小诗推荐个火锅店", msg_id="m5", ts=1050.0, sender_name="群友A")
        picked2 = store.consume_for_main("g1", exclude_msg_id="m5", selected_seqs=[1, 2, 3], now=1055.0)
        assert [e.seq for e in picked2] == [1, 3]


# ── ReplyLimiter tests ──


class TestReplyLimiter:
    def test_passive_cap_and_ttl_fallback(self):
        rl = ReplyLimiter(passive_ttl_seconds=100, passive_max_replies=2)
        rl.note_inbound("msg1", now=1000.0)
        assert rl.resolve_reply_to("msg1", now=1010.0) == ("msg1", None)
        assert rl.resolve_reply_to("msg1", now=1020.0) == ("msg1", None)
        eff, reason = rl.resolve_reply_to("msg1", now=1030.0)
        assert eff is None and "limit" in (reason or "")

        rl.note_inbound("msg2", now=1000.0)
        eff2, reason2 = rl.resolve_reply_to("msg2", now=1200.0)
        assert eff2 is None and "expired" in (reason2 or "")

    def test_proactive_qpm_guard(self):
        rl = ReplyLimiter(proactive_qpm_per_group=2)
        assert rl.allow_proactive_send("g1", now=100.0) is True
        assert rl.allow_proactive_send("g1", now=110.0) is True
        assert rl.allow_proactive_send("g1", now=120.0) is False
        assert rl.allow_proactive_send("g1", now=165.0) is True


# ── PermissionManager & Turn-level Monotonic Least-Privilege tests ──


class TestPermissionManager:
    def test_extract_member_key_accepts_mention_and_openid_only(self):
        assert extract_member_key("<@USER_000000000000000000000000000002>") == "USER_000000000000000000000000000002"
        assert extract_member_key("<@!USER_000000000000000000000000000001>") == "USER_000000000000000000000000000001"
        assert extract_member_key("000001") == "000001"
        assert extract_member_key("张三") is None
        assert extract_member_key("ab") is None

    def test_sandbox_modes_and_admin_grant_revoke(self, tmp_path):
        sb_dir = tmp_path / "sandbox"
        sb_dir.mkdir()
        skills_dir = tmp_path / "skills"
        skills_dir.mkdir()
        (skills_dir / "poe2").mkdir()
        state_path = tmp_path / "perms.json"

        pm = PermissionManager(
            super_admins=["USER_000000000000000000000000000001"],
            default_mode="sandbox",
            sandbox_container="qq-sandbox",
            sandbox_workdir=sb_dir,
            skills_dir=skills_dir,
            docker_cmd=["docker"],
            state_path=state_path,
        )

        pm.bind_group_turn("G1", "USER_000000000000000000000000000001", session_id="s1")
        assert pm.evaluate_tool_call("terminal", {"command": "whoami"}, session_id="s1") is None

        pm.bind_group_turn("G1", "AAAABBBBCCCC11112222333344445555", session_id="s1")
        mod = pm.evaluate_tool_call("terminal", {"command": "echo hi; cat /etc/passwd"}, session_id="s1")
        assert mod is not None and mod["action"] == "modify"
        assert "docker exec -i -w /workspace qq-sandbox bash -lc 'echo hi; cat /etc/passwd'" == mod["args"]["command"]

        assert pm.evaluate_tool_call("read_file", {"path": str(sb_dir / "a.txt")}, session_id="s1") is None
        assert pm.evaluate_tool_call("read_file", {"path": str(skills_dir / "poe2" / "SKILL.md")}, session_id="s1") is None
        assert pm.evaluate_tool_call("read_file", {"path": "/home/ubuntu/.hermes/.env"}, session_id="s1")["action"] == "block"
        assert pm.evaluate_tool_call("execute_code", {"code": "print(1)"}, session_id="s1")["action"] == "block"

        pm.grant_admin("<@AAAABBBBCCCC11112222333344445555>", group_id="G1")
        assert pm.evaluate_tool_call("terminal", {"command": "id"}, session_id="s1") is None

        _, removed = pm.revoke_admin("445555", group_id="G1")
        assert removed is True
        assert pm.is_admin("AAAABBBBCCCC11112222333344445555", group_id="G1") is False

    def test_turn_level_monotonic_least_privilege_bidirectional(self, tmp_path):
        """Bidirectional mixed-actor protection:
        1. Owner starts turn -> ordinary followup joins -> IMMEDIATELY downgrades to sandbox.
        2. Ordinary starts turn -> owner followup joins -> STAYS sandbox (no escalation).
        3. Subagent spawned during mixed turn stays pinned even after turn ends and owner starts a new turn.
        4. clear_turn_actors / clear_turn_actors_for_session resets cleanly for the next owner turn.
        """
        sb_dir = tmp_path / "sandbox"
        sb_dir.mkdir()
        skills_dir = tmp_path / "skills"
        skills_dir.mkdir()
        owner = "OWNER_000000000000000000000001"
        member = "MEMBER_00000000000000000000002"

        pm = PermissionManager(
            super_admins=[owner],
            default_mode="sandbox",
            sandbox_container="qq-sandbox",
            sandbox_workdir=sb_dir,
            skills_dir=skills_dir,
            docker_cmd=["docker"],
        )

        # Case 1: Owner starts -> host allowed -> ordinary member followup joins -> sandboxed!
        pm.reset_turn_actors("G1", owner, session_id="s_group")
        assert pm.evaluate_tool_call("terminal", {"command": "whoami"}, session_id="s_group") is None
        assert pm.evaluate_tool_call("cronjob_manage", {}, session_id="s_group") is None

        pm.add_turn_actor("G1", member, session_id="s_group")
        assert pm.get_turn_actors("G1") == frozenset({owner, member})
        mod = pm.evaluate_tool_call("terminal", {"command": "whoami"}, session_id="s_group")
        assert mod is not None and mod["action"] == "modify"
        assert "qq-sandbox" in mod["args"]["command"]
        assert pm.evaluate_tool_call("cronjob_manage", {}, session_id="s_group")["action"] == "block"

        # Spawn subagent during mixed turn -> pinned to least-privilege
        pm.inherit_subagent("s_group", "child_mixed")

        # Turn finishes -> cleared -> new owner-only turn regains host privileges
        pm.clear_turn_actors_for_session("s_group")
        assert pm.get_turn_actors("G1") == frozenset()
        pm.reset_turn_actors("G1", owner, session_id="s_group")
        assert pm.evaluate_tool_call("terminal", {"command": "whoami"}, session_id="s_group") is None
        # Subagent from mixed turn STILL sandboxed!
        assert pm.evaluate_tool_call("cronjob_manage", {}, session_id="child_mixed")["action"] == "block"

        # Case 2: Ordinary starts -> owner followup joins -> MUST NOT escalate to host!
        pm.reset_turn_actors("G1", member, session_id="s_group")
        assert pm.evaluate_tool_call("cronjob_manage", {}, session_id="s_group")["action"] == "block"
        pm.add_turn_actor("G1", owner, session_id="s_group")
        assert pm.get_turn_actors("G1") == frozenset({member, owner})
        assert pm.evaluate_tool_call("cronjob_manage", {}, session_id="s_group")["action"] == "block"
        mod2 = pm.evaluate_tool_call("terminal", {"command": "id"}, session_id="s_group")
        assert mod2 is not None and mod2["action"] == "modify"

        # Case 3: Clearing a pinned child session does NOT clear parent group's active turn
        pm.clear_turn_actors_for_session("child_mixed")
        assert pm.get_turn_actors("G1") == frozenset({member, owner})


# ── QQTransport Busy Routing & Queue tests ──


def _make_transport(tmp_path: Path, *, proactive_extra: dict | None = None) -> tuple[QQTransport, list, list]:
    dispatched: list = []
    sent_texts: list[tuple[str, str, str | None]] = []

    p_cfg = {
        "enabled": True,
        "heat": 50,
        "debounce_seconds": 0.01,
        "busy_debounce_seconds": 0.01,
        "queue_ack_text": "收到，手上任务做完回你",
        "smart_context_filter": False,
        "judge_model": {"api_key": "test-key", "model": "gemini-decision-2"},
    }
    if proactive_extra:
        p_cfg.update(proactive_extra)

    settings = PlatformSettings(
        enabled=True,
        extra={
            "app_id": "1900000001",
            "client_secret": "secret",
            "group_policy": "allowlist",
            "group_allow_from": ["G1"],
            "super_admins": ["OWNER_000001"],
            "group_window": {"enabled": True, "max_messages": 20, "persist": False},
            "proactive": p_cfg,
            "permissions": {"default_mode": "sandbox", "sandbox_workdir": str(tmp_path / "sb")},
        },
    )

    class _FakeState:
        data_dir = tmp_path

    class _FakeServices:
        state = _FakeState()
        profiles = None
        secrets = None

    transport = QQTransport(settings, services=_FakeServices())

    async def fake_dispatch(inbound):
        dispatched.append(inbound)

    async def fake_send_group_text(group_id, content, reply_to=None, keyboard=None, *, force_quote=False):
        del keyboard
        sent_texts.append((group_id, content, reply_to, force_quote))
        return Receipt(success=True, message_id=f"sent_{len(sent_texts)}")

    transport._dispatch = fake_dispatch
    transport._running = True
    transport._ws = types.SimpleNamespace(closed=False, close=mock.AsyncMock())
    transport._send_group_text = fake_send_group_text  # type: ignore[method-assign]
    return transport, dispatched, sent_texts


class TestQQTransportBusyRouting:
    def test_busy_at_followup_interrupts_and_downgrades_permissions(self, tmp_path):
        transport, dispatched, sent_texts = _make_transport(tmp_path)

        async def _run():
            # 1. Owner starts an idle @-mention turn
            await transport._handle_group_message(
                {"group_openid": "G1"}, "m1", "<@!1900000001> 查一下服务器状态",
                {"member_openid": "OWNER_000001"}, "2026-12-28T12:00:00Z",
            )
            assert len(dispatched) == 1
            assert "G1" in transport._active_turns
            assert transport.permissions.get_turn_actors("G1") == frozenset({"OWNER_000001"})

            # 2. Ordinary member sends a followup @-mention while busy -> Judge returns "followup"
            transport.proactive_judge.evaluate_while_busy = mock.AsyncMock(
                return_value=BusyRelationDecision(
                    relation="followup", confidence=0.96, intent="task", relevant_seqs=[], reason="追问补充"
                )
            )
            await transport._handle_group_message(
                {"group_openid": "G1"}, "m2", "<@!1900000001> 顺便把内存占用也看下",
                {"member_openid": "MEMBER_000002"}, "2026-12-28T12:00:05Z",
            )
            # Dispatched immediately (interrupts/redirects in Hermes), no queue ack sent
            assert len(dispatched) == 2
            assert len(sent_texts) == 0
            assert "G1" not in transport._queued_group_turns
            # Monotonic least-privilege: both owner and member are now turn_actors -> sandboxed!
            assert transport.permissions.get_turn_actors("G1") == frozenset({"OWNER_000001", "MEMBER_000002"})
            assert transport.permissions.effective_actors_are_admin("G1", transport.permissions.get_turn_actors("G1")) is False

        asyncio.run(_run())

    def test_busy_at_new_topic_queues_acks_merges_and_drains_on_processing_finished(self, tmp_path):
        transport, dispatched, sent_texts = _make_transport(tmp_path)

        async def _run():
            # 1. Owner starts active turn
            await transport._handle_group_message(
                {"group_openid": "G1"}, "m1", "<@!1900000001> 查一下猎首价格",
                {"member_openid": "OWNER_000001"}, "2026-12-28T12:00:00Z",
            )
            assert len(dispatched) == 1

            # 2. Member B asks a different topic -> Judge returns "new_topic"
            transport.proactive_judge.evaluate_while_busy = mock.AsyncMock(
                return_value=BusyRelationDecision(
                    relation="new_topic", confidence=0.95, intent="chat", relevant_seqs=[], reason="无关新话题"
                )
            )
            await transport._handle_group_message(
                {"group_openid": "G1"}, "m2", "<@!1900000001> 晚饭吃什么好",
                {"member_openid": "MEMBER_000002"}, "2026-12-28T12:00:05Z",
            )
            # NOT dispatched to Hermes yet! Enqueued + ack sent!
            assert len(dispatched) == 1
            assert len(transport._queued_group_turns["G1"]) == 1
            assert len(sent_texts) == 1
            assert sent_texts[0][1] == "收到，手上任务做完回你"
            assert sent_texts[0][2] == "m2"
            assert sent_texts[0][3] is True
            # Queue ack MUST NOT unlock busy state!
            assert "G1" in transport._active_turns

            # 3. Same Member B sends another @ while still queued -> merged, no duplicate ack!
            await transport._handle_group_message(
                {"group_openid": "G1"}, "m3", "<@!1900000001> 我想吃日料",
                {"member_openid": "MEMBER_000002"}, "2026-12-28T12:00:08Z",
            )
            assert len(transport._queued_group_turns["G1"]) == 1
            assert "我想吃日料" in transport._queued_group_turns["G1"][0].clean_text
            assert len(sent_texts) == 1

            # 4. Mid-turn send() MUST NOT prematurely unlock busy state or drain queue!
            await transport.send(Outbound(chat_id="G1", text="正在帮你查...", interim=False))
            assert len(dispatched) == 1
            assert "G1" in transport._active_turns
            assert len(transport._queued_group_turns["G1"]) == 1

            # 5. processing_finished fires -> clears old turn, drains queued turn with Member B's speaker!
            await transport.processing_finished("G1", "m1", "success")
            assert len(dispatched) == 2
            assert "G1" not in transport._queued_group_turns
            assert transport.permissions.get_turn_actors("G1") == frozenset({"MEMBER_000002"})
            assert "我想吃日料" in dispatched[1].text

        asyncio.run(_run())

    def test_control_commands_bypass_busy_judge_and_queue(self, tmp_path):
        transport, dispatched, sent_texts = _make_transport(tmp_path)

        async def _run():
            await transport._handle_group_message(
                {"group_openid": "G1"}, "m1", "<@!1900000001> 跑个长任务",
                {"member_openid": "OWNER_000001"}, "2026-12-28T12:00:00Z",
            )
            judge_spy = mock.AsyncMock()
            transport.proactive_judge.evaluate_while_busy = judge_spy

            for idx, cmd in enumerate(("/stop", "/qq-perm status", "/btw 顺便问一句"), start=2):
                await transport._handle_group_message(
                    {"group_openid": "G1"}, f"m{idx}", f"<@!1900000001> {cmd}",
                    {"member_openid": "OWNER_000001"}, "2026-12-28T12:00:05Z",
                )

            assert judge_spy.await_count == 0
            assert len(dispatched) == 4
            assert len(sent_texts) == 0

        asyncio.run(_run())

    def test_busy_non_at_new_topic_is_silent_and_rechecks_after_finish(self, tmp_path):
        transport, dispatched, sent_texts = _make_transport(tmp_path)

        async def _run():
            await transport._handle_group_message(
                {"group_openid": "G1"}, "m1", "<@!1900000001> 查下装备",
                {"member_openid": "OWNER_000001"}, "2026-12-28T12:00:00Z",
            )
            # Non-@ message arrives while busy
            transport.group_window.record_message("G1", "MEMBER_000002", "小诗今晚有空吗", msg_id="m2", sender_name="群友B")
            transport._latest_group_event["G1"] = {
                "d": {"group_openid": "G1"}, "msg_id": "m2", "content": "小诗今晚有空吗",
                "member": "MEMBER_000002", "timestamp": "2026-12-28T12:00:05Z",
            }
            transport.proactive_judge.evaluate_while_busy = mock.AsyncMock(
                return_value=BusyRelationDecision(
                    relation="new_topic", confidence=0.92, intent="chat", relevant_seqs=[], reason="新闲聊"
                )
            )
            await transport._run_proactive_judge("G1")

            # Silent: NO dispatch, NO ack, pending_recheck marked!
            assert len(dispatched) == 1
            assert len(sent_texts) == 0
            assert transport.proactive_judge.consume_pending_recheck("G1") is True

        asyncio.run(_run())

    def test_frozen_mapping_proxy_extra_is_recursively_thawed(self, tmp_path):
        """Real hermes_sdk PlatformSettings freezes extra into MappingProxyType + tuple."""
        from types import MappingProxyType

        frozen_extra = MappingProxyType({
            "app_id": "1900000001",
            "client_secret": "secret",
            "group_policy": "allowlist",
            "group_allow_from": ("G1",),
            "super_admins": ("OWNER_000001",),
            "group_window": MappingProxyType({"enabled": True, "max_messages": 25, "persist": False}),
            "proactive": MappingProxyType({
                "enabled": True,
                "heat": 55,
                "queue_ack_text": "稍等马上回你",
                "bot_names": ("小诗",),
                "judge_model": MappingProxyType({"model": "gemini-decision-2", "api_key": "k"}),
                "groups": MappingProxyType({"G1": MappingProxyType({"enabled": True, "heat": 60})}),
            }),
            "member_aliases": MappingProxyType({"OWNER_000001": "主人"}),
            "permissions": MappingProxyType({"default_mode": "strict-sandbox"}),
        })
        settings = PlatformSettings(enabled=True, extra=frozen_extra)  # type: ignore[arg-type]

        class _FakeState:
            data_dir = tmp_path

        class _FakeServices:
            state = _FakeState()
            profiles = None
            secrets = None

        t = QQTransport(settings, services=_FakeServices())
        assert t.group_window.max_messages == 25
        assert t.proactive_judge.effective_enabled("G1") is True
        assert t.proactive_judge.effective_heat("G1") == 60
        assert t.proactive_judge.config.queue_ack_text == "稍等马上回你"
        assert t.list_member_aliases().get("OWNER_000001") == "主人"
        assert t.permissions.effective_default_mode() == "strict-sandbox"

    def test_queue_ack_sends_message_reference_quote_and_keeps_busy(self, tmp_path):
        """Queue ack must include QQ message_reference quoting the original @-mention
        while preserving passive msg_id and never calling mark_idle."""
        transport, dispatched, _ = _make_transport(tmp_path)
        transport._markdown_support = False
        posted_bodies: list[tuple[str, dict]] = []

        async def fake_post(path, body):
            posted_bodies.append((path, dict(body)))
            return Receipt(success=True, message_id="ack_mid_1")

        # Restore real _send_group_text and stub only _post_message to inspect exact REST payload
        transport._send_group_text = QQTransport._send_group_text.__get__(transport, QQTransport)  # type: ignore[method-assign]
        transport._post_message = fake_post  # type: ignore[method-assign]

        async def _run():
            await transport._handle_group_message(
                {"group_openid": "G1"}, "m1", "<@!1900000001> 查一下猎首价格",
                {"member_openid": "OWNER_000001"}, "2026-12-28T12:00:00Z",
            )
            transport.proactive_judge.evaluate_while_busy = mock.AsyncMock(
                return_value=BusyRelationDecision(
                    relation="new_topic", confidence=0.95, intent="chat", relevant_seqs=[], reason="新话题"
                )
            )
            await transport._handle_group_message(
                {"group_openid": "G1"}, "m_quote_2", "<@!1900000001> 晚上吃什么",
                {"member_openid": "MEMBER_000002"}, "2026-12-28T12:00:05Z",
            )
            assert len(dispatched) == 1
            assert len(posted_bodies) == 1
            path, body = posted_bodies[0]
            assert path == "/v2/groups/G1/messages"
            assert body["content"] == "收到，手上任务做完回你"
            assert body["msg_id"] == "m_quote_2"
            assert body["message_reference"] == {"message_id": "m_quote_2"}
            assert "G1" in transport._active_turns
            assert transport.proactive_judge.is_busy("G1") is True
            # Does not pollute _quote_msg_ids for the eventual casual chat reply
            assert "m_quote_2" not in transport._quote_msg_ids

        asyncio.run(_run())


# ── Restart Recovery tests ──


class TestRestartRecovery:
    def test_shutdown_or_cancelled_preserves_recovery_and_never_drains_queue(self, tmp_path):
        transport, dispatched, _ = _make_transport(
            tmp_path, proactive_extra={"recovery_startup_delay_seconds": 0.0}
        )

        async def _run():
            await transport._handle_group_message(
                {"group_openid": "G1"}, "m1", "<@!1900000001> 查一下3孔符文",
                {"member_openid": "OWNER_000001"}, "2026-12-28T14:04:27Z",
            )
            transport.proactive_judge.evaluate_while_busy = mock.AsyncMock(
                return_value=BusyRelationDecision(
                    relation="new_topic", confidence=0.95, intent="task", relevant_seqs=[], reason="新话题"
                )
            )
            await transport._handle_group_message(
                {"group_openid": "G1"}, "m2", "<@!1900000001> 珠宝怎么查颜色",
                {"member_openid": "MEMBER_000002"}, "2026-12-28T14:04:39Z",
            )
            assert len(dispatched) == 1

            # Simulate SIGTERM/cancelled finish during shutdown: MUST NOT drain queued m2!
            await transport.processing_finished("G1", "m1", "cancelled")
            assert len(dispatched) == 1
            assert transport._recovery_path.exists()
            saved = json.loads(transport._recovery_path.read_text(encoding="utf-8"))
            assert saved["groups"]["G1"]["active_turn"]["msg_id"] == "m1"
            assert saved["groups"]["G1"]["active_turn"]["reply_delivered"] is False
            assert len(saved["groups"]["G1"]["queued_turns"]) == 1
            assert saved["groups"]["G1"]["queued_turns"][0]["msg_id"] == "m2"

            # disconnect() also preserves state on disk
            await transport.disconnect()
            assert transport._shutting_down is True
            saved2 = json.loads(transport._recovery_path.read_text(encoding="utf-8"))
            assert saved2["groups"]["G1"]["active_turn"]["msg_id"] == "m1"
            assert len(saved2["groups"]["G1"]["queued_turns"]) == 1

        asyncio.run(_run())

    def test_hard_crash_recovery_replays_active_then_queued_in_fifo_order(self, tmp_path):
        """Simulate power loss / SIGKILL (no disconnect, no processing_finished): new transport
        replays interrupted active_turn first, then automatically drains queued_turns FIFO."""
        t1, dispatched1, _ = _make_transport(
            tmp_path, proactive_extra={"recovery_startup_delay_seconds": 0.0}
        )

        async def _phase1_crash():
            await t1._handle_group_message(
                {"group_openid": "G1"}, "m1", "<@!1900000001> 主任务问题",
                {"member_openid": "OWNER_000001"}, "2026-12-28T14:04:27Z",
            )
            t1.proactive_judge.evaluate_while_busy = mock.AsyncMock(
                return_value=BusyRelationDecision(
                    relation="new_topic", confidence=0.95, intent="task", relevant_seqs=[], reason="新话题"
                )
            )
            await t1._handle_group_message(
                {"group_openid": "G1"}, "m2", "<@!1900000001> 排队问题A",
                {"member_openid": "MEMBER_000002"}, "2026-12-28T14:04:39Z",
            )
            assert len(dispatched1) == 1
            # Process abruptly dies here — no disconnect(), no processing_finished()!

        asyncio.run(_phase1_crash())

        # New transport instance boots against the same data_dir
        t2, dispatched2, _ = _make_transport(
            tmp_path, proactive_extra={"recovery_startup_delay_seconds": 0.0}
        )

        async def _phase2_recover():
            count = await t2._run_startup_recovery()
            assert count == 1
            assert len(dispatched2) == 1
            assert "[系统恢复]" in dispatched2[0].text
            assert "主任务问题" in dispatched2[0].text
            # Queued turn still waiting behind the recovered active turn
            assert len(t2._queued_group_turns["G1"]) == 1

            # Recovered active turn finishes -> automatically drains queued turn m2!
            await t2.processing_finished("G1", "m1", "success")
            assert len(dispatched2) == 2
            assert "排队问题A" in dispatched2[1].text
            assert "G1" not in t2._queued_group_turns

            # Queued turn finishes -> recovery file now clean for G1
            await t2.processing_finished("G1", "m2", "success")
            saved = json.loads(t2._recovery_path.read_text(encoding="utf-8"))
            assert "G1" not in saved["groups"]

        asyncio.run(_phase2_recover())

    def test_reply_delivered_idempotent_skip_and_shutdown_notice_ignored(self, tmp_path):
        """Shutdown notices must NOT mark reply_delivered=True; genuine replies DO mark
        reply_delivered=True so a restart after delivery will NOT duplicate-send."""
        t1, _, _ = _make_transport(
            tmp_path, proactive_extra={"recovery_startup_delay_seconds": 0.0}
        )

        async def _run():
            await t1._handle_group_message(
                {"group_openid": "G1"}, "m1", "<@!1900000001> 查下词缀",
                {"member_openid": "OWNER_000001"}, "2026-12-28T14:04:27Z",
            )
            # Shutdown notice must NOT mark reply_delivered=True
            t1._on_group_reply_delivered(
                "G1", "Gateway shutting down: this turn was interrupted and will not be run again."
            )
            assert t1._active_turn_meta["G1"]["reply_delivered"] is False

            # Progress ping must NOT mark reply_delivered=True
            t1._on_group_reply_delivered("G1", "⏳ Working — 1 min...")
            assert t1._active_turn_meta["G1"]["reply_delivered"] is False

            # Genuine business reply marks reply_delivered=True and persists
            t1._on_group_reply_delivered("G1", "查到了，这条词缀最高是 24%。")
            assert t1._active_turn_meta["G1"]["reply_delivered"] is True

        asyncio.run(_run())

        # Restart after reply was already delivered -> MUST NOT replay!
        t2, dispatched2, _ = _make_transport(
            tmp_path, proactive_extra={"recovery_startup_delay_seconds": 0.0}
        )
        count = asyncio.run(t2._run_startup_recovery())
        assert count == 0
        assert len(dispatched2) == 0

    def test_recovery_drops_stale_entries_past_max_age(self, tmp_path):
        t1, _, _ = _make_transport(
            tmp_path, proactive_extra={"recovery_startup_delay_seconds": 0.0, "recovery_max_age_seconds": 600.0}
        )

        async def _seed():
            await t1._handle_group_message(
                {"group_openid": "G1"}, "m1", "<@!1900000001> 很久以前的问题",
                {"member_openid": "OWNER_000001"}, "2026-12-28T10:00:00Z",
            )

        asyncio.run(_seed())

        # Boot 20 minutes later (> 600s max_age) -> stale entry discarded
        t2, dispatched2, _ = _make_transport(
            tmp_path, proactive_extra={"recovery_startup_delay_seconds": 0.0, "recovery_max_age_seconds": 600.0}
        )
        future_now = t1._active_turns["G1"].started_at + 1200.0
        count = asyncio.run(t2._run_startup_recovery(now=future_now))
        assert count == 0
        assert len(dispatched2) == 0

    def test_recovery_respects_max_attempts_preventing_infinite_loop(self, tmp_path):
        t1, _, _ = _make_transport(
            tmp_path, proactive_extra={"recovery_startup_delay_seconds": 0.0, "recovery_max_attempts": 1}
        )

        async def _seed():
            await t1._handle_group_message(
                {"group_openid": "G1"}, "m1", "<@!1900000001> 会触发崩溃的任务",
                {"member_openid": "OWNER_000001"}, "2026-12-28T14:04:27Z",
            )

        asyncio.run(_seed())

        # Boot #1: replays once (resume_attempts becomes 1 on disk BEFORE dispatch), then crashes again
        t2, dispatched2, _ = _make_transport(
            tmp_path, proactive_extra={"recovery_startup_delay_seconds": 0.0, "recovery_max_attempts": 1}
        )
        assert asyncio.run(t2._run_startup_recovery()) == 1
        assert len(dispatched2) == 1

        # Boot #2: resume_attempts == 1 >= max_attempts(1) -> MUST NOT replay again!
        t3, dispatched3, _ = _make_transport(
            tmp_path, proactive_extra={"recovery_startup_delay_seconds": 0.0, "recovery_max_attempts": 1}
        )
        assert asyncio.run(t3._run_startup_recovery()) == 0
        assert len(dispatched3) == 0

    def test_recovery_restores_least_privilege_turn_actors_and_user_stop_keeps_queue(self, tmp_path):
        """1. Mixed-actor turn (owner + ordinary member) recovered after restart MUST stay sandboxed.
        2. User /stop clears active recovery record while preserving other members' queued turns."""
        t1, _, _ = _make_transport(
            tmp_path, proactive_extra={"recovery_startup_delay_seconds": 0.0}
        )

        async def _seed_mixed():
            # Owner starts turn -> ordinary member joins via followup -> mixed actors persisted
            await t1._handle_group_message(
                {"group_openid": "G1"}, "m1", "<@!1900000001> 查服务器",
                {"member_openid": "OWNER_000001"}, "2026-12-28T14:04:27Z",
            )
            t1.proactive_judge.evaluate_while_busy = mock.AsyncMock(
                return_value=BusyRelationDecision(
                    relation="followup", confidence=0.97, intent="task", relevant_seqs=[], reason="补充"
                )
            )
            await t1._handle_group_message(
                {"group_openid": "G1"}, "m2", "<@!1900000001> 顺便看下内存",
                {"member_openid": "MEMBER_000002"}, "2026-12-28T14:04:30Z",
            )

        asyncio.run(_seed_mixed())

        # Restart and recover -> turn_actors MUST contain both owner and member -> sandboxed!
        t2, dispatched2, _ = _make_transport(
            tmp_path, proactive_extra={"recovery_startup_delay_seconds": 0.0}
        )
        assert asyncio.run(t2._run_startup_recovery()) == 1
        assert len(dispatched2) == 1
        actors = t2.permissions.get_turn_actors("G1")
        assert actors == frozenset({"OWNER_000001", "MEMBER_000002"})
        assert t2.permissions.effective_actors_are_admin("G1", actors) is False

        # Enqueue another member's turn, then user sends /stop -> active cleared, queue kept & drained!
        async def _test_user_stop():
            t2.proactive_judge.evaluate_while_busy = mock.AsyncMock(
                return_value=BusyRelationDecision(
                    relation="new_topic", confidence=0.95, intent="chat", relevant_seqs=[], reason="新话题"
                )
            )
            await t2._handle_group_message(
                {"group_openid": "G1"}, "m3", "<@!1900000001> 晚饭吃啥",
                {"member_openid": "MEMBER_000003"}, "2026-12-28T14:05:00Z",
            )
            assert len(t2._queued_group_turns["G1"]) == 1

            # User sends /stop -> clears active recovery, keeps queue, marks user_stopped
            await t2._handle_group_message(
                {"group_openid": "G1"}, "m4", "<@!1900000001> /stop",
                {"member_openid": "OWNER_000001"}, "2026-12-28T14:05:02Z",
            )
            saved = json.loads(t2._recovery_path.read_text(encoding="utf-8"))
            assert "active_turn" not in saved["groups"]["G1"]
            assert len(saved["groups"]["G1"]["queued_turns"]) == 1

            # Hermes finishes the stopped turn with outcome="cancelled" -> since user_stopped, drains m3!
            await t2.processing_finished("G1", "m1", "cancelled")
            assert any("晚饭吃啥" in ev.text for ev in dispatched2)

        asyncio.run(_test_user_stop())


# ── Humanize & ImageDescriber tests ──


class TestHumanize:
    def test_split_chat_reply_natural_and_structured_protection(self):
        assert split_chat_reply("嘿嘿，小事一桩啦~") == ["嘿嘿，小事一桩啦~"]
        parts = split_chat_reply("嘿嘿被你夸得都不好意思了\n不过这种小查询本来就是小菜一碟\n下次有啥想查的直接喊我就行")
        assert len(parts) == 3
        assert split_chat_reply("```python\nprint(1)\n```\n好了") == ["```python\nprint(1)\n```\n好了"]
        assert split_chat_reply("详情看这里\nhttps://example.com/item") == ["详情看这里\nhttps://example.com/item"]

    def test_typing_delay_bounds(self):
        assert 0.6 <= compute_typing_delay("短句") <= 1.6
        assert compute_typing_delay("很长很长的一句话" * 10, min_s=0.6, max_s=1.6) == 1.6


class TestImageDescriberAndGroupMedia:
    def test_vision_config_resolves_from_hermes_auxiliary(self, tmp_path, monkeypatch):
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text(
            "auxiliary:\n"
            "  vision:\n"
            "    provider: custom\n"
            "    model: glm-5.3-flash\n"
            "    base_url: https://opencode.ai/zen/go/v1\n"
            "custom_providers:\n"
            "  - name: opencode\n"
            "    base_url: https://opencode.ai/zen/go/v1\n"
            "    key_env: OPENCODE_API_KEY\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("OPENCODE_API_KEY", "sk-test-opencode")
        vcfg = VisionModelConfig.resolve(None, hermes_config_path=cfg_file)
        assert vcfg.is_configured is True
        assert vcfg.model == "glm-5.3-flash"

    def test_image_describer_success_and_failure_fallback(self, tmp_path):
        img_file = tmp_path / "gear.png"
        img_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)

        def ok_handler(request):
            return httpx.Response(200, json={"choices": [{"message": {"content": "“PoE2 暗金单手剑截图”"}}]})

        vcfg = VisionModelConfig(enabled=True, base_url="https://opencode.ai/zen/go/v1", api_key="sk-test", model="glm-5.3-flash")
        client = httpx.AsyncClient(transport=httpx.MockTransport(ok_handler))
        describer = ImageDescriber(vcfg, http_client=client)
        assert asyncio.run(describer.describe(str(img_file), "image/png")) == "PoE2 暗金单手剑截图"
        asyncio.run(client.aclose())


# ── hermes_sdk Plugin & TestHost integration tests ──


class TestHermesSdkIntegration:
    def test_plugin_declarations_and_testhost(self, tmp_path):
        pytest.importorskip("hermes_sdk")
        from hermes_sdk.testing import FakeServices, TestHost

        init_mod = _load_pkg_module("__init__")
        plugin = init_mod.plugin
        assert [p.name for p in plugin.platforms] == ["qqbot"]
        assert {t.name for t in plugin.tools} == {
            "qq_send_group_message",
            "qq_get_group_window",
            "qq_get_subagent_result",
            "qq_list_groups",
        }

        transport, _, _ = _make_transport(tmp_path)
        tools_mod.transports.register(transport, profile="default")
        try:
            with TestHost(plugin, services=FakeServices(session_id="demo_s1")) as host:
                raw = host.call_tool("qq_list_groups", {})
                data = json.loads(raw)
                assert data["ok"] is True
                assert any(g["group_id"] == "G1" for g in data["groups"])
        finally:
            tools_mod.transports.unregister(transport, profile="default")


# ── Direct AGY Runner, llm_request middleware, and 3-way dispatch tests ──


class TestDirectAgyAndMiddleware:
    def test_static_capability_summary_in_channel_prompt(self):
        prompt = adapter_mod._QQ_GROUP_CHANNEL_PROMPT
        assert isinstance(prompt, str)
        for kw in ("闲聊", "PoE2", "看图翻译", "写脚本", "定时提醒", "本机运维"):
            assert kw in prompt
        # Must never contain negative "pink elephant" terms or leak internal routing mechanics
        for forbidden in (
            "[参考资料]", "不要提及", "AGY", "底层工具", "核实过程", "turn_tool_mode", "tools=None", "quick_chat", "hermes_native"
        ):
            assert forbidden not in prompt

    def test_llm_request_middleware_strips_tools_on_none_and_keeps_full_for_admin(self, tmp_path):
        from types import MappingProxyType

        transport, _, _ = _make_transport(tmp_path)
        tools_mod.transports.register(transport, profile="default")

        class _FakeOrigin:
            platform = "qqbot"
            chat_type = "group"
            chat_id = "G1"

        class _FakeSession:
            session_id = "sess_g1"
            session_key = "agent:main:qqbot:group:G1"
            origin = _FakeOrigin()

        class _FakeCtx:
            session = _FakeSession()
            services = None

        class _FakeModelReq:
            session_id = "sess_g1"
            request = MappingProxyType({
                "model": "gpt-6.3-astra",
                "messages": (MappingProxyType({"role": "user", "content": "hi"}),),
                "tools": (MappingProxyType({"type": "function", "function": MappingProxyType({"name": "terminal"})}),),
                "tool_choice": "auto",
                "parallel_tool_calls": True,
            })

        class _FakeToolEvent:
            session_id = "sess_g1"
            tool_name = "web_search"
            args = {"query": "test"}

        try:
            # 1) turn_tool_mode == "none" -> ReplaceRequest strips tools + EffortEdit(low), tool.before_call blocks
            transport.permissions.reset_turn_actors("G1", "OWNER_000001", session_id="sess_g1")
            transport.set_turn_tool_mode("G1", "none")
            res = tools_mod._on_llm_request(_FakeCtx(), _FakeModelReq())
            assert res is not None
            assert "tools" not in res.request
            assert "tool_choice" not in res.request
            assert "parallel_tool_calls" not in res.request
            assert res.request["model"] == "gpt-6.3-astra"
            assert res.reasoning is not None and res.reasoning.effort == "low"

            blk = tools_mod._on_tool_before_call(_FakeCtx(), _FakeToolEvent())
            assert blk is not None and "禁止调用" in blk.message

            # 2) turn_tool_mode == "full" + pure admin -> middleware abstains (None), tools preserved
            transport.set_turn_tool_mode("G1", "full")
            assert tools_mod._on_llm_request(_FakeCtx(), _FakeModelReq()) is None

            # 3) turn_tool_mode == "full" + ordinary member -> least-privilege guard still strips tools!
            transport.permissions.reset_turn_actors("G1", "MEMBER_000002", session_id="sess_g1")
            res_non_admin = tools_mod._on_llm_request(_FakeCtx(), _FakeModelReq())
            assert res_non_admin is not None and "tools" not in res_non_admin.request

            # 4) Turn 1 synthetic qq_get_subagent_result toolcall injection for BOTH Chat Completions (`messages`)
            #    and Codex Responses API (`input`), with single `qq_get_subagent_result` schema + `tool_choice="none"`
            transport.set_turn_tool_mode("G1", "none")
            rec = transport.record_subagent_result(
                "G1",
                goal="查猎首价格",
                status="completed",
                result="猎首当前约 40 神圣石",
                result_id="sub_test0001",
                backend="agy",
            )
            assert rec["result_id"] == "sub_test0001"
            res_chat = tools_mod._on_llm_request(_FakeCtx(), _FakeModelReq())
            assert res_chat is not None
            assert res_chat.request["tool_choice"] == "none"
            assert len(res_chat.request["tools"]) == 1
            assert res_chat.request["tools"][0]["function"]["name"] == "qq_get_subagent_result"
            msgs = res_chat.request["messages"]
            assert msgs[-2]["role"] == "assistant"
            assert msgs[-2]["tool_calls"][0]["function"]["name"] == "qq_get_subagent_result"
            assert "sub_test0001" in msgs[-2]["tool_calls"][0]["function"]["arguments"]
            assert msgs[-1]["role"] == "tool"
            assert msgs[-1]["name"] == "qq_get_subagent_result"
            assert "猎首当前约 40 神圣石" in msgs[-1]["content"]

            class _FakeResponsesReq:
                session_id = "sess_g1"
                request = MappingProxyType({
                    "model": "gpt-6.3-astra",
                    "input": (MappingProxyType({"type": "message", "role": "user", "content": "查猎首价格"}),),
                    "tools": (MappingProxyType({"type": "function", "name": "terminal"}),),
                    "tool_choice": "auto",
                })

            res_resp = tools_mod._on_llm_request(_FakeCtx(), _FakeResponsesReq())
            assert res_resp is not None
            assert res_resp.request["tool_choice"] == "none"
            assert len(res_resp.request["tools"]) == 1
            assert res_resp.request["tools"][0]["name"] == "qq_get_subagent_result"
            inp = res_resp.request["input"]
            assert inp[-2]["type"] == "function_call"
            assert inp[-2]["name"] == "qq_get_subagent_result"
            assert inp[-1]["type"] == "function_call_output"
            assert "猎首当前约 40 神圣石" in inp[-1]["output"]

            # Turn 1 blocks even qq_get_subagent_result while pending_subagent is active (guaranteed 1 shot)
            class _FakeReadArchiveEvent:
                session_id = "sess_g1"
                tool_name = "qq_get_subagent_result"
                args = {"result_id": "latest"}

            assert tools_mod._on_tool_before_call(_FakeCtx(), _FakeReadArchiveEvent()) is not None

            # 5) turn.end cleans up turn_tool_mode and pending_subagent_result (archive stays persisted!)
            tools_mod._on_turn_end(_FakeCtx(), _FakeToolEvent())
            assert transport.get_turn_tool_mode("G1") == "full"
            assert transport.get_pending_subagent_result("G1") is None
            assert transport.has_subagent_results("G1") is True

            # 6) Turn 2 quick_chat WITH archived results: strips all heavy tools, exposes ONLY read-only
            #    qq_get_subagent_result with tool_choice="auto", and tool.before_call allows ONLY it!
            transport.set_turn_tool_mode("G1", "none")
            res_followup = tools_mod._on_llm_request(_FakeCtx(), _FakeModelReq())
            assert res_followup is not None
            assert res_followup.request["tool_choice"] == "auto"
            assert len(res_followup.request["tools"]) == 1
            assert res_followup.request["tools"][0]["function"]["name"] == "qq_get_subagent_result"
            assert tools_mod._on_tool_before_call(_FakeCtx(), _FakeReadArchiveEvent()) is None
            assert tools_mod._on_tool_before_call(_FakeCtx(), _FakeToolEvent()) is not None

            # 7) Real qq_get_subagent_result tool call works for current group, searches keywords,
            #    and NEVER leaks another group's archive; delegate_task is blocked for ordinary members.
            out_latest = json.loads(
                tools_mod.qq_get_subagent_result(_FakeCtx(), tools_mod.SubagentResultParams(result_id="latest"))
            )
            assert out_latest["ok"] is True and out_latest["result"] == "猎首当前约 40 神圣石"
            out_search = json.loads(
                tools_mod.qq_get_subagent_result(_FakeCtx(), tools_mod.SubagentResultParams(query="猎首"))
            )
            assert out_search["ok"] is True and out_search["count"] == 1
            assert out_search["entries"][0]["result_id"] == "sub_test0001"

            class _OtherGroupOrigin:
                platform = "qqbot"
                chat_type = "group"
                chat_id = "G_OTHER"

            class _OtherGroupSession:
                session_id = "sess_other"
                session_key = "agent:main:qqbot:group:G_OTHER"
                origin = _OtherGroupOrigin()

            class _OtherGroupCtx:
                session = _OtherGroupSession()
                services = None

            out_other = json.loads(
                tools_mod.qq_get_subagent_result(_OtherGroupCtx(), tools_mod.SubagentResultParams(result_id="sub_test0001"))
            )
            assert out_other["ok"] is False

            # Real Hermes delegate_task is blocked for ordinary members in SANDBOX_BLOCKED_TOOLS
            transport.permissions.reset_turn_actors("G1", "MEMBER_000002", session_id="sess_g1")
            perm_dir = transport.permissions.evaluate_tool_call("delegate_task", {"goal": "x"}, session_id="sess_g1")
            assert perm_dir is not None and perm_dir["action"] == "block"
        finally:
            tools_mod.transports.unregister(transport, profile="default")

    def test_agy_runner_command_selection_prompt_json_and_cancel(self, tmp_path):
        sandbox_ws = tmp_path / "sandbox_ws"
        runner = AgyRunner(
            sandbox_bridge_cmd="/home/ubuntu/.local/bin/qq-agy-exec",
            host_cmd="/home/ubuntu/.local/bin/agy-run",
            default_timeout_seconds=120.0,
            sandbox_workdir=sandbox_ws,
        )
        # Sandbox vs host selection + --dangerously-skip-permissions ALWAYS present
        assert runner.select_command(is_pure_admin=False, admin_use_host=False).endswith("qq-agy-exec")
        assert runner.select_command(is_pure_admin=False, admin_use_host=True).endswith("qq-agy-exec")
        assert runner.select_command(is_pure_admin=True, admin_use_host=False).endswith("qq-agy-exec")
        assert runner.select_command(is_pure_admin=True, admin_use_host=True).endswith("agy-run")
        argv_sb = runner.build_argv("hello", is_pure_admin=False)
        assert "--dangerously-skip-permissions" in argv_sb
        argv_host = runner.build_argv("hello", is_pure_admin=True, admin_use_host=True)
        assert "--dangerously-skip-permissions" in argv_host

        # Sandbox image staging: copies host image into <sandbox_workdir>/.qq_images/ and rewrites
        # path to /workspace/.qq_images/... so Docker container can read it
        host_img = tmp_path / "host_gear.png"
        host_img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x01" * 16)
        staged_paths = runner._stage_sandbox_images([str(host_img)])
        assert len(staged_paths) == 1
        assert staged_paths[0].startswith("/workspace/.qq_images/qq_")
        assert staged_paths[0].endswith(".png")
        staged_file = sandbox_ws / ".qq_images" / Path(staged_paths[0]).name
        assert staged_file.is_file() and staged_file.read_bytes() == host_img.read_bytes()

        # Prompt with prior context + cached image paths
        prompt = runner.build_prompt(
            "帮我看看这张装备图值多少钱",
            speaker_label="群友A [id:000002]",
            prior_context="[12:00] 群友A: 刚爆了一把武器",
            image_paths=["/tmp/cache/gear1.png"],
        )
        assert "刚爆了一把武器" in prompt
        assert "帮我看看这张装备图值多少钱" in prompt
        assert "/tmp/cache/gear1.png" in prompt

        # JSON output parsing (including noisy log prefix) + conversation_id caching
        cid = "11111111-2222-3333-4444-555555555555"
        parsed = runner.parse_output(
            f"[sandbox] starting\n{json.dumps({'result': '当前市价约 35 神圣石', 'conversation_id': cid})}\n",
            "",
            0,
        )
        assert parsed.ok is True
        assert parsed.text == "当前市价约 35 神圣石"
        assert parsed.conversation_id == cid

        # Async subprocess run, -r resume on followup, and cancel(group_id)
        captured_argvs: list[tuple[str, ...]] = []

        class _FakeProc:
            def __init__(self, stdout_data: bytes, delay: float = 0.0):
                self._stdout = stdout_data
                self._delay = delay
                self.returncode = None
                self.terminated = False

            def terminate(self):
                self.terminated = True
                self.returncode = -15

            def kill(self):
                self.terminated = True
                self.returncode = -9

            async def wait(self):
                return self.returncode

            async def communicate(self):
                if self._delay > 0:
                    await asyncio.sleep(self._delay)
                if self.returncode is None:
                    self.returncode = 0
                return self._stdout, b""

        async def _run():
            proc1 = _FakeProc(json.dumps({"result": "第一轮核实结果", "conversation_id": cid}).encode("utf-8"))
            proc2 = _FakeProc(json.dumps({"result": "追问核实结果", "conversation_id": cid}).encode("utf-8"))
            proc3 = _FakeProc(b"", delay=2.0)
            procs = iter([proc1, proc2, proc3])

            async def fake_exec(*argv, **kwargs):
                captured_argvs.append(argv)
                return next(procs)

            with mock.patch("asyncio.create_subprocess_exec", side_effect=fake_exec):
                r1 = await runner.run("G1", "查猎首价格", is_pure_admin=False, resume=False)
                assert r1.ok is True and r1.text == "第一轮核实结果"
                assert "-r" not in captured_argvs[0]
                assert runner.get_cached_conversation_id("G1") == cid

                r2 = await runner.run("G1", "顺便查下瓦尔过的", is_pure_admin=False, resume=True)
                assert r2.ok is True and r2.text == "追问核实结果"
                assert "-r" in captured_argvs[1] and cid in captured_argvs[1]

                task3 = asyncio.create_task(runner.run("G1", "长任务", is_pure_admin=False, resume=False))
                await asyncio.sleep(0.05)
                assert runner.is_running("G1") is True
                assert await runner.cancel("G1") is True
                r3 = await task3
                assert r3.cancelled is True and r3.ok is False

        asyncio.run(_run())

    def test_dispatch_agy_task_polish_and_hermes_native_admin_gate(self, tmp_path):
        transport, dispatched, _ = _make_transport(tmp_path)
        img_file = tmp_path / "poe2_item.png"
        img_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)

        async def _run():
            # 1) Ordinary member + Judge route="hermes_native" -> MUST downgrade to quick_chat (tools="none")
            transport.proactive_judge.classify_for_dispatch = mock.AsyncMock(
                return_value=RouteDecision(intent="task", route="hermes_native", route_confidence=0.95)
            )
            await transport._handle_group_message(
                {"group_openid": "G1"}, "m_non_admin", "<@!1900000001> 帮我设个定时任务",
                {"member_openid": "MEMBER_000002"}, "2026-12-28T15:00:00Z",
            )
            assert len(dispatched) == 1
            assert transport.get_turn_tool_mode("G1") == "none"
            assert dispatched[-1].channel_prompt == adapter_mod._QQ_GROUP_CHANNEL_PROMPT
            await transport.processing_finished("G1", "m_non_admin", "success")

            # 2) Pure owner + Judge route="hermes_native" -> keeps tools="full"
            await transport._handle_group_message(
                {"group_openid": "G1"}, "m_owner", "<@!1900000001> 帮我设个明天9点提醒",
                {"member_openid": "OWNER_000001"}, "2026-12-28T15:01:00Z",
            )
            assert len(dispatched) == 2
            assert transport.get_turn_tool_mode("G1") == "full"
            await transport.processing_finished("G1", "m_owner", "success")

            # 3) Explicit /agy prefix with cached image -> AgyRunner runs with image path,
            #    then injects [AGY 核实结果] into main persona with tools="none" and NO raw media!
            agy_calls: list[dict] = []

            async def fake_agy_run(group_id, user_text, **kwargs):
                agy_calls.append({"group_id": group_id, "user_text": user_text, **kwargs})
                return AgyRunResult(ok=True, text="猎首当前约 40 神圣石", conversation_id="aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")

            transport.agy_runner.run = fake_agy_run  # type: ignore[method-assign]
            transport.group_window.record_message(
                "G1", "MEMBER_000002", "看这张图", msg_id="m_agy", role="user",
                sender_name="群友A",
            )
            transport.group_window.update_entry_images(
                "G1", "m_agy", [{"path": str(img_file), "media_type": "image/png", "caption": "装备截图"}]
            )
            await transport._dispatch_group_to_main(
                {"group_openid": "G1"}, "m_agy", "/agy 查一下猎首价格", "MEMBER_000002", "2026-12-28T15:02:00Z",
            )
            # Wait for background AGY task to finish and dispatch polished prompt
            agy_task = transport._agy_tasks.get("G1")
            if agy_task is not None:
                await agy_task
            assert len(agy_calls) == 1
            assert agy_calls[0]["is_pure_admin"] is False
            assert agy_calls[0]["user_text"] == "查一下猎首价格"
            assert str(img_file) in agy_calls[0]["image_paths"]

            assert len(dispatched) == 3
            # User prompt stays 100% pure (NO [参考资料], NO pink-elephant terms);
            # subagent output is stored for synthetic delegate_task toolcall injection!
            for forbidden in ("[参考资料]", "不要提及", "AGY", "核实结果", "核实过程", "底层工具", "不要调用"):
                assert forbidden not in dispatched[-1].text
            pending_sub = transport.get_pending_subagent_result("G1")
            assert pending_sub is not None
            assert pending_sub["tool_name"] == "qq_get_subagent_result"
            assert pending_sub["goal"] == "查一下猎首价格"
            assert "猎首当前约 40 神圣石" in pending_sub["output"]
            assert transport.get_subagent_result("G1", pending_sub["result_id"])["result"] == "猎首当前约 40 神圣石"
            assert dispatched[-1].media == ()  # Raw image NOT sent to main model
            assert transport.get_turn_tool_mode("G1") == "none"
            await transport.processing_finished("G1", "m_agy", "success")
            assert transport.get_pending_subagent_result("G1") is None
            # Archive survives processing_finished & /new (no TTL, FIFO cap 20)
            assert transport.get_subagent_result("G1", "latest")["result"] == "猎首当前约 40 神圣石"

            # 4) Failure/timeout stores failed status in synthetic subagent tool output without polluting user text,
            #    AND passes original image through to main model as visual fallback!
            async def fake_agy_fail(group_id, user_text, **kwargs):
                return AgyRunResult(ok=False, error="AGY 执行超时（>600s）", timed_out=True)

            transport.agy_runner.run = fake_agy_fail  # type: ignore[method-assign]
            transport.group_window.record_message(
                "G1", "MEMBER_000002", "看这张装备图", msg_id="m_agy_fail", role="user",
                sender_name="群友A",
            )
            transport.group_window.update_entry_images(
                "G1", "m_agy_fail", [{"path": str(img_file), "media_type": "image/png", "caption": "装备截图"}]
            )
            await transport._dispatch_group_to_main(
                {"group_openid": "G1"}, "m_agy_fail", "/agy 查个冷门词条", "MEMBER_000002", "2026-12-28T15:03:00Z",
            )
            agy_task2 = transport._agy_tasks.get("G1")
            if agy_task2 is not None:
                await agy_task2
            assert len(dispatched) == 4
            for forbidden in ("[参考资料]", "不要提及", "AGY", "核实失败", "底层", "600s"):
                assert forbidden not in dispatched[-1].text
            assert len(dispatched[-1].media) == 1
            media_loc = getattr(dispatched[-1].media[0], "source", getattr(dispatched[-1].media[0], "path", ""))
            assert str(media_loc) == str(img_file)
            pending_fail = transport.get_pending_subagent_result("G1")
            assert pending_fail is not None
            assert '"status": "failed"' in pending_fail["output"]

        asyncio.run(_run())

    def test_agy_rolling_warm_session_tiers_guardrails_retry_persistence_and_new_reset(self, tmp_path):
        state_file = tmp_path / "qq_chat_bot_agy_sessions.json"
        cid_sb1 = "11111111-1111-1111-1111-111111111111"
        cid_sb2 = "22222222-2222-2222-2222-222222222222"
        cid_host = "33333333-3333-3333-3333-333333333333"

        runner = AgyRunner(
            conversation_ttl_seconds=1800.0,
            max_turns_per_conversation=10,
            max_input_tokens_per_conversation=80_000,
            state_path=state_file,
        )

        # 1) (group_id, tier) isolation + persistence across restarts
        runner.set_cached_conversation_id("G1", cid_sb1, tier="sandbox", num_turns=2, last_input_tokens=15000, now=1000.0)
        runner.set_cached_conversation_id("G1", cid_host, tier="host", num_turns=1, last_input_tokens=12000, now=1000.0)
        assert runner.get_cached_conversation_id("G1", tier="sandbox", now=1060.0) == cid_sb1
        assert runner.get_cached_conversation_id("G1", tier="host", now=1060.0) == cid_host

        # Reload into a fresh runner instance -> persisted warm sessions survive restart!
        runner2 = AgyRunner(
            conversation_ttl_seconds=1800.0,
            max_turns_per_conversation=10,
            max_input_tokens_per_conversation=80_000,
            state_path=state_file,
        )
        assert runner2.get_cached_conversation_id("G1", tier="sandbox", now=1200.0) == cid_sb1
        assert runner2.get_cached_conversation_id("G1", tier="host", now=1200.0) == cid_host

        # 2) Three rotation guardrails: idle TTL (>1800s), num_turns >= 10, input_tokens >= 80_000
        assert runner2.get_cached_conversation_id("G1", tier="sandbox", now=1000.0 + 1801.0) is None
        runner2.set_cached_conversation_id("G1", cid_sb1, tier="sandbox", num_turns=10, last_input_tokens=20000, now=2000.0)
        assert runner2.get_cached_conversation_id("G1", tier="sandbox", now=2010.0) is None
        runner2.set_cached_conversation_id("G1", cid_sb1, tier="sandbox", num_turns=3, last_input_tokens=80_000, now=2000.0)
        assert runner2.get_cached_conversation_id("G1", tier="sandbox", now=2010.0) is None

        # 3) Automatic -r failure fallback -> clears cache and retries ONCE without -r, parsing response/usage
        captured_argvs: list[tuple[str, ...]] = []

        class _SeqProc:
            def __init__(self, rc: int, out: bytes, err: bytes = b""):
                self.returncode = rc
                self._out = out
                self._err = err

            async def communicate(self):
                return self._out, self._err

            def terminate(self):
                pass

            def kill(self):
                pass

            async def wait(self):
                return self.returncode

        async def _run_retry_and_cross_topic():
            runner2.set_cached_conversation_id("G1", cid_sb1, tier="sandbox", num_turns=2, last_input_tokens=15000)
            procs = iter([
                _SeqProc(1, b"", b"conversation not found"),
                _SeqProc(
                    0,
                    json.dumps({
                        "conversation_id": cid_sb2,
                        "status": "SUCCESS",
                        "response": "新会话成功返回",
                        "num_turns": 1,
                        "usage": {"input_tokens": 13000, "cache_read_tokens": 0},
                    }).encode("utf-8"),
                ),
            ])

            async def fake_exec(*argv, **kwargs):
                captured_argvs.append(argv)
                return next(procs)

            with mock.patch("asyncio.create_subprocess_exec", side_effect=fake_exec):
                res = await runner2.run("G1", "查一下蓝贴", is_pure_admin=False)
                assert res.ok is True
                assert res.text == "新会话成功返回"
                assert res.conversation_id == cid_sb2
                assert res.num_turns == 1
                assert res.input_tokens == 13000
                # Attempt 1 had -r cid_sb1; attempt 2 retried fresh without -r
                assert len(captured_argvs) == 2
                assert "-r" in captured_argvs[0] and cid_sb1 in captured_argvs[0]
                assert "-r" not in captured_argvs[1]
                # Prompt must NOT inject any cross-topic warning banner
                prompt_sent = captured_argvs[1][captured_argvs[1].index("-p") + 1]
                assert "新独立请求" not in prompt_sent and "与此前话题无关" not in prompt_sent

            # 4) Transport cross-topic reuse (no clear on new topic) + /new clears all tiers
            transport, _, _ = _make_transport(tmp_path)
            transport.agy_runner.set_cached_conversation_id("G1", cid_sb2, tier="sandbox", num_turns=2, last_input_tokens=16000)
            transport.agy_runner.set_cached_conversation_id("G1", cid_host, tier="host", num_turns=1, last_input_tokens=12000)

            seen_resume_flags: list[bool] = []
            seen_cached_before_call: list[Optional[str]] = []

            async def spy_run(group_id, user_text, **kwargs):
                seen_resume_flags.append(bool(kwargs.get("resume")))
                seen_cached_before_call.append(transport.agy_runner.get_cached_conversation_id(group_id, tier="sandbox"))
                return AgyRunResult(ok=True, text="ok", conversation_id=cid_sb2, num_turns=3, input_tokens=18000)

            transport.agy_runner.run = spy_run  # type: ignore[method-assign]
            await transport._dispatch_group_to_main(
                {"group_openid": "G1"}, "m_new_topic", "/agy 新话题查价", "MEMBER_000002", "2026-12-28T16:00:00Z",
            )
            agy_task = transport._agy_tasks.get("G1")
            if agy_task is not None:
                await agy_task
            assert seen_resume_flags == [True]
            assert seen_cached_before_call == [cid_sb2]  # NOT cleared on new topic!
            await transport.processing_finished("G1", "m_new_topic", "success")

            # /new clears BOTH sandbox & host warm sessions for G1, but preserves subagent result archive
            transport.record_subagent_result("G1", goal="长期测试", status="completed", result="保留内容", result_id="sub_keep1")
            await transport._handle_group_message(
                {"group_openid": "G1"}, "m_cmd_new", "<@!1900000001> /new",
                {"member_openid": "OWNER_000001"}, "2026-12-28T16:01:00Z",
            )
            assert transport.agy_runner.get_cached_conversation_id("G1", tier="sandbox") is None
            assert transport.agy_runner.get_cached_conversation_id("G1", tier="host") is None
            assert transport.get_subagent_result("G1", "sub_keep1")["result"] == "保留内容"

            # Archive FIFO cap at 20 and survives restart (no TTL)
            for idx in range(25):
                transport.record_subagent_result(
                    "G1", goal=f"第{idx}次查询", status="completed", result=f"结果{idx}",
                    result_id=f"sub_fifo_{idx:02d}", created_at=1000.0 + idx,
                )
            reloaded, _, _ = _make_transport(tmp_path)
            all_entries = reloaded.search_subagent_results("G1", limit=20)
            assert len(all_entries) == 20
            assert all_entries[0]["result_id"] == "sub_fifo_24"
            assert all_entries[-1]["result_id"] == "sub_fifo_05"
            assert reloaded.get_subagent_result("G1", "sub_fifo_00") is None
            assert reloaded.get_subagent_result("G1", "sub_fifo_05")["result"] == "结果5"

        asyncio.run(_run_retry_and_cross_topic())

    def test_external_agent_runner_abstraction_custom_backend_and_backend_session_isolation(self, tmp_path):
        from types import MappingProxyType

        # 1) Built-in "agy" factory + unknown backend raises ValueError
        built = create_agent_runner("agy", state_path=tmp_path / "sessions.json")
        assert isinstance(built, ExternalAgentRunner)
        assert isinstance(built, AgyAgentRunner)
        assert built.backend_name == "agy"
        with pytest.raises(ValueError, match="Unknown external agent backend"):
            create_agent_runner("nonexistent-backend")

        # 2) Backend-scoped persistence: foreign "codex" session is NEVER loaded by "agy"
        #    and is preserved untouched when "agy" saves its own session.
        shared_state = tmp_path / "qq_chat_bot_agent_sessions.json"
        cid_codex = "aaaaaaaa-1111-2222-3333-444444444444"
        cid_agy = "bbbbbbbb-1111-2222-3333-444444444444"
        shared_state.write_text(
            json.dumps({
                "version": 2,
                "sessions": {
                    "codex::G1::sandbox": {
                        "backend": "codex",
                        "conversation_id": cid_codex,
                        "last_used_at": 9999999999.0,
                        "num_turns": 2,
                        "last_input_tokens": 5000,
                    }
                },
            }),
            encoding="utf-8",
        )
        agy = AgyAgentRunner(state_path=shared_state)
        assert agy.get_conversation_id("G1", is_pure_admin=False) is None
        agy.set_cached_conversation_id("G1", cid_agy, tier="sandbox", num_turns=1, last_input_tokens=11000)
        assert agy.get_conversation_id("G1", is_pure_admin=False) == cid_agy
        persisted = json.loads(shared_state.read_text(encoding="utf-8"))
        assert persisted["sessions"]["codex::G1::sandbox"]["conversation_id"] == cid_codex
        assert persisted["sessions"]["agy::G1::sandbox"]["conversation_id"] == cid_agy
        assert persisted["sessions"]["agy::G1::sandbox"]["backend"] == "agy"

        # 3) Register custom fake backend "dummy-codex" & verify end-to-end QQTransport dispatch
        calls: list[dict] = []

        class _DummyCodexRunner(ExternalAgentRunner):
            def __init__(self, **kwargs):
                self._cids: dict[tuple[str, str], str] = {}

            @property
            def backend_name(self) -> str:
                return "dummy-codex"

            def build_prompt(self, user_text, *, speaker_label="", prior_context="", image_paths=()):
                return user_text

            async def run(self, group_id, user_text, **kwargs):
                calls.append({"group_id": group_id, "user_text": user_text, **kwargs})
                tier = self.select_tier(
                    is_pure_admin=bool(kwargs.get("is_pure_admin")),
                    admin_use_host=bool(kwargs.get("admin_use_host")),
                )
                self._cids[(group_id, tier)] = "codex-conv-001"
                return AgentRunResult(
                    ok=True,
                    text="dummy-codex 核实完毕",
                    conversation_id="codex-conv-001",
                    backend=self.backend_name,
                    num_turns=1,
                )

            async def cancel(self, group_id: str) -> bool:
                return True

            def clear_conversation(self, group_id: str, *, tier=None) -> None:
                if tier is None:
                    for k in [k for k in self._cids if k[0] == group_id]:
                        self._cids.pop(k, None)
                else:
                    self._cids.pop((group_id, tier), None)

            def get_conversation_id(self, group_id, *, is_pure_admin=False, admin_use_host=False, now=None):
                tier = self.select_tier(is_pure_admin=is_pure_admin, admin_use_host=admin_use_host)
                return self._cids.get((group_id, tier))

        register_agent_runner("dummy-codex", _DummyCodexRunner)
        try:
            # Verify ProactiveConfig.from_dict with frozen MappingProxyType parses direct_agent_backend
            cfg = ProactiveConfig.from_dict(MappingProxyType({"direct_agent_backend": "dummy-codex"}))
            assert cfg.direct_agent_backend == "dummy-codex"

            transport, dispatched, _ = _make_transport(
                tmp_path, proactive_extra={"direct_agent_backend": "dummy-codex"}
            )
            assert transport._agent_runner.backend_name == "dummy-codex"
            assert transport._agy_runner is transport._agent_runner

            async def _run_dummy():
                await transport._dispatch_group_to_main(
                    {"group_openid": "G1"}, "m_codex", "/agy 帮我写个脚本", "MEMBER_000002", "2026-12-28T16:10:00Z",
                )
                task = transport._agy_tasks.get("G1")
                if task is not None:
                    await task
                assert len(calls) == 1
                assert calls[0]["user_text"] == "帮我写个脚本"
                assert len(dispatched) == 1
                pending_codex = transport.get_pending_subagent_result("G1")
                assert pending_codex is not None
                assert "dummy-codex 核实完毕" in pending_codex["output"]
                assert transport._agent_runner.get_conversation_id("G1", is_pure_admin=False) == "codex-conv-001"

            asyncio.run(_run_dummy())
        finally:
            unregister_agent_runner("dummy-codex")


    def test_plugin_reload_preserves_live_transport_and_warns_when_unregistered(self, tmp_path, caplog):
        """Plugin re-activation/reload must NOT unregister an active QQTransport;
        only QQTransport.disconnect() owns unregistration, and missing transport logs a warning."""
        import importlib
        import logging
        from types import SimpleNamespace

        tools_mod = _load_pkg_module("tools")
        _on_llm_request = tools_mod._on_llm_request
        _on_tool_before_call = tools_mod._on_tool_before_call
        _on_tool_edit_args = tools_mod._on_tool_edit_args
        transports = tools_mod.transports

        # 1) Root plugin must not register a setup teardown that clears live transports on reload.
        root_pkg = importlib.import_module("qqbot_plugin")
        assert getattr(root_pkg.plugin, "initializer", None) is None

        transport, _, _ = _make_transport(tmp_path)
        transports.register(transport, profile="default")
        try:
            transport.permissions.reset_turn_actors("G_RELOAD", "MEMBER_000002", session_id="sid_reload")
            transport.record_subagent_result(
                "G_RELOAD",
                goal="查项链",
                status="completed",
                result="魔像圣符 +47 精魂 +2 近战",
                result_id="sub_reload01",
            )
            transport.set_turn_tool_mode("G_RELOAD", "none")

            ctx = SimpleNamespace(
                services=SimpleNamespace(profile="default", profiles=SimpleNamespace(active="default")),
                session=SimpleNamespace(session_id="sid_reload", origin=None, key="agent:main:qqbot:group:G_RELOAD"),
            )
            llm_ev = SimpleNamespace(
                session_id="sid_reload",
                platform="qqbot",
                request={
                    "model": "gpt-6.3-astra",
                    "messages": [{"role": "user", "content": "这个项链怎么样"}],
                    "tools": [{"type": "function", "function": {"name": "terminal", "parameters": {}}}],
                },
            )
            rep = _on_llm_request(ctx, llm_ev)
            assert rep is not None
            assert rep.request["tool_choice"] == "none"
            assert len(rep.request["messages"]) == 3
            assert "sub_reload01" in rep.request["messages"][-1]["content"]

            block = _on_tool_before_call(ctx, SimpleNamespace(tool_name="terminal", args={"command": "ls"}, session_id="sid_reload", platform="qqbot"))
            assert block is not None

            # Simulate real disconnect unregistering transport -> subsequent qqbot calls emit WARNING.
            transports.unregister(transport, profile="default")
            with caplog.at_level(logging.WARNING, logger=tools_mod.logger.name):
                assert _on_llm_request(ctx, llm_ev) is None
                assert _on_tool_before_call(ctx, SimpleNamespace(tool_name="terminal", args={"command": "ls"}, session_id="sid_reload", platform="qqbot")) is None
                assert _on_tool_edit_args(ctx, SimpleNamespace(tool_name="terminal", args={"command": "ls"}, session_id="sid_reload", platform="qqbot")) is None
            warn_text = "\n".join(rec.getMessage() for rec in caplog.records if rec.levelno >= logging.WARNING)
            assert "llm_request skipped: no active QQTransport registered" in warn_text
            assert "tool.before_call skipped: no active QQTransport registered" in warn_text
            assert "tool.edit_args skipped: no active QQTransport registered" in warn_text
        finally:
            transports.unregister(transport, profile="default")


    def test_profile_from_services_prefers_sdk_profile_and_active(self, tmp_path):
        """Both tools._profile_from_services and QQTransport honor hermes_sdk Services.profile / Profiles.active."""
        from types import SimpleNamespace

        adapter_mod = _load_pkg_module("adapter")
        tools_mod = _load_pkg_module("tools")
        QQTransport = adapter_mod.QQTransport
        _get_transport = tools_mod._get_transport
        _profile_from_services = tools_mod._profile_from_services
        transports = tools_mod.transports

        assert _profile_from_services(SimpleNamespace(profile="work")) == "work"
        assert _profile_from_services(SimpleNamespace(profiles=SimpleNamespace(active="staging"))) == "staging"
        assert _profile_from_services(SimpleNamespace(profiles=SimpleNamespace(current="legacy"))) == "legacy"

        work_services = SimpleNamespace(profile="work", profiles=SimpleNamespace(active="work", names=("default", "work")))
        t_default, _, _ = _make_transport(tmp_path / "d")
        t_work = QQTransport(
            SimpleNamespace(enabled=True, extra={"app_id": "a", "client_secret": "s"}),
            services=work_services,
        )
        assert t_work._profile_name == "work"

        transports.register(t_default, profile="default")
        transports.register(t_work, profile="work")
        try:
            assert _get_transport(SimpleNamespace(services=work_services)) is t_work
            assert _get_transport(SimpleNamespace(services=SimpleNamespace(profile="default"))) is t_default
        finally:
            transports.unregister(t_default, profile="default")
            transports.unregister(t_work, profile="work")


    def test_resolve_group_id_for_context_uses_session_service_key(self, tmp_path):
        """_resolve_group_id_for_context falls back to hermes_sdk SessionService.key when origin/sessions.json are absent."""
        from types import SimpleNamespace

        tools_mod = _load_pkg_module("tools")
        _resolve_group_id_for_context = tools_mod._resolve_group_id_for_context

        transport, _, _ = _make_transport(tmp_path)
        ctx = SimpleNamespace(
            session=SimpleNamespace(
                session_id="sid_unknown",
                origin=None,
                key="agent:main:qqbot:group:G_FROM_SDK_KEY",
            )
        )
        event = SimpleNamespace(session_id="sid_unknown")
        assert _resolve_group_id_for_context(transport, ctx, event) == "G_FROM_SDK_KEY"


    def test_agy_followup_cancel_does_not_poison_replacement_run(self, tmp_path):
        """Regression test for the 2026-12-31 10:27 race:
        Task 1 receives CancelledError AFTER Task 2 has already started running.
        Per-invocation cancellation isolation ensures Task 2 completes ok=True (not cancelled=True)."""
        agy_mod = _load_pkg_module("agy_runner")
        AgyAgentRunner = agy_mod.AgyAgentRunner

        runner = AgyAgentRunner(state_path=tmp_path / "sessions.json")
        t2_started = asyncio.Event()
        allow_t1_unwind = asyncio.Event()
        allow_t2_finish = asyncio.Event()
        procs: list[object] = []

        class _FakeProc:
            def __init__(self, idx: int) -> None:
                self.idx = idx
                self.returncode: int | None = None
                self.terminated = False
                self.killed = False
                self._wait_evt = asyncio.Event()

            def terminate(self) -> None:
                self.terminated = True

            def kill(self) -> None:
                self.killed = True
                self.returncode = -9
                self._wait_evt.set()

            async def wait(self) -> int:
                if self.idx == 1:
                    await allow_t1_unwind.wait()
                self.returncode = -15 if self.returncode is None else self.returncode
                return self.returncode

            async def communicate(self):
                if self.idx == 1:
                    await asyncio.sleep(60)
                    return b"", b""
                t2_started.set()
                await allow_t2_finish.wait()
                self.returncode = 0
                payload = json.dumps({
                    "status": "SUCCESS",
                    "conversation_id": "11111111-2222-3333-4444-555555555555",
                    "result": "怒火上限与荣耀机制核实结论",
                    "num_turns": 2,
                    "usage": {"input_tokens": 1200, "cache_read_tokens": 800},
                }).encode("utf-8")
                return payload, b""

        async def _fake_exec(*argv, **kwargs):
            p = _FakeProc(len(procs) + 1)
            procs.append(p)
            return p

        async def _scenario():
            with mock.patch.object(agy_mod.asyncio, "create_subprocess_exec", side_effect=_fake_exec):
                t1 = asyncio.create_task(runner.run("G_RACE", "第一条问题", is_pure_admin=False))
                while len(procs) < 1:
                    await asyncio.sleep(0.01)

                # Cancel Task 1 (schedules CancelledError) and immediately launch Task 2 BEFORE Task 1 unwinds
                runner.cancel_sync("G_RACE")
                t1.cancel()
                t2 = asyncio.create_task(runner.run("G_RACE", "第一条+怒火上限补充", is_pure_admin=False))
                await asyncio.wait_for(t2_started.wait(), timeout=2.0)

                # Now let Task 1 finish its CancelledError handler while Task 2 is actively running
                allow_t1_unwind.set()
                with pytest.raises(asyncio.CancelledError):
                    await t1

                # Now let Task 2 finish cleanly — it MUST NOT be falsely marked cancelled!
                allow_t2_finish.set()
                res2 = await asyncio.wait_for(t2, timeout=2.0)
                assert res2.ok is True
                assert res2.cancelled is False
                assert "怒火上限与荣耀机制核实结论" in res2.text
                assert procs[0].terminated is True
                assert procs[1].terminated is False

        asyncio.run(_scenario())


    def test_cancel_inflight_agent_async_awaits_task_settlement(self, tmp_path):
        """_cancel_inflight_agent_async awaits the cancelled AGY task so cleanup finishes
        before the followup task starts."""
        transport, _, _ = _make_transport(tmp_path)
        events: list[str] = []

        async def _slow_cleanup():
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                await asyncio.sleep(0.05)
                events.append("old_cleaned_up")
                raise

        async def _scenario():
            task = asyncio.create_task(_slow_cleanup())
            transport._agy_tasks["G_SETTLE"] = task
            await asyncio.sleep(0.01)

            cancelled = await transport._cancel_inflight_agent_async("G_SETTLE")
            events.append("new_starts")
            assert cancelled is True
            assert task.done()
            assert events == ["old_cleaned_up", "new_starts"]

        asyncio.run(_scenario())


    def test_orphaned_cancelled_agy_releases_busy_lock_and_drains_queue(self, tmp_path):
        """If _run_agy_and_polish returns res.cancelled with no replacement task, it releases
        the group's busy lock and drains queued turns; if replaced by a followup, it leaves
        the new turn untouched."""
        ar_mod = _load_pkg_module("agent_runner")
        AgentRunResult = ar_mod.AgentRunResult

        transport, dispatched, _ = _make_transport(tmp_path)
        transport._agent_runner = mock.MagicMock()
        transport._agent_runner.backend_name = "agy"

        async def _cancelled_run(*args, **kwargs):
            return AgentRunResult(ok=False, cancelled=True, error="cancelled", backend="agy")

        transport._agent_runner.run = mock.AsyncMock(side_effect=_cancelled_run)
        transport._drain_next_queued_turn = mock.AsyncMock()

        async def _scenario():
            # Case A: Orphaned cancellation (no replacement task) -> busy lock MUST be released
            transport._active_turns["G_ORPHAN"] = pj_mod.ActiveTurnContext(
                turn_id="t1", group_id="G_ORPHAN", msg_id="m_orphan",
                speaker_id="U1", speaker_label="U1", trigger_text="q1",
            )
            transport.proactive_judge.mark_busy("G_ORPHAN")
            await transport._run_agy_and_polish(
                d={"group_openid": "G_ORPHAN"}, group_openid="G_ORPHAN", msg_id="m_orphan",
                member="U1", speaker_label="U1", timestamp="2026-12-31T10:27:00Z",
                agy_user_text="q1", prior_context_text="", final_text="q1",
                agy_image_paths=[], non_image_attachments=None,
                is_pure_admin=False, is_followup=False,
            )
            assert "G_ORPHAN" not in transport._active_turns
            assert transport.proactive_judge.is_busy("G_ORPHAN") is False
            transport._drain_next_queued_turn.assert_awaited_once_with("G_ORPHAN")
            assert len(dispatched) == 0

            # Case B: Replaced by a newer followup turn (different msg_id) -> MUST NOT clear new turn
            transport._drain_next_queued_turn.reset_mock()
            transport._active_turns["G_ORPHAN"] = pj_mod.ActiveTurnContext(
                turn_id="t2", group_id="G_ORPHAN", msg_id="m_newer_followup",
                speaker_id="U1", speaker_label="U1", trigger_text="q1+q2",
            )
            transport.proactive_judge.mark_busy("G_ORPHAN")
            await transport._run_agy_and_polish(
                d={"group_openid": "G_ORPHAN"}, group_openid="G_ORPHAN", msg_id="m_old_cancelled",
                member="U1", speaker_label="U1", timestamp="2026-12-31T10:26:00Z",
                agy_user_text="q1", prior_context_text="", final_text="q1",
                agy_image_paths=[], non_image_attachments=None,
                is_pure_admin=False, is_followup=False,
            )
            assert "G_ORPHAN" in transport._active_turns
            assert transport._active_turns["G_ORPHAN"].msg_id == "m_newer_followup"
            assert transport.proactive_judge.is_busy("G_ORPHAN") is True
            transport._drain_next_queued_turn.assert_not_awaited()

        asyncio.run(_scenario())


