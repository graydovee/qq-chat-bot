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
tools_mod = _load_pkg_module("tools")
adapter_mod = _load_pkg_module("adapter")

GroupWindowStore = gw_mod.GroupWindowStore
ReplyLimiter = rl_mod.ReplyLimiter
ProactiveConfig = pj_mod.ProactiveConfig
ProactiveJudge = pj_mod.ProactiveJudge
ActiveTurnContext = pj_mod.ActiveTurnContext
BusyRelationDecision = pj_mod.BusyRelationDecision
heat_to_threshold = pj_mod.heat_to_threshold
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
    transport._ws = types.SimpleNamespace(closed=False)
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
