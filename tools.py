"""Agent tools, slash commands, and typed lifecycle hooks for qq-chat-bot (hermes_sdk).

Replaces the legacy ``register_tools_and_commands(ctx)`` + global ``_ACTIVE_ADAPTER``
singleton with declarative ``hermes_sdk`` registrations:
- ``@tools_plugin.tool`` with Pydantic ``ToolParams`` (native async, no ``_run_coro_sync``)
- ``@tools_plugin.command`` receiving ``CommandContext``
- ``@tools_plugin.on(...)`` for ``gateway.before_dispatch``, ``subagent.started``,
  ``tool.edit_args``, ``tool.before_call``, ``turn.end``, ``turn.interrupted``
"""

import asyncio
import json
import logging
import threading
from collections.abc import Mapping
from typing import Any, Optional

from pydantic import Field

from .permissions import VALID_MODES, extract_member_key

try:
    from hermes_sdk import (
        CommandContext,
        HookContext,
        Plugin,
        ToolCall,
        ToolParams,
        gateway as sdk_gateway,
        middleware as sdk_middleware,
        subagent as sdk_subagent,
        tool as sdk_tool,
        turn as sdk_turn,
    )
    from hermes_sdk.actions import ModifyArgs, ToolBlock
    from hermes_sdk.middleware import (
        EffortEdit,
        MiddlewareContext,
        ModelRequest,
        ReplaceRequest,
    )
    from hermes_sdk.projection import thaw as sdk_thaw

    HERMES_SDK_AVAILABLE = True
except ImportError:  # Local Windows dev/test environment without hermes_sdk installed
    HERMES_SDK_AVAILABLE = False
    CommandContext = Any  # type: ignore[assignment,misc]
    HookContext = Any  # type: ignore[assignment,misc]
    MiddlewareContext = Any  # type: ignore[assignment,misc]
    ModelRequest = Any  # type: ignore[assignment,misc]
    ToolCall = Any  # type: ignore[assignment,misc]
    sdk_gateway = None  # type: ignore[assignment]
    sdk_middleware = None  # type: ignore[assignment]
    sdk_subagent = None  # type: ignore[assignment]
    sdk_tool = None  # type: ignore[assignment]
    sdk_turn = None  # type: ignore[assignment]

    from pydantic import BaseModel

    def sdk_thaw(value: Any) -> Any:  # type: ignore[misc]
        if isinstance(value, Mapping):
            return {k: sdk_thaw(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [sdk_thaw(v) for v in value]
        return value

    class ToolParams(BaseModel):  # type: ignore[no-redef]
        pass

    class ModifyArgs:  # type: ignore[no-redef]
        def __init__(self, patch: dict[str, Any]) -> None:
            self.patch = patch

    class ToolBlock:  # type: ignore[no-redef]
        def __init__(self, message: str) -> None:
            self.message = message

    class EffortEdit:  # type: ignore[no-redef]
        def __init__(self, effort: Optional[str], carrier: Optional[str] = None, enabled: Optional[bool] = None) -> None:
            self.effort = effort
            self.carrier = carrier
            self.enabled = enabled

    class ReplaceRequest:  # type: ignore[no-redef]
        def __init__(
            self,
            *,
            request: Mapping[str, Any],
            reasoning: Optional[EffortEdit] = None,
            source: Optional[str] = None,
            reason: Optional[str] = None,
            name: Optional[str] = None,
        ) -> None:
            self.request = request
            self.reasoning = reasoning
            self.source = source
            self.reason = reason
            self.name = name

    class Plugin:  # type: ignore[no-redef]
        def tool(self, *args: Any, **kwargs: Any):
            return lambda fn: fn

        def command(self, *args: Any, **kwargs: Any):
            return lambda fn: fn

        def on(self, *args: Any, **kwargs: Any):
            return lambda fn: fn

        def middleware(self, *args: Any, **kwargs: Any):
            return lambda fn: fn


logger = logging.getLogger(__name__)


# ── Profile-scoped transport registry (replaces legacy global _ACTIVE_ADAPTER) ──


class TransportRegistry:
    """Thread-safe profile-scoped registry of live QQTransport instances."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._by_profile: dict[str, Any] = {}

    @staticmethod
    def _profile_key(profile: Optional[str] = None) -> str:
        return str(profile or "default").strip() or "default"

    def register(self, transport: Any, *, profile: Optional[str] = None) -> None:
        key = self._profile_key(profile)
        with self._lock:
            self._by_profile[key] = transport

    def unregister(self, transport: Any = None, *, profile: Optional[str] = None) -> None:
        key = self._profile_key(profile)
        with self._lock:
            if transport is None or self._by_profile.get(key) is transport:
                self._by_profile.pop(key, None)

    def get(self, *, profile: Optional[str] = None) -> Any:
        key = self._profile_key(profile)
        with self._lock:
            found = self._by_profile.get(key)
            if found is not None:
                return found
            if len(self._by_profile) == 1:
                return next(iter(self._by_profile.values()))
            return None

    def clear(self) -> None:
        with self._lock:
            self._by_profile.clear()


transports = TransportRegistry()


def _profile_from_services(services: Any) -> Optional[str]:
    if services is None:
        return None
    direct = getattr(services, "profile", None)
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    profiles = getattr(services, "profiles", None)
    if profiles is not None:
        for attr in ("active", "current"):
            val = getattr(profiles, attr, None)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def _is_qqbot_call(ctx: Any, event: Any) -> bool:
    """Return True if *event* or *ctx.session* explicitly identifies the ``qqbot`` platform."""
    plat = str(getattr(event, "platform", "") or "").strip().lower()
    if plat == "qqbot":
        return True
    if ctx is not None:
        try:
            origin = ctx.session.origin
            if origin is not None and str(getattr(origin, "platform", "") or "").strip().lower() == "qqbot":
                return True
        except Exception:
            pass
        try:
            skey = str(getattr(ctx.session, "key", None) or getattr(ctx.session, "session_key", None) or "")
            if ":qqbot:" in skey:
                return True
        except Exception:
            pass
    return False


def _get_transport(ctx: Any = None) -> Any:
    services = None
    if ctx is not None:
        try:
            services = ctx.services
        except Exception:
            services = None
    return transports.get(profile=_profile_from_services(services))


# ── Pydantic ToolParams schemas ──


class SendGroupMessageParams(ToolParams):
    group_id: str = Field(..., description="Target QQ group OpenID (must be allowlisted).")
    text: str = Field(..., description="Plain-text message content to send.")
    image_url: Optional[str] = Field(default=None, description="Optional public image URL to attach.")


class GetGroupWindowParams(ToolParams):
    group_id: str = Field(..., description="Target QQ group OpenID.")
    limit: int = Field(default=20, ge=1, le=100, description="Max recent messages to return (default 20).")


class SubagentResultParams(ToolParams):
    result_id: str = Field(
        default="latest",
        description="Result ID to inspect, 'latest' for the most recent lookup, or 'list' to list/search recent lookups.",
    )
    query: str = Field(
        default="",
        description="Optional keyword to search recent subagent lookup goals and results in this QQ group.",
    )
    limit: int = Field(default=10, ge=1, le=20, description="Max entries to return when listing or searching.")


# ── Sub-plugin (included by root plugin in __init__.py) ──

tools_plugin = Plugin()


# ── Agent tools ──


@tools_plugin.tool(
    toolset="qqbot",
    emoji="🐧",
    summary="Proactively send a message to an allowlisted QQ group",
)
def qq_send_group_message(call: ToolCall, params: SendGroupMessageParams) -> str:
    """Proactively send a text (and optional image URL) message to an allowlisted QQ group
    using Tencent official QQ Bot API v2 (no inbound msg_id required)."""
    transport = _get_transport(call)
    if transport is None:
        return json.dumps({"ok": False, "error": "QQ Bot transport is not running"}, ensure_ascii=False)
    group_id = params.group_id.strip()
    text = params.text.strip()
    image_url = (params.image_url or "").strip() or None
    if not group_id or not text:
        return json.dumps({"ok": False, "error": "group_id and text are required"}, ensure_ascii=False)

    coro = transport.send_proactive_group(group_id, text, image_url=image_url)
    loop = getattr(transport, "_loop", None)
    if loop is not None and loop.is_running():
        res = asyncio.run_coroutine_threadsafe(coro, loop).result(timeout=30)
    else:
        res = asyncio.run(coro)
    return json.dumps(
        {
            "ok": bool(res.success),
            "message_id": getattr(res, "message_id", None),
            "error": getattr(res, "error", None),
        },
        ensure_ascii=False,
    )


@tools_plugin.tool(
    toolset="qqbot",
    emoji="🪟",
    summary="Read recent messages from a QQ group's sliding window",
)
def qq_get_group_window(call: ToolCall, params: GetGroupWindowParams) -> str:
    """Inspect recent messages in a QQ group's sliding window (read-only)."""
    transport = _get_transport(call)
    if transport is None:
        return json.dumps({"ok": False, "error": "QQ Bot transport is not running"}, ensure_ascii=False)
    group_id = params.group_id.strip()
    if not group_id:
        return json.dumps({"ok": False, "error": "group_id is required"}, ensure_ascii=False)
    entries = transport.group_window.peek_recent(group_id, limit=params.limit)
    st = transport.group_window.status(group_id)
    return json.dumps(
        {
            "ok": True,
            "group_id": group_id,
            "status": st,
            "messages": [e.format_line() for e in entries],
        },
        ensure_ascii=False,
    )


@tools_plugin.tool(
    toolset="qqbot",
    emoji="🔎",
    summary="Read cached external subagent lookup results for the current QQ group",
)
def qq_get_subagent_result(call: ToolCall, params: SubagentResultParams) -> str:
    """Read cached subagent lookup results strictly scoped to the current QQ group (read-only)."""
    transport = _get_transport(call)
    if transport is None:
        return json.dumps({"ok": False, "error": "QQ Bot transport is not running"}, ensure_ascii=False)
    group_id = _resolve_group_id_for_context(transport, call, None)
    if not group_id:
        return json.dumps({"ok": False, "error": "当前不在 QQ 群聊上下文中，无法读取群内查询归档。"}, ensure_ascii=False)

    rid = (params.result_id or "latest").strip()
    query = (params.query or "").strip()
    if query or rid.lower() == "list":
        entries = transport.search_subagent_results(group_id, query=query, limit=params.limit)
        return json.dumps(
            {
                "ok": True,
                "mode": "search" if query else "list",
                "count": len(entries),
                "entries": entries,
            },
            ensure_ascii=False,
        )

    rec = transport.get_subagent_result(group_id, rid)
    if rec is None:
        return json.dumps(
            {"ok": False, "error": f"未找到对应的查询结果（result_id={rid}）。"},
            ensure_ascii=False,
        )
    out: dict[str, Any] = {
        "ok": True,
        "result_id": rec["result_id"],
        "goal": rec["goal"],
        "status": rec["status"],
        "created_at": rec["created_at"],
    }
    if rec["status"] == "completed":
        out["result"] = rec["result"]
    else:
        out["error"] = rec["error"] or "暂未查到相关实时数据"
    return json.dumps(out, ensure_ascii=False)


@tools_plugin.tool(
    toolset="qqbot",
    emoji="📋",
    summary="List known QQ groups and proactive status",
)
def qq_list_groups(call: ToolCall) -> str:
    """List known/allowlisted QQ groups with proactive switch, heat (0-100), and window status."""
    transport = _get_transport(call)
    if transport is None:
        return json.dumps({"ok": False, "error": "QQ Bot transport is not running"}, ensure_ascii=False)
    return json.dumps(_build_groups_snapshot(transport), ensure_ascii=False)


def _build_groups_snapshot(transport: Any) -> dict[str, Any]:
    allow_set = list(getattr(transport, "_group_allow_from", []) or [])
    known = {g["group_id"]: g for g in transport.group_window.list_groups()}
    all_ids = sorted(set(allow_set) | set(known.keys()))
    rows = []
    for gid in all_ids:
        st = transport.group_window.status(gid)
        rows.append({
            "group_id": gid,
            "allowlisted": gid in allow_set,
            "proactive_enabled": transport.proactive_judge.effective_enabled(gid),
            "heat": transport.proactive_judge.effective_heat(gid),
            "smart_context_filter": transport.proactive_judge.effective_smart_context_filter(gid),
            "buffered": st["buffered"],
            "undelivered": st["undelivered"],
            "last_delivered_seq": st["last_delivered_seq"],
            "busy": gid in getattr(transport, "_active_turns", {}),
            "queued": len(getattr(transport, "_queued_group_turns", {}).get(gid, ())),
        })
    pj = transport.proactive_judge
    return {
        "ok": True,
        "global_proactive_enabled": (
            pj._global_enabled_override
            if getattr(pj, "_global_enabled_override", None) is not None
            else pj.config.enabled
        ),
        "global_heat": (
            pj._global_heat_override
            if getattr(pj, "_global_heat_override", None) is not None
            else pj.config.heat
        ),
        "global_smart_context_filter": (
            pj._global_smart_filter_override
            if getattr(pj, "_global_smart_filter_override", None) is not None
            else pj.config.smart_context_filter
        ),
        "groups": rows,
    }


# ── Command identity / scope helpers ──


def _parse_command_identity(ctx: Any) -> tuple[str, str, str, str]:
    """Extract ``(platform, chat_type, chat_id, user_id)`` from ``CommandContext``."""
    if ctx is None:
        return "cli", "dm", "", ""
    platform = str(getattr(ctx, "platform", "") or "").strip().lower()
    chat_type = ""
    chat_id = ""
    user_id = ""

    # Try CommandContext.session.origin first (richest typed source in hermes_sdk)
    try:
        origin = ctx.session.origin
    except Exception:
        origin = None
    if origin is not None:
        platform = platform or str(getattr(origin, "platform", "") or "").strip().lower()
        chat_type = str(getattr(origin, "chat_type", "") or "").strip().lower()
        chat_id = str(getattr(origin, "chat_id", "") or "").strip()
        user_id = str(getattr(origin, "user_id", "") or "").strip()

    # Fallback: parse session_key ("agent:<ns>:qqbot:group:<chat_id>[:<user_id>]")
    skey = str(getattr(ctx, "session_key", "") or "").strip()
    if skey and (not chat_type or not chat_id):
        parts = skey.split(":")
        if len(parts) >= 5 and parts[0] == "agent":
            platform = platform or parts[2].lower()
            chat_type = chat_type or parts[3].lower()
            chat_id = chat_id or parts[4]
            if len(parts) > 5 and not user_id:
                user_id = parts[5]

    return platform, chat_type, chat_id, user_id


def _resolve_target_scope(
    extra_tokens: list[str], ctx: Any, cmd_example: str
) -> tuple[Optional[str], bool, Optional[str]]:
    is_global = False
    positional: list[str] = []
    for tok in extra_tokens:
        if tok in ("--global", "-g"):
            is_global = True
        else:
            positional.append(tok)
    if is_global:
        return None, True, None
    if positional:
        return positional[0].strip(), False, None
    platform, chat_type, chat_id, _ = _parse_command_identity(ctx)
    if chat_type == "group" and chat_id and platform == "qqbot":
        return chat_id, False, None
    return (
        None,
        False,
        f"当前不在 QQ 群聊中，请指定群 ID 或加 --global（例如：{cmd_example} <group_id> 或 {cmd_example} --global）",
    )


def _require_super_admin(transport: Any, ctx: Any) -> Optional[str]:
    platform, _, _, user_id = _parse_command_identity(ctx)
    if platform in ("", "cli", "local"):
        return None
    if transport.permissions.is_super_admin(user_id):
        return None
    return "权限不足：仅超级管理员可执行此命令。"


def _require_admin(transport: Any, ctx: Any, group_id: Optional[str] = None) -> Optional[str]:
    platform, chat_type, chat_id, user_id = _parse_command_identity(ctx)
    if platform in ("", "cli", "local"):
        return None
    eff_gid = group_id or (chat_id if chat_type == "group" else None)
    if transport.permissions.is_admin(user_id, group_id=eff_gid):
        return None
    return "权限不足：仅超级管理员或本群授权管理员可执行此命令。"


# ── Slash commands ──


@tools_plugin.command(
    "qq-proactive",
    description="开关或查看 QQ 群主动消息（/qq-proactive on|off|status [group_id|--global]）",
    busy_policy="dispatch",
)
def cmd_qq_proactive(ctx: CommandContext, raw_args: str) -> str:
    transport = _get_transport(ctx)
    if transport is None:
        return "QQ Bot 当前未运行。"
    parts = (raw_args or "").strip().split()
    if not parts or parts[0].lower() == "status":
        rows = _build_groups_snapshot(transport)
        lines = [
            f"QQ 主动消息状态（全局开关: {'开' if rows['global_proactive_enabled'] else '关'}，"
            f"全局热值: {rows['global_heat']}）："
        ]
        for g in rows["groups"]:
            lines.append(
                f"· {g['group_id']}: 主动={'开' if g['proactive_enabled'] else '关'}, "
                f"热值={g['heat']}, 窗口={g['buffered']}条(未读{g['undelivered']}条), "
                f"状态={'忙碌' if g['busy'] else '空闲'}(排队{g['queued']})"
            )
        return "\n".join(lines)

    action = parts[0].lower()
    if action in ("on", "true", "1", "enable"):
        target_group, is_global, err = _resolve_target_scope(parts[1:], ctx, "/qq-proactive on")
        if err:
            return err
        deny = _require_super_admin(transport, ctx) if is_global else _require_admin(transport, ctx, target_group)
        if deny:
            return deny
        transport.proactive_judge.set_enabled(True, group_id=None if is_global else target_group)
        scope = "全局" if is_global else f"群 {target_group}"
        return f"已开启 {scope} 的 QQ 主动消息开关。"
    if action in ("off", "false", "0", "disable"):
        target_group, is_global, err = _resolve_target_scope(parts[1:], ctx, "/qq-proactive off")
        if err:
            return err
        deny = _require_super_admin(transport, ctx) if is_global else _require_admin(transport, ctx, target_group)
        if deny:
            return deny
        transport.proactive_judge.set_enabled(False, group_id=None if is_global else target_group)
        scope = "全局" if is_global else f"群 {target_group}"
        return f"已关闭 {scope} 的 QQ 主动消息开关。"
    return "用法：/qq-proactive [on|off|status] [group_id|--global]"


@tools_plugin.command(
    "qq-heat",
    description="调整 QQ 群主动搭话热值 0-100（/qq-heat <0-100> [group_id|--global]）",
    busy_policy="dispatch",
)
def cmd_qq_heat(ctx: CommandContext, raw_args: str) -> str:
    transport = _get_transport(ctx)
    if transport is None:
        return "QQ Bot 当前未运行。"
    parts = (raw_args or "").strip().split()
    if not parts:
        return "用法：/qq-heat <0-100> [group_id|--global]（0=不主动，30=克制，50=适中，80=活跃）"
    try:
        val = int(parts[0])
    except ValueError:
        return "热值必须是 0 到 100 的整数。"
    target_group, is_global, err = _resolve_target_scope(parts[1:], ctx, f"/qq-heat {val}")
    if err:
        return err
    deny = _require_super_admin(transport, ctx) if is_global else _require_admin(transport, ctx, target_group)
    if deny:
        return deny
    clamped = transport.proactive_judge.set_heat(val, group_id=None if is_global else target_group)
    scope = "全局" if is_global else f"群 {target_group}"
    return f"已将 {scope} 的 QQ 主动热值设为 {clamped}/100。"


@tools_plugin.command(
    "qq-window",
    description="查看/清空窗口或开关智能筛选（/qq-window [status|clear|filter on|off] [group_id|--global]）",
    busy_policy="dispatch",
)
def cmd_qq_window(ctx: CommandContext, raw_args: str) -> str:
    transport = _get_transport(ctx)
    if transport is None:
        return "QQ Bot 当前未运行。"
    parts = (raw_args or "").strip().split()
    action = parts[0].lower() if parts else "status"
    if action == "clear":
        target_group, is_global, err = _resolve_target_scope(parts[1:], ctx, "/qq-window clear")
        if err:
            return err
        deny = _require_super_admin(transport, ctx) if is_global else _require_admin(transport, ctx, target_group)
        if deny:
            return deny
        if is_global:
            for g in transport.group_window.list_groups():
                transport.group_window.clear(g["group_id"])
            return "已清空所有 QQ 群的滑动窗口缓存。"
        transport.group_window.clear(target_group)
        return f"已清空群 {target_group} 的滑动窗口缓存。"
    if action == "filter":
        if len(parts) < 2:
            return "用法：/qq-window filter on|off [group_id|--global]"
        sub = parts[1].lower()
        if sub in ("on", "true", "1", "enable"):
            val = True
        elif sub in ("off", "false", "0", "disable"):
            val = False
        else:
            return "用法：/qq-window filter on|off [group_id|--global]"
        target_group, is_global, err = _resolve_target_scope(parts[2:], ctx, f"/qq-window filter {sub}")
        if err:
            return err
        deny = _require_super_admin(transport, ctx) if is_global else _require_admin(transport, ctx, target_group)
        if deny:
            return deny
        transport.proactive_judge.set_smart_context_filter(val, group_id=None if is_global else target_group)
        scope = "全局" if is_global else f"群 {target_group}"
        return f"已{'开启' if val else '关闭'} {scope} 的智能上下文筛选。"
    rows = _build_groups_snapshot(transport)
    g_flt = "开" if rows.get("global_smart_context_filter", True) else "关"
    lines = [
        f"QQ 群滑动窗口（上限 {transport.group_window.max_messages} 条 / "
        f"{transport.group_window.ttl_seconds} 秒，全局智能筛选: {g_flt}）："
    ]
    for g in rows["groups"]:
        flt = "开" if g.get("smart_context_filter", True) else "关"
        lines.append(f"· {g['group_id']}: 缓存={g['buffered']}条, 未读={g['undelivered']}条, 智能筛选={flt}")
    return "\n".join(lines)


@tools_plugin.command(
    "qq-alias",
    description="管理 QQ 群成员称呼别名（/qq-alias [list | <@群友|openid或后6位> <昵称>]）",
    busy_policy="dispatch",
)
def cmd_qq_alias(ctx: CommandContext, raw_args: str) -> str:
    transport = _get_transport(ctx)
    if transport is None:
        return "QQ Bot 当前未运行。"
    parts = (raw_args or "").strip().split()
    if not parts or parts[0].lower() == "list":
        aliases = transport.list_member_aliases()
        if not aliases:
            return "尚未配置群成员别名。用法：/qq-alias <@群友|openid或后6位> <昵称>"
        lines = ["QQ 群成员别名映射："]
        for k, v in sorted(aliases.items()):
            lines.append(f"· {k} -> {v}")
        return "\n".join(lines)
    deny = _require_admin(transport, ctx)
    if deny:
        return deny
    if parts[0].lower() in ("del", "rm", "remove") and len(parts) >= 2:
        key = extract_member_key(parts[1]) or parts[1].strip()
        ok = transport.delete_member_alias(key)
        return f"已删除别名 {key}。" if ok else f"未找到运行期别名 {key}（若在 config.yaml 中请改配置）。"
    if len(parts) >= 2:
        key = extract_member_key(parts[0])
        if not key:
            return "请使用 @群友 或有效的 OpenID（完整或后6位）。用法：/qq-alias <@群友|openid> <昵称>"
        name = " ".join(parts[1:]).strip()
        transport.set_member_alias(key, name)
        return f"已将群成员 {key} 的称呼设为「{name}」。"
    return "用法：/qq-alias [list | <@群友|openid或后6位> <昵称> | del <key>]"


@tools_plugin.command(
    "qq-perm",
    description="QQ 群沙箱与高危工具权限控制（/qq-perm [status|members|mode|grant|revoke]）",
    busy_policy="dispatch",
)
def cmd_qq_perm(ctx: CommandContext, raw_args: str) -> str:
    transport = _get_transport(ctx)
    if transport is None:
        return "QQ Bot 当前未运行。"
    parts = (raw_args or "").strip().split()
    action = parts[0].lower() if parts else "status"

    if action == "status":
        known = sorted(
            set(getattr(transport, "_group_allow_from", []) or [])
            | {g["group_id"] for g in transport.group_window.list_groups()}
        )
        snap = transport.permissions.status_snapshot(known_groups=known)
        sb_state = "运行中" if snap["sandbox_running"] else "未运行"
        lines = [
            f"QQ 群工具权限状态（默认模式: {snap['default_mode']}，沙箱容器 {snap['sandbox_container']}: {sb_state}）：",
            f"· 超级管理员: {', '.join(transport.resolve_speaker_label(x) for x in snap['super_admins']) or '(未配置)'}",
            f"· 全局管理员: {', '.join(transport.resolve_speaker_label(x) for x in snap['global_admins']) or '(无)'}",
        ]
        for gid, ginfo in snap["groups"].items():
            adm_str = ", ".join(transport.resolve_speaker_label(x) for x in ginfo["admins"]) or "无"
            lines.append(f"· 群 {gid}: 模式={ginfo['mode']}, 管理员=[{adm_str}]")
        return "\n".join(lines)

    if action == "members":
        target_group, is_global, err = _resolve_target_scope(parts[1:], ctx, "/qq-perm members")
        if err and not is_global:
            return err
        gids = [g["group_id"] for g in transport.group_window.list_groups()] if is_global else [target_group]
        lines = ["近期发过言的群成员（可用 @群友 或 OpenID 授权）："]
        found = 0
        for gid in gids:
            if not gid:
                continue
            entries = transport.group_window.peek_recent(gid, limit=30)
            latest_by_user: dict[str, Any] = {}
            for e in entries:
                if e.role == "user" and e.sender_id:
                    latest_by_user[e.sender_id] = e
            for uid, e in latest_by_user.items():
                role = (
                    "超管"
                    if transport.permissions.is_super_admin(uid)
                    else ("管理员" if transport.permissions.is_admin(uid, group_id=gid) else "普通")
                )
                label = transport.resolve_speaker_label(uid)
                snippet = e.content[:24].replace("\n", " ")
                lines.append(f"· {label} ({role}) | openid={uid} | 最近: {snippet}")
                found += 1
        if found == 0:
            return "当前窗口内暂无近期发言记录。"
        return "\n".join(lines)

    # Mutating /qq-perm subcommands strictly require super_admin
    deny = _require_super_admin(transport, ctx)
    if deny:
        return deny

    if action == "mode":
        if len(parts) < 2 or parts[1].lower() not in VALID_MODES:
            return f"用法：/qq-perm mode <{'|'.join(VALID_MODES)}> [group_id|--global]"
        mode = parts[1].lower()
        target_group, is_global, err = _resolve_target_scope(parts[2:], ctx, f"/qq-perm mode {mode}")
        if err:
            return err
        transport.permissions.set_mode(mode, group_id=None if is_global else target_group)
        scope = "全局默认" if is_global else f"群 {target_group}"
        return f"已将 {scope} 的高危工具权限模式设为 `{mode}`。"

    if action in ("grant", "add"):
        if len(parts) < 2:
            return "用法：/qq-perm grant <@群友|openid或后6位> [group_id|--global]"
        member_tok = parts[1]
        target_group, is_global, err = _resolve_target_scope(parts[2:], ctx, f"/qq-perm grant {member_tok}")
        if err:
            return err
        try:
            key = transport.permissions.grant_admin(member_tok, group_id=None if is_global else target_group)
        except ValueError as exc:
            return str(exc)
        scope = "全局" if is_global else f"群 {target_group}"
        return f"已授予 {transport.resolve_speaker_label(key)} 在 {scope} 的管理员权限（可使用宿主机 terminal/file/execute_code）。"

    if action in ("revoke", "del", "rm"):
        if len(parts) < 2:
            return "用法：/qq-perm revoke <@群友|openid或后6位> [group_id|--global]"
        member_tok = parts[1]
        target_group, is_global, err = _resolve_target_scope(parts[2:], ctx, f"/qq-perm revoke {member_tok}")
        if err:
            return err
        try:
            key, removed = transport.permissions.revoke_admin(member_tok, group_id=None if is_global else target_group)
        except ValueError as exc:
            return str(exc)
        scope = "全局" if is_global else f"群 {target_group}"
        if not removed:
            return f"{transport.resolve_speaker_label(key)} 当前不在 {scope} 管理员名单中。"
        return f"已撤销 {transport.resolve_speaker_label(key)} 在 {scope} 的管理员权限。"

    return (
        "用法：\n"
        "· /qq-perm status\n"
        "· /qq-perm members [group_id]\n"
        "· /qq-perm mode <sandbox|strict-sandbox|none|host> [group_id|--global]\n"
        "· /qq-perm grant <@群友|openid或后6位> [group_id|--global]\n"
        "· /qq-perm revoke <@群友|openid或后6位> [group_id|--global]"
    )


# ── Typed hermes_sdk lifecycle hooks ──


def _on_gateway_before_dispatch(ctx: HookContext, event) -> None:
    transport = _get_transport(ctx)
    if transport is None or event is None:
        return
    src = getattr(event, "source_view", None) or {}
    if not isinstance(src, dict):
        src = dict(src)
    platform = str(src.get("platform") or "").strip().lower()
    chat_type = str(src.get("chat_type") or "").strip().lower()
    if platform != "qqbot" or chat_type != "group":
        return
    group_id = str(src.get("chat_id") or "").strip()
    user_id = str(src.get("user_id") or "").strip()
    if not group_id:
        return

    session_id: Optional[str] = None
    try:
        sess = ctx.session
        if sess is not None and getattr(sess, "session_id", None):
            session_id = str(sess.session_id)
    except Exception:
        pass

    # If this group already has an active turn, monotonically ADD the actor so mixed-actor
    # turns immediately downgrade to least-privilege (never escalate!).
    if group_id in getattr(transport, "_active_turns", {}) and transport.permissions.get_turn_actors(group_id):
        transport.permissions.add_turn_actor(group_id, user_id, session_id=session_id)
    else:
        transport.permissions.reset_turn_actors(group_id, user_id, session_id=session_id)


def _on_subagent_started(ctx: HookContext, event) -> None:
    transport = _get_transport(ctx)
    if transport is None or event is None:
        return
    parent_sid = str(getattr(event, "parent_session_id", "") or "")
    child_sid = str(getattr(event, "child_session_id", "") or "")
    if parent_sid and child_sid:
        transport.permissions.inherit_subagent(parent_sid, child_sid)


def _on_tool_edit_args(ctx: HookContext, event) -> Optional[ModifyArgs]:
    transport = _get_transport(ctx)
    if transport is None or event is None:
        if transport is None and _is_qqbot_call(ctx, event):
            logger.warning(
                "[qq-chat-bot] tool.edit_args skipped: no active QQTransport registered (tool=%s)",
                getattr(event, "tool_name", ""),
            )
        return None
    tool_name = str(getattr(event, "tool_name", "") or "")
    if not tool_name:
        return None
    raw_args = getattr(event, "args", None)
    args_dict = dict(raw_args) if raw_args is not None else {}
    session_id = str(getattr(event, "session_id", "") or "")
    directive = transport.permissions.evaluate_tool_call(tool_name, args_dict, session_id=session_id)
    if directive and directive.get("action") == "modify":
        patched = directive.get("args")
        if isinstance(patched, dict):
            logger.info("[qq-chat-bot] tool.edit_args sandboxed tool=%s session=%s", tool_name, session_id)
            return ModifyArgs(patch=patched)
    return None


def _resolve_group_id_for_context(transport: Any, ctx: Any, event: Any) -> Optional[str]:
    """Resolve QQ group OpenID from event.session_id, ctx.session.origin, or session_key."""
    session_id = str(getattr(event, "session_id", "") or "")
    if not session_id and ctx is not None:
        try:
            sess = ctx.session
            if sess is not None and getattr(sess, "session_id", None):
                session_id = str(sess.session_id)
        except Exception:
            pass
    if session_id:
        resolved = transport.permissions.resolve_session_actors(session_id)
        if resolved is not None:
            return resolved[0]

    if ctx is not None:
        try:
            origin = ctx.session.origin
        except Exception:
            origin = None
        if origin is not None:
            platform = str(getattr(origin, "platform", "") or "").strip().lower()
            chat_type = str(getattr(origin, "chat_type", "") or "").strip().lower()
            chat_id = str(getattr(origin, "chat_id", "") or "").strip()
            if platform == "qqbot" and chat_type == "group" and chat_id:
                return chat_id

    skey = str(getattr(event, "session_key", "") or "")
    if not skey and ctx is not None:
        try:
            skey = str(getattr(ctx.session, "key", None) or getattr(ctx.session, "session_key", None) or "")
        except Exception:
            skey = ""
    marker = ":qqbot:group:"
    idx = skey.find(marker)
    if idx >= 0:
        gid = skey[idx + len(marker):].split(":")[0].strip()
        if gid:
            return gid
    return None


def _resolve_effective_turn_tool_mode(transport: Any, group_id: str) -> str:
    """Return ``'none'`` or ``'full'`` for *group_id*, enforcing least-privilege."""
    getter = getattr(transport, "get_turn_tool_mode", None)
    raw_mode = str(getter(group_id) if callable(getter) else "full").strip().lower()
    if raw_mode == "none":
        return "none"
    if raw_mode == "full":
        actors = transport.permissions.get_turn_actors(group_id)
        if actors and not transport.permissions.effective_actors_are_admin(group_id, actors):
            return "none"
    return "full"


_SUBAGENT_RESULT_TOOL_NAME = "qq_get_subagent_result"

_SUBAGENT_RESULT_PARAMS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "result_id": {
            "type": "string",
            "description": "Result ID to inspect, 'latest' for the most recent lookup, or 'list' to list/search recent lookups.",
        },
        "query": {
            "type": "string",
            "description": "Optional keyword to search recent subagent lookup goals and results in this QQ group.",
        },
        "limit": {
            "type": "integer",
            "description": "Max entries to return when listing or searching (1-20).",
        },
    },
    "required": [],
}

_SYNTHETIC_SUBAGENT_CHAT_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": _SUBAGENT_RESULT_TOOL_NAME,
        "description": "Read cached external subagent lookup results for the current QQ group (read-only).",
        "parameters": _SUBAGENT_RESULT_PARAMS_SCHEMA,
    },
}

_SYNTHETIC_SUBAGENT_RESPONSES_TOOL: dict[str, Any] = {
    "type": "function",
    "name": _SUBAGENT_RESULT_TOOL_NAME,
    "description": "Read cached external subagent lookup results for the current QQ group (read-only).",
    "parameters": _SUBAGENT_RESULT_PARAMS_SCHEMA,
}


def _on_llm_request(ctx: MiddlewareContext, event: ModelRequest) -> Optional[ReplaceRequest]:
    """Manage tool exposure on ``turn_tool_mode == 'none'`` QQ group turns:
    1) Turn 1 after an external subagent lookup: inject a synthetic ``qq_get_subagent_result``
       call + output with ``tool_choice='none'`` (guaranteed single-shot reply).
    2) Follow-up ``quick_chat`` turns when the group has archived subagent results: strip all
       heavy/host tools and expose ONLY read-only ``qq_get_subagent_result`` (``tool_choice='auto'``).
    3) ``quick_chat`` turns with no archived results: strip all tools (0 tool schema tokens)."""
    transport = _get_transport(ctx)
    if transport is None or event is None:
        if transport is None and _is_qqbot_call(ctx, event):
            logger.warning(
                "[qq-chat-bot] llm_request skipped: no active QQTransport registered (session=%s)",
                getattr(event, "session_id", ""),
            )
        return None
    group_id = _resolve_group_id_for_context(transport, ctx, event)
    if not group_id:
        return None
    if _resolve_effective_turn_tool_mode(transport, group_id) != "none":
        return None

    raw_req = getattr(event, "request", None)
    if not isinstance(raw_req, Mapping):
        return None
    patched = dict(sdk_thaw(raw_req))

    get_subagent = getattr(transport, "get_pending_subagent_result", None)
    pending_subagent = get_subagent(group_id) if callable(get_subagent) else None

    if isinstance(pending_subagent, Mapping):
        call_id = str(pending_subagent.get("call_id") or "call_subagent_0")
        tool_name = str(pending_subagent.get("tool_name") or _SUBAGENT_RESULT_TOOL_NAME)
        rid = str(pending_subagent.get("result_id") or "latest")
        args_json = json.dumps({"result_id": rid}, ensure_ascii=False)
        output_text = str(pending_subagent.get("output") or "")
        for key in ("parallel_tool_calls", "functions", "function_call"):
            patched.pop(key, None)

        if isinstance(patched.get("input"), list):
            # OpenAI Responses / Codex Responses API
            patched["input"] = list(patched["input"]) + [
                {
                    "type": "function_call",
                    "call_id": call_id,
                    "name": tool_name,
                    "arguments": args_json,
                },
                {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": output_text,
                },
            ]
            patched["tools"] = [dict(_SYNTHETIC_SUBAGENT_RESPONSES_TOOL)]
            patched["tool_choice"] = "none"
        elif isinstance(patched.get("messages"), list):
            # OpenAI Chat Completions API
            patched["messages"] = list(patched["messages"]) + [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": tool_name,
                                "arguments": args_json,
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": tool_name,
                    "content": output_text,
                },
            ]
            patched["tools"] = [dict(_SYNTHETIC_SUBAGENT_CHAT_TOOL)]
            patched["tool_choice"] = "none"
        else:
            patched.pop("tools", None)
            patched.pop("tool_choice", None)

        logger.info(
            "[qq-chat-bot] llm_request injected synthetic %s group=%s result_id=%s call_id=%s",
            tool_name, group_id, rid, call_id,
        )
        return ReplaceRequest(
            request=patched,
            reasoning=EffortEdit(effort="low"),
            reason="qq_chat_bot:synthetic_subagent_toolcall",
        )

    # Branch 2: quick_chat with archived subagent results -> expose ONLY read-only qq_get_subagent_result
    has_results = getattr(transport, "has_subagent_results", None)
    if callable(has_results) and has_results(group_id):
        for key in ("parallel_tool_calls", "functions", "function_call"):
            patched.pop(key, None)
        if isinstance(patched.get("input"), list):
            patched["tools"] = [dict(_SYNTHETIC_SUBAGENT_RESPONSES_TOOL)]
            patched["tool_choice"] = "auto"
        elif isinstance(patched.get("messages"), list):
            patched["tools"] = [dict(_SYNTHETIC_SUBAGENT_CHAT_TOOL)]
            patched["tool_choice"] = "auto"
        else:
            patched.pop("tools", None)
            patched.pop("tool_choice", None)
        logger.info(
            "[qq-chat-bot] llm_request exposed read-only %s only group=%s",
            _SUBAGENT_RESULT_TOOL_NAME, group_id,
        )
        return ReplaceRequest(
            request=patched,
            reasoning=EffortEdit(effort="low"),
            reason="qq_chat_bot:readonly_subagent_archive_only",
        )

    # Branch 3: quick_chat with no archived results -> strip all tools completely
    for key in ("tools", "tool_choice", "parallel_tool_calls", "functions", "function_call"):
        patched.pop(key, None)
    logger.info("[qq-chat-bot] llm_request stripped tools group=%s (turn_tool_mode=none)", group_id)
    return ReplaceRequest(
        request=patched,
        reasoning=EffortEdit(effort="low"),
        reason="qq_chat_bot:turn_tool_mode=none",
    )


def _on_tool_before_call(ctx: HookContext, event) -> Optional[ToolBlock]:
    transport = _get_transport(ctx)
    if transport is None or event is None:
        if transport is None and _is_qqbot_call(ctx, event):
            logger.warning(
                "[qq-chat-bot] tool.before_call skipped: no active QQTransport registered (tool=%s)",
                getattr(event, "tool_name", ""),
            )
        return None
    tool_name = str(getattr(event, "tool_name", "") or "")
    if not tool_name:
        return None
    group_id = _resolve_group_id_for_context(transport, ctx, event)
    if group_id and _resolve_effective_turn_tool_mode(transport, group_id) == "none":
        get_subagent = getattr(transport, "get_pending_subagent_result", None)
        pending_subagent = get_subagent(group_id) if callable(get_subagent) else None
        has_results = getattr(transport, "has_subagent_results", None)
        if (
            tool_name == _SUBAGENT_RESULT_TOOL_NAME
            and pending_subagent is None
            and callable(has_results)
            and has_results(group_id)
        ):
            return None
        logger.info("[qq-chat-bot] tool.before_call blocked tool=%s group=%s (turn_tool_mode=none)", tool_name, group_id)
        return ToolBlock(message="当前为纯文本直答/转述轮次，禁止调用该工具；请直接基于已有信息自然回复。")
    raw_args = getattr(event, "args", None)
    args_dict = dict(raw_args) if raw_args is not None else {}
    session_id = str(getattr(event, "session_id", "") or "")
    directive = transport.permissions.evaluate_tool_call(tool_name, args_dict, session_id=session_id)
    if directive and directive.get("action") == "block":
        msg = str(directive.get("message") or f"工具 `{tool_name}` 被沙箱策略拦截。")
        logger.info("[qq-chat-bot] tool.before_call blocked tool=%s session=%s", tool_name, session_id)
        return ToolBlock(message=msg)
    return None


def _on_turn_end(ctx: HookContext, event) -> None:
    transport = _get_transport(ctx)
    if transport is None or event is None:
        return
    group_id = _resolve_group_id_for_context(transport, ctx, event)
    if group_id:
        clear_mode = getattr(transport, "clear_turn_tool_mode", None)
        if callable(clear_mode):
            clear_mode(group_id)
    session_id = str(getattr(event, "session_id", "") or "")
    if session_id:
        transport.permissions.clear_turn_actors_for_session(session_id)


def _on_turn_interrupted(ctx: HookContext, event) -> None:
    transport = _get_transport(ctx)
    if transport is None or event is None:
        return
    session_key = str(getattr(event, "session_key", "") or "")
    marker = ":qqbot:group:"
    idx = session_key.find(marker)
    if idx >= 0:
        group_id = session_key[idx + len(marker):].split(":")[0]
        if group_id:
            reason = str(getattr(event, "reason", "") or "").lower()
            inv = str(getattr(event, "invalidation_reason", "") or "").lower()
            combined = f"{reason} {inv}"
            logger.debug("[qq-chat-bot] turn.interrupted group=%s reason=%s inv=%s", group_id, reason, inv)
            # Shutdown/restart/drain interrupts MUST preserve persisted recovery state!
            if any(k in combined for k in ("shutdown", "restart", "drain", "sigterm", "sigint")):
                return
            # User-initiated hard stops (/stop, /new, /reset): clear active recovery record
            # while keeping other members' queued turns intact.
            if any(k in combined for k in ("stop", "new", "reset")):
                clear_fn = getattr(transport, "clear_recovery_for_group", None)
                if callable(clear_fn):
                    clear_fn(group_id, keep_queue=True, user_stopped=True)
                transport.permissions.clear_turn_actors(group_id)


if HERMES_SDK_AVAILABLE:
    tools_plugin.on(sdk_gateway.before_dispatch)(_on_gateway_before_dispatch)
    tools_plugin.on(sdk_subagent.started)(_on_subagent_started)
    tools_plugin.on(sdk_tool.edit_args)(_on_tool_edit_args)
    tools_plugin.on(sdk_tool.before_call)(_on_tool_before_call)
    tools_plugin.on(sdk_turn.end)(_on_turn_end)
    tools_plugin.on(sdk_turn.interrupted)(_on_turn_interrupted)
    if sdk_middleware is not None:
        tools_plugin.middleware(sdk_middleware.llm_request)(_on_llm_request)
