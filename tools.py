"""Agent tools and runtime slash commands for qq-chat-bot.

Exposes:
- Agent tools:
  - ``qq_send_group_message``: Proactively send a text/image message to an
    allowlisted QQ group (no ``msg_id`` required).
  - ``qq_get_group_window``: Read-only peek at a group's sliding window.
  - ``qq_list_groups``: List allowlisted/known QQ groups and their proactive
    heat/switch/window status.
- Slash commands (work from any connected Hermes channel):
  - ``/qq-proactive [on|off|status] [group_id]``
  - ``/qq-heat <0-100> [group_id]``
  - ``/qq-window [status|clear] [group_id]``
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Optional

from .permissions import VALID_MODES, extract_member_key

logger = logging.getLogger(__name__)

_ACTIVE_ADAPTER: Any = None


def set_active_adapter(adapter: Any) -> None:
    global _ACTIVE_ADAPTER
    _ACTIVE_ADAPTER = adapter


def get_active_adapter() -> Any:
    return _ACTIVE_ADAPTER


def _run_coro_sync(coro):
    """Run an async coroutine from a synchronous tool handler."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    # If invoked from an executor thread with no running loop this won't hit;
    # if somehow on the event loop thread, schedule thread-safely.
    fut = asyncio.run_coroutine_threadsafe(coro, loop)
    return fut.result(timeout=30)


def handle_qq_send_group_message(args: dict[str, Any], **kwargs) -> str:
    del kwargs
    adapter = get_active_adapter()
    if adapter is None:
        return json.dumps({"ok": False, "error": "QQ Bot adapter is not running"}, ensure_ascii=False)
    group_id = str(args.get("group_id") or "").strip()
    text = str(args.get("text") or "").strip()
    image_url = str(args.get("image_url") or "").strip() or None
    if not group_id or not text:
        return json.dumps({"ok": False, "error": "group_id and text are required"}, ensure_ascii=False)

    loop = getattr(adapter, "_loop", None)
    coro = adapter.send_proactive_group(group_id, text, image_url=image_url)
    if loop is not None and loop.is_running():
        fut = asyncio.run_coroutine_threadsafe(coro, loop)
        res = fut.result(timeout=30)
    else:
        res = _run_coro_sync(coro)
    return json.dumps(
        {"ok": bool(res.success), "message_id": getattr(res, "message_id", None), "error": getattr(res, "error", None)},
        ensure_ascii=False,
    )


def handle_qq_get_group_window(args: dict[str, Any], **kwargs) -> str:
    del kwargs
    adapter = get_active_adapter()
    if adapter is None:
        return json.dumps({"ok": False, "error": "QQ Bot adapter is not running"}, ensure_ascii=False)
    group_id = str(args.get("group_id") or "").strip()
    limit = int(args.get("limit") or 20)
    if not group_id:
        return json.dumps({"ok": False, "error": "group_id is required"}, ensure_ascii=False)
    entries = adapter.group_window.peek_recent(group_id, limit=limit)
    st = adapter.group_window.status(group_id)
    return json.dumps(
        {
            "ok": True,
            "group_id": group_id,
            "status": st,
            "messages": [e.format_line() for e in entries],
        },
        ensure_ascii=False,
    )


def handle_qq_list_groups(args: dict[str, Any], **kwargs) -> str:
    del args, kwargs
    adapter = get_active_adapter()
    if adapter is None:
        return json.dumps({"ok": False, "error": "QQ Bot adapter is not running"}, ensure_ascii=False)
    allow_set = list(getattr(adapter, "_group_allow_from", []) or [])
    known = {g["group_id"]: g for g in adapter.group_window.list_groups()}
    all_ids = sorted(set(allow_set) | set(known.keys()))
    rows = []
    for gid in all_ids:
        st = adapter.group_window.status(gid)
        rows.append({
            "group_id": gid,
            "allowlisted": gid in allow_set,
            "proactive_enabled": adapter.proactive_judge.effective_enabled(gid),
            "heat": adapter.proactive_judge.effective_heat(gid),
            "smart_context_filter": adapter.proactive_judge.effective_smart_context_filter(gid),
            "buffered": st["buffered"],
            "undelivered": st["undelivered"],
            "last_delivered_seq": st["last_delivered_seq"],
        })
    g_enabled = (
        adapter.proactive_judge._global_enabled_override
        if adapter.proactive_judge._global_enabled_override is not None
        else adapter.proactive_judge.config.enabled
    )
    g_heat = (
        adapter.proactive_judge._global_heat_override
        if adapter.proactive_judge._global_heat_override is not None
        else adapter.proactive_judge.config.heat
    )
    g_filter = (
        adapter.proactive_judge._global_smart_filter_override
        if adapter.proactive_judge._global_smart_filter_override is not None
        else adapter.proactive_judge.config.smart_context_filter
    )
    return json.dumps(
        {
            "ok": True,
            "global_proactive_enabled": g_enabled,
            "global_heat": g_heat,
            "global_smart_context_filter": g_filter,
            "groups": rows,
        },
        ensure_ascii=False,
    )


# ── Slash command handlers ──

def _resolve_target_scope(extra_tokens: list[str], source: Any, cmd_example: str) -> tuple[Optional[str], bool, Optional[str]]:
    """Resolve command target: --global -> global; <group_id> -> specific group;
    otherwise current QQ group from *source*."""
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
    if source is not None:
        chat_type = str(getattr(source, "chat_type", "") or "").lower()
        chat_id = str(getattr(source, "chat_id", "") or "").strip()
        platform = str(getattr(getattr(source, "platform", None), "value", getattr(source, "platform", "")) or "").lower()
        if chat_type == "group" and chat_id and platform == "qqbot":
            return chat_id, False, None
    return None, False, f"当前不在 QQ 群聊中，请指定群 ID 或加 --global（例如：{cmd_example} <group_id> 或 {cmd_example} --global）"


def _source_identity(source: Any) -> tuple[str, str, str]:
    """Return ``(platform, chat_type, user_id)`` from a Hermes SessionSource."""
    if source is None:
        return "cli", "dm", ""
    platform = str(getattr(getattr(source, "platform", None), "value", getattr(source, "platform", "")) or "").lower()
    chat_type = str(getattr(source, "chat_type", "") or "").lower()
    user_id = str(getattr(source, "user_id", "") or "").strip()
    return platform, chat_type, user_id


def _require_super_admin(adapter, source: Any) -> Optional[str]:
    platform, _, user_id = _source_identity(source)
    if platform in ("", "cli", "local"):
        return None
    if adapter.permissions.is_super_admin(user_id):
        return None
    return "权限不足：仅超级管理员可执行此命令。"


def _require_admin(adapter, source: Any, group_id: Optional[str] = None) -> Optional[str]:
    platform, chat_type, user_id = _source_identity(source)
    if platform in ("", "cli", "local"):
        return None
    eff_gid = group_id or (str(getattr(source, "chat_id", "") or "") if chat_type == "group" else None)
    if adapter.permissions.is_admin(user_id, group_id=eff_gid):
        return None
    return "权限不足：仅超级管理员或本群授权管理员可执行此命令。"


async def cmd_qq_proactive(raw_args: str, *, source: Any = None) -> str:
    adapter = get_active_adapter()
    if adapter is None:
        return "QQ Bot 当前未运行。"
    parts = (raw_args or "").strip().split()
    if not parts or parts[0].lower() == "status":
        rows = json.loads(handle_qq_list_groups({}))
        lines = [f"QQ 主动消息状态（全局开关: {'开' if rows['global_proactive_enabled'] else '关'}，全局热值: {rows['global_heat']}）："]
        for g in rows["groups"]:
            lines.append(
                f"· {g['group_id']}: 主动={'开' if g['proactive_enabled'] else '关'}, "
                f"热值={g['heat']}, 窗口={g['buffered']}条(未读{g['undelivered']}条)"
            )
        return "\n".join(lines)

    action = parts[0].lower()
    if action in ("on", "true", "1", "enable"):
        target_group, is_global, err = _resolve_target_scope(parts[1:], source, "/qq-proactive on")
        if err:
            return err
        deny = _require_super_admin(adapter, source) if is_global else _require_admin(adapter, source, target_group)
        if deny:
            return deny
        adapter.proactive_judge.set_enabled(True, group_id=None if is_global else target_group)
        scope = "全局" if is_global else f"群 {target_group}"
        return f"已开启 {scope} 的 QQ 主动消息开关。"
    if action in ("off", "false", "0", "disable"):
        target_group, is_global, err = _resolve_target_scope(parts[1:], source, "/qq-proactive off")
        if err:
            return err
        deny = _require_super_admin(adapter, source) if is_global else _require_admin(adapter, source, target_group)
        if deny:
            return deny
        adapter.proactive_judge.set_enabled(False, group_id=None if is_global else target_group)
        scope = "全局" if is_global else f"群 {target_group}"
        return f"已关闭 {scope} 的 QQ 主动消息开关。"
    return "用法：/qq-proactive [on|off|status] [group_id|--global]"


async def cmd_qq_heat(raw_args: str, *, source: Any = None) -> str:
    adapter = get_active_adapter()
    if adapter is None:
        return "QQ Bot 当前未运行。"
    parts = (raw_args or "").strip().split()
    if not parts:
        return "用法：/qq-heat <0-100> [group_id|--global]（0=不主动，30=克制，50=适中，80=活跃）"
    try:
        val = int(parts[0])
    except ValueError:
        return "热值必须是 0 到 100 的整数。"
    target_group, is_global, err = _resolve_target_scope(parts[1:], source, f"/qq-heat {val}")
    if err:
        return err
    deny = _require_super_admin(adapter, source) if is_global else _require_admin(adapter, source, target_group)
    if deny:
        return deny
    clamped = adapter.proactive_judge.set_heat(val, group_id=None if is_global else target_group)
    scope = "全局" if is_global else f"群 {target_group}"
    return f"已将 {scope} 的 QQ 主动热值设为 {clamped}/100。"


async def cmd_qq_window(raw_args: str, *, source: Any = None) -> str:
    adapter = get_active_adapter()
    if adapter is None:
        return "QQ Bot 当前未运行。"
    parts = (raw_args or "").strip().split()
    action = parts[0].lower() if parts else "status"
    if action == "clear":
        target_group, is_global, err = _resolve_target_scope(parts[1:], source, "/qq-window clear")
        if err:
            return err
        deny = _require_super_admin(adapter, source) if is_global else _require_admin(adapter, source, target_group)
        if deny:
            return deny
        if is_global:
            for g in adapter.group_window.list_groups():
                adapter.group_window.clear(g["group_id"])
            return "已清空所有 QQ 群的滑动窗口缓存。"
        adapter.group_window.clear(target_group)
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
        target_group, is_global, err = _resolve_target_scope(parts[2:], source, f"/qq-window filter {sub}")
        if err:
            return err
        deny = _require_super_admin(adapter, source) if is_global else _require_admin(adapter, source, target_group)
        if deny:
            return deny
        adapter.proactive_judge.set_smart_context_filter(val, group_id=None if is_global else target_group)
        scope = "全局" if is_global else f"群 {target_group}"
        return f"已{'开启' if val else '关闭'} {scope} 的智能上下文筛选。"
    rows = json.loads(handle_qq_list_groups({}))
    g_flt = "开" if rows.get("global_smart_context_filter", True) else "关"
    lines = [
        f"QQ 群滑动窗口（上限 {adapter.group_window.max_messages} 条 / {adapter.group_window.ttl_seconds} 秒，全局智能筛选: {g_flt}）："
    ]
    for g in rows["groups"]:
        flt = "开" if g.get("smart_context_filter", True) else "关"
        lines.append(
            f"· {g['group_id']}: 缓存={g['buffered']}条, 未读={g['undelivered']}条, 智能筛选={flt}"
        )
    return "\n".join(lines)


async def cmd_qq_alias(raw_args: str, *, source: Any = None) -> str:
    adapter = get_active_adapter()
    if adapter is None:
        return "QQ Bot 当前未运行。"
    parts = (raw_args or "").strip().split()
    if not parts or parts[0].lower() == "list":
        aliases = adapter.list_member_aliases()
        if not aliases:
            return "尚未配置群成员别名。用法：/qq-alias <@群友|openid或后6位> <昵称>"
        lines = ["QQ 群成员别名映射："]
        for k, v in sorted(aliases.items()):
            lines.append(f"· {k} -> {v}")
        return "\n".join(lines)
    deny = _require_admin(adapter, source)
    if deny:
        return deny
    if parts[0].lower() in ("del", "rm", "remove") and len(parts) >= 2:
        key = extract_member_key(parts[1]) or parts[1].strip()
        ok = adapter.delete_member_alias(key)
        return f"已删除别名 {key}。" if ok else f"未找到运行期别名 {key}（若在 config.yaml 中请改配置）。"
    if len(parts) >= 2:
        key = extract_member_key(parts[0])
        if not key:
            return "请使用 @群友 或有效的 OpenID（完整或后6位）。用法：/qq-alias <@群友|openid> <昵称>"
        name = " ".join(parts[1:]).strip()
        adapter.set_member_alias(key, name)
        return f"已将群成员 {key} 的称呼设为「{name}」。"
    return "用法：/qq-alias [list | <@群友|openid或后6位> <昵称> | del <key>]"


async def cmd_qq_perm(raw_args: str, *, source: Any = None) -> str:
    adapter = get_active_adapter()
    if adapter is None:
        return "QQ Bot 当前未运行。"
    parts = (raw_args or "").strip().split()
    action = parts[0].lower() if parts else "status"

    if action == "status":
        known = sorted(set(adapter._group_allow_from) | {g["group_id"] for g in adapter.group_window.list_groups()})
        snap = adapter.permissions.status_snapshot(known_groups=known)
        sb_state = "运行中" if snap["sandbox_running"] else "未运行"
        lines = [
            f"QQ 群工具权限状态（默认模式: {snap['default_mode']}，沙箱容器 {snap['sandbox_container']}: {sb_state}）：",
            f"· 超级管理员: {', '.join(adapter.resolve_speaker_label(x) for x in snap['super_admins']) or '(未配置)'}",
            f"· 全局管理员: {', '.join(adapter.resolve_speaker_label(x) for x in snap['global_admins']) or '(无)'}",
        ]
        for gid, ginfo in snap["groups"].items():
            adm_str = ", ".join(adapter.resolve_speaker_label(x) for x in ginfo["admins"]) or "无"
            lines.append(f"· 群 {gid}: 模式={ginfo['mode']}, 管理员=[{adm_str}]")
        return "\n".join(lines)

    if action == "members":
        target_group, is_global, err = _resolve_target_scope(parts[1:], source, "/qq-perm members")
        if err and not is_global:
            return err
        gids = [g["group_id"] for g in adapter.group_window.list_groups()] if is_global else [target_group]
        lines = ["近期发过言的群成员（可用 @群友 或 OpenID 授权）："]
        found = 0
        for gid in gids:
            if not gid:
                continue
            entries = adapter.group_window.peek_recent(gid, limit=30)
            latest_by_user: dict[str, Any] = {}
            for e in entries:
                if e.role == "user" and e.sender_id:
                    latest_by_user[e.sender_id] = e
            for uid, e in latest_by_user.items():
                role = "超管" if adapter.permissions.is_super_admin(uid) else (
                    "管理员" if adapter.permissions.is_admin(uid, group_id=gid) else "普通"
                )
                label = adapter.resolve_speaker_label(uid)
                snippet = e.content[:24].replace("\n", " ")
                lines.append(f"· {label} ({role}) | openid={uid} | 最近: {snippet}")
                found += 1
        if found == 0:
            return "当前窗口内暂无近期发言记录。"
        return "\n".join(lines)

    # All mutating /qq-perm subcommands strictly require super_admin
    deny = _require_super_admin(adapter, source)
    if deny:
        return deny

    if action == "mode":
        if len(parts) < 2 or parts[1].lower() not in VALID_MODES:
            return f"用法：/qq-perm mode <{'|'.join(VALID_MODES)}> [group_id|--global]"
        mode = parts[1].lower()
        target_group, is_global, err = _resolve_target_scope(parts[2:], source, f"/qq-perm mode {mode}")
        if err:
            return err
        adapter.permissions.set_mode(mode, group_id=None if is_global else target_group)
        scope = "全局默认" if is_global else f"群 {target_group}"
        return f"已将 {scope} 的高危工具权限模式设为 `{mode}`。"

    if action in ("grant", "add"):
        if len(parts) < 2:
            return "用法：/qq-perm grant <@群友|openid或后6位> [group_id|--global]"
        member_tok = parts[1]
        target_group, is_global, err = _resolve_target_scope(parts[2:], source, f"/qq-perm grant {member_tok}")
        if err:
            return err
        try:
            key = adapter.permissions.grant_admin(member_tok, group_id=None if is_global else target_group)
        except ValueError as exc:
            return str(exc)
        scope = "全局" if is_global else f"群 {target_group}"
        return f"已授予 {adapter.resolve_speaker_label(key)} 在 {scope} 的管理员权限（可使用宿主机 terminal/file/execute_code）。"

    if action in ("revoke", "del", "rm"):
        if len(parts) < 2:
            return "用法：/qq-perm revoke <@群友|openid或后6位> [group_id|--global]"
        member_tok = parts[1]
        target_group, is_global, err = _resolve_target_scope(parts[2:], source, f"/qq-perm revoke {member_tok}")
        if err:
            return err
        try:
            key, removed = adapter.permissions.revoke_admin(member_tok, group_id=None if is_global else target_group)
        except ValueError as exc:
            return str(exc)
        scope = "全局" if is_global else f"群 {target_group}"
        if not removed:
            return f"{adapter.resolve_speaker_label(key)} 当前不在 {scope} 管理员名单中。"
        return f"已撤销 {adapter.resolve_speaker_label(key)} 在 {scope} 的管理员权限。"

    return (
        "用法：\n"
        "· /qq-perm status\n"
        "· /qq-perm members [group_id]\n"
        "· /qq-perm mode <sandbox|strict-sandbox|none|host> [group_id|--global]\n"
        "· /qq-perm grant <@群友|openid或后6位> [group_id|--global]\n"
        "· /qq-perm revoke <@群友|openid或后6位> [group_id|--global]"
    )


# ── Hermes lifecycle hooks for QQ group sandbox & RBAC ──

def _hook_pre_gateway_dispatch(event=None, gateway=None, session_store=None, **kwargs) -> None:
    del gateway, kwargs
    adapter = get_active_adapter()
    if adapter is None or event is None:
        return
    src = getattr(event, "source", None)
    platform, chat_type, user_id = _source_identity(src)
    if platform != "qqbot" or chat_type != "group":
        return
    group_id = str(getattr(src, "chat_id", "") or "").strip()
    if not group_id:
        return
    session_id: Optional[str] = None
    if session_store is not None:
        try:
            # Resolve existing session_id if already present for this group
            for key_candidate in (
                f"agent:main:qqbot:group:{group_id}",
                f"qqbot:group:{group_id}",
            ):
                entry = session_store.get(key_candidate) if hasattr(session_store, "get") else None
                if entry is not None:
                    sid = getattr(entry, "session_id", None) or (entry.get("session_id") if isinstance(entry, dict) else None)
                    if sid:
                        session_id = str(sid)
                        break
        except Exception:
            pass
    adapter.permissions.bind_group_turn(group_id, user_id, session_id=session_id)


def _hook_subagent_start(
    parent_session_id: str = "",
    session_id: str = "",
    child_session_id: str = "",
    **kwargs,
) -> None:
    del kwargs
    adapter = get_active_adapter()
    if adapter is None:
        return
    child = child_session_id or session_id
    if parent_session_id and child:
        adapter.permissions.inherit_subagent(parent_session_id, child)


def _hook_pre_tool_call(
    tool_name: str = "",
    args: Optional[dict[str, Any]] = None,
    session_id: str = "",
    **kwargs,
) -> Optional[dict[str, Any]]:
    del kwargs
    adapter = get_active_adapter()
    if adapter is None or not tool_name:
        return None
    directive = adapter.permissions.evaluate_tool_call(tool_name, args, session_id=session_id)
    if directive is not None:
        logger.info(
            "[qq-chat-bot] pre_tool_call %s for tool=%s session=%s",
            directive.get("action"), tool_name, session_id,
        )
    return directive


def register_tools_and_commands(ctx) -> None:
    """Register QQ proactive tools, slash commands, and sandbox/RBAC hooks with Hermes."""
    if hasattr(ctx, "register_hook"):
        ctx.register_hook("pre_gateway_dispatch", _hook_pre_gateway_dispatch)
        ctx.register_hook("subagent_start", _hook_subagent_start)
        ctx.register_hook("pre_tool_call", _hook_pre_tool_call)

    if hasattr(ctx, "register_command"):
        ctx.register_command(
            name="qq-proactive",
            handler=cmd_qq_proactive,
            description="开关或查看 QQ 群主动消息（/qq-proactive on|off|status [group_id|--global]）",
        )
        ctx.register_command(
            name="qq-heat",
            handler=cmd_qq_heat,
            description="调整 QQ 群主动搭话热值 0-100（/qq-heat <0-100> [group_id|--global]）",
        )
        ctx.register_command(
            name="qq-window",
            handler=cmd_qq_window,
            description="查看/清空窗口或开关智能筛选（/qq-window [status|clear|filter on|off] [group_id|--global]）",
        )
        ctx.register_command(
            name="qq-alias",
            handler=cmd_qq_alias,
            description="管理 QQ 群成员称呼别名（/qq-alias [list | <@群友|openid或后6位> <昵称>]）",
        )
        ctx.register_command(
            name="qq-perm",
            handler=cmd_qq_perm,
            description="QQ 群沙箱与高危工具权限控制（/qq-perm [status|members|mode|grant|revoke]）",
        )

    if hasattr(ctx, "register_tool"):
        ctx.register_tool(
            name="qq_send_group_message",
            toolset="qqbot",
            schema={
                "name": "qq_send_group_message",
                "description": (
                    "Proactively send a text (and optional image URL) message to an allowlisted QQ group "
                    "using Tencent official QQ Bot API v2 (no inbound msg_id required)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "group_id": {"type": "string", "description": "Target QQ group OpenID (must be allowlisted)."},
                        "text": {"type": "string", "description": "Plain-text message content to send."},
                        "image_url": {"type": "string", "description": "Optional public image URL to attach."},
                    },
                    "required": ["group_id", "text"],
                },
            },
            handler=handle_qq_send_group_message,
            description="Proactively send a message to an allowlisted QQ group",
        )
        ctx.register_tool(
            name="qq_get_group_window",
            toolset="qqbot",
            schema={
                "name": "qq_get_group_window",
                "description": "Inspect recent messages in a QQ group's sliding window (read-only).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "group_id": {"type": "string", "description": "Target QQ group OpenID."},
                        "limit": {"type": "integer", "description": "Max recent messages to return (default 20)."},
                    },
                    "required": ["group_id"],
                },
            },
            handler=handle_qq_get_group_window,
            description="Read recent messages from a QQ group's sliding window",
        )
        ctx.register_tool(
            name="qq_list_groups",
            toolset="qqbot",
            schema={
                "name": "qq_list_groups",
                "description": "List known/allowlisted QQ groups with proactive switch, heat (0-100), and window status.",
                "parameters": {"type": "object", "properties": {}},
            },
            handler=handle_qq_list_groups,
            description="List known QQ groups and proactive status",
        )
