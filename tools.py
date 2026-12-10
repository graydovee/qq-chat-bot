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
            "buffered": st["buffered"],
            "undelivered": st["undelivered"],
            "last_delivered_seq": st["last_delivered_seq"],
        })
    return json.dumps(
        {
            "ok": True,
            "global_proactive_enabled": adapter.proactive_judge.config.enabled,
            "global_heat": adapter.proactive_judge.config.heat,
            "groups": rows,
        },
        ensure_ascii=False,
    )


# ── Slash command handlers ──

async def cmd_qq_proactive(raw_args: str) -> str:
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
    target_group = parts[1].strip() if len(parts) > 1 else None
    if action in ("on", "true", "1", "enable"):
        adapter.proactive_judge.set_enabled(True, group_id=target_group)
        scope = f"群 {target_group}" if target_group else "全局"
        return f"已开启 {scope} 的 QQ 主动消息开关。"
    if action in ("off", "false", "0", "disable"):
        adapter.proactive_judge.set_enabled(False, group_id=target_group)
        scope = f"群 {target_group}" if target_group else "全局"
        return f"已关闭 {scope} 的 QQ 主动消息开关。"
    return "用法：/qq-proactive [on|off|status] [group_id]"


async def cmd_qq_heat(raw_args: str) -> str:
    adapter = get_active_adapter()
    if adapter is None:
        return "QQ Bot 当前未运行。"
    parts = (raw_args or "").strip().split()
    if not parts:
        return "用法：/qq-heat <0-100> [group_id]（0=不主动，30=克制，50=适中，80=活跃）"
    try:
        val = int(parts[0])
    except ValueError:
        return "热值必须是 0 到 100 的整数。"
    target_group = parts[1].strip() if len(parts) > 1 else None
    clamped = adapter.proactive_judge.set_heat(val, group_id=target_group)
    scope = f"群 {target_group}" if target_group else "全局"
    return f"已将 {scope} 的 QQ 主动热值设为 {clamped}/100。"


async def cmd_qq_window(raw_args: str) -> str:
    adapter = get_active_adapter()
    if adapter is None:
        return "QQ Bot 当前未运行。"
    parts = (raw_args or "").strip().split()
    action = parts[0].lower() if parts else "status"
    target_group = parts[1].strip() if len(parts) > 1 else None
    if action == "clear":
        if target_group:
            adapter.group_window.clear(target_group)
            return f"已清空群 {target_group} 的滑动窗口缓存。"
        for g in adapter.group_window.list_groups():
            adapter.group_window.clear(g["group_id"])
        return "已清空所有 QQ 群的滑动窗口缓存。"
    rows = json.loads(handle_qq_list_groups({}))
    lines = [
        f"QQ 群滑动窗口（上限 {adapter.group_window.max_messages} 条 / {adapter.group_window.ttl_seconds} 秒）："
    ]
    for g in rows["groups"]:
        lines.append(
            f"· {g['group_id']}: 缓存={g['buffered']}条, 未读={g['undelivered']}条, 游标seq={g['last_delivered_seq']}"
        )
    return "\n".join(lines)


def register_tools_and_commands(ctx) -> None:
    """Register QQ proactive tools and slash commands with Hermes plugin context."""
    if hasattr(ctx, "register_command"):
        ctx.register_command(
            name="qq-proactive",
            handler=cmd_qq_proactive,
            description="开关或查看 QQ 群主动消息（/qq-proactive on|off|status [group_id]）",
        )
        ctx.register_command(
            name="qq-heat",
            handler=cmd_qq_heat,
            description="调整 QQ 群主动搭话热值 0-100（/qq-heat <0-100> [group_id]）",
        )
        ctx.register_command(
            name="qq-window",
            handler=cmd_qq_window,
            description="查看或清空 QQ 群滑动窗口（/qq-window [status|clear] [group_id]）",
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
