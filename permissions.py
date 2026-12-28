"""Role-based group tool permissions and Docker sandbox routing for qq-chat-bot.

Security model:
- ``super_admins`` are statically configured in ``config.yaml`` (immutable from chat).
- Only ``super_admins`` (or local CLI) may change group modes or grant/revoke admins via ``/qq-perm``.
- Each QQ group runs in one of 4 modes (default ``sandbox``):
  - ``sandbox``: super_admins and granted admins run natively on the host; ordinary group
    members have ``terminal`` transparently rewritten into the isolated Docker container
    ``qq-sandbox`` (internet enabled, no host filesystem/secrets), file tools jailed to
    ``/tmp/qq-sandbox`` (plus read-only ``~/.hermes/skills``), and ``execute_code``/
    ``process_manage`` blocked.
  - ``strict-sandbox``: everyone in the group (including super_admins) runs inside the sandbox.
  - ``none``: all controlled tools (terminal / file / execute_code / process_manage) are blocked.
  - ``host``: all group members run natively on the host.
- Non-controlled tools (web_search, vision, memory, skills_list, skill_view, MCP, etc.)
  and C2C private DMs are unaffected.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import subprocess
import tempfile
import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

VALID_MODES = ("sandbox", "strict-sandbox", "none", "host")

TERMINAL_TOOLS = frozenset({"terminal"})
SANDBOX_BLOCKED_TOOLS = frozenset({
    "execute_code",
    "process_manage",
    "cronjob_manage",
    "skill_manage",
    "session_search",
    "manage_connections",
    "computer_use",
    "browser_cdp",
    "browser_exec",
    "browser_vault",
    "browser_dialog",
    "qq_send_group_message",
    "read_terminal",
    "close_terminal",
    "delegate_task",
})
READ_FILE_TOOLS = frozenset({"read_file", "search_files"})
WRITE_FILE_TOOLS = frozenset({"write_file", "patch"})
CONTROLLED_TOOLS = TERMINAL_TOOLS | SANDBOX_BLOCKED_TOOLS | READ_FILE_TOOLS | WRITE_FILE_TOOLS

_AGY_BIN_NAMES = frozenset({
    "agy",
    "agy-run",
    "/home/ubuntu/.local/bin/agy",
    "/home/ubuntu/.local/bin/agy-run",
})
_AGY_ALLOWED_VALUE_FLAGS = frozenset({
    "-p", "--print", "--prompt",
    "--mode",
    "--print-timeout",
    "--output-format",
    "--model",
    "--effort",
})
_AGY_ALLOWED_BOOL_FLAGS = frozenset({
    "--dangerously-skip-permissions",
    "--no-server",
    "--disable-slash-commands",
})
_AGY_ALLOWED_MODES = frozenset({"plan", "accept-edits", "auto"})
_AGY_ALLOWED_FORMATS = frozenset({"text", "json"})
_AGY_ALLOWED_EFFORTS = frozenset({"none", "low", "medium", "high", "xhigh", "max"})
_SHELL_UNQUOTED_OPS = frozenset({";", "&", "&&", "|", "||", "<", ">", ">>", "2>", "(", ")", "\n"})

_MENTION_RE = re.compile(r"^<@!?([A-Za-z0-9_-]{6,64})>$")
_OPENID_RE = re.compile(r"^[A-Za-z0-9_-]{6,64}$")


def extract_member_key(raw: str) -> Optional[str]:
    """Extract a normalized uppercase OpenID (or 6-char suffix) from ``@mention`` or raw OpenID.

    Accepts ``<@OPENID>``, ``<@!OPENID>``, full OpenID, or 6+ char OpenID suffix.
    Returns ``None`` for invalid tokens (e.g. arbitrary nicknames).
    """
    tok = str(raw or "").strip()
    if not tok:
        return None
    m = _MENTION_RE.match(tok)
    if m:
        return m.group(1).upper()
    if _OPENID_RE.match(tok):
        return tok.upper()
    return None


@dataclass
class GroupPermConfig:
    mode: Optional[str] = None
    admins: set[str] = field(default_factory=set)


class PermissionManager:
    """Manages QQ group RBAC, Docker sandbox command rewriting, and session attribution."""

    def __init__(
        self,
        *,
        super_admins: Optional[list[str]] = None,
        default_mode: str = "sandbox",
        sandbox_container: str = "qq-sandbox",
        sandbox_workdir: Optional[Path] = None,
        skills_dir: Optional[Path] = None,
        docker_cmd: Optional[list[str]] = None,
        state_path: Optional[Path] = None,
        sessions_json_path: Optional[Path] = None,
        agy_bridge_cmd: Optional[str] = "/home/ubuntu/.local/bin/qq-agy-exec",
        agy_sandbox_workdir: Optional[Path] = None,
    ) -> None:
        self.super_admins: frozenset[str] = frozenset(
            str(x).strip().upper() for x in (super_admins or []) if str(x).strip()
        )
        self._config_default_mode = default_mode if default_mode in VALID_MODES else "sandbox"
        self.sandbox_container = (sandbox_container or "qq-sandbox").strip()
        self.sandbox_workdir = Path(sandbox_workdir or "/tmp/qq-sandbox")
        self.skills_dir = Path(skills_dir or (Path.home() / ".hermes" / "skills"))
        self.docker_cmd = list(docker_cmd) if docker_cmd else self._detect_docker_cmd()
        self.state_path = state_path
        self.sessions_json_path = sessions_json_path
        self.agy_bridge_cmd = str(agy_bridge_cmd or "").strip() or None
        self.agy_sandbox_workdir = Path(agy_sandbox_workdir or "/var/tmp/qq-agy-sandbox/workspace")

        self._lock = threading.RLock()
        self._default_mode_override: Optional[str] = None
        self._global_admins: set[str] = set()
        self._groups: dict[str, GroupPermConfig] = {}

        # Active turn/session tracking for pre_tool_call / tool hooks & subagent_start
        # session_id -> (group_id, frozenset(actor_openids), pinned)
        self._session_context: dict[str, tuple[str, frozenset[str], bool]] = {}
        # group_id -> set of participating actor openids in the currently running turn
        self._active_group_actors: dict[str, set[str]] = {}
        self._active_group_speaker: dict[str, str] = {}         # legacy mirror: last speaker openid

        if self.state_path is not None:
            self._load_state()

    @staticmethod
    def _detect_docker_cmd() -> list[str]:
        """Prefer plain ``docker``; fall back to ``sudo -n docker`` if systemd user
        session hasn't picked up the ``docker`` supplementary group yet."""
        try:
            r = subprocess.run(["docker", "ps", "-q"], capture_output=True, timeout=3)
            if r.returncode == 0:
                return ["docker"]
        except Exception:
            pass
        try:
            r = subprocess.run(["sudo", "-n", "docker", "ps", "-q"], capture_output=True, timeout=3)
            if r.returncode == 0:
                return ["sudo", "-n", "docker"]
        except Exception:
            pass
        return ["docker"]

    def sandbox_container_running(self) -> bool:
        try:
            r = subprocess.run(
                [*self.docker_cmd, "inspect", "-f", "{{.State.Running}}", self.sandbox_container],
                capture_output=True, text=True, timeout=4,
            )
            return r.returncode == 0 and r.stdout.strip().lower() == "true"
        except Exception:
            return False

    # ── Role & mode queries ──

    @staticmethod
    def _matches_member(user_id: str, member_set: set[str] | frozenset[str]) -> bool:
        raw = str(user_id or "").strip().upper()
        if not raw:
            return False
        if raw in member_set:
            return True
        suffix = raw[-6:]
        return suffix in member_set

    def is_super_admin(self, user_id: str) -> bool:
        return self._matches_member(user_id, self.super_admins)

    def is_admin(self, user_id: str, group_id: Optional[str] = None) -> bool:
        if self.is_super_admin(user_id):
            return True
        with self._lock:
            if self._matches_member(user_id, self._global_admins):
                return True
            if group_id:
                gcfg = self._groups.get(group_id)
                if gcfg and self._matches_member(user_id, gcfg.admins):
                    return True
        return False

    def effective_default_mode(self) -> str:
        with self._lock:
            return self._default_mode_override or self._config_default_mode

    def effective_mode(self, group_id: str) -> str:
        with self._lock:
            gcfg = self._groups.get(group_id)
            if gcfg and gcfg.mode in VALID_MODES:
                return gcfg.mode
            return self._default_mode_override or self._config_default_mode

    # ── Runtime mutations (called only after super_admin check) ──

    def set_mode(self, mode: str, *, group_id: Optional[str] = None) -> str:
        m = str(mode or "").strip().lower()
        if m not in VALID_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_MODES}")
        with self._lock:
            if group_id:
                self._groups.setdefault(group_id, GroupPermConfig()).mode = m
            else:
                self._default_mode_override = m
            self._save_state_locked()
        return m

    def grant_admin(self, member_key: str, *, group_id: Optional[str] = None) -> str:
        key = extract_member_key(member_key)
        if not key:
            raise ValueError("请使用 @群友 或有效的 OpenID（完整或后6位）")
        with self._lock:
            if group_id:
                self._groups.setdefault(group_id, GroupPermConfig()).admins.add(key)
            else:
                self._global_admins.add(key)
            self._save_state_locked()
        return key

    def revoke_admin(self, member_key: str, *, group_id: Optional[str] = None) -> tuple[str, bool]:
        key = extract_member_key(member_key)
        if not key:
            raise ValueError("请使用 @群友 或有效的 OpenID（完整或后6位）")
        with self._lock:
            removed = False
            target_set = (
                self._groups.setdefault(group_id, GroupPermConfig()).admins
                if group_id
                else self._global_admins
            )
            # Remove exact match or matching 6-char suffix
            to_drop = {x for x in target_set if x == key or x.endswith(key) or key.endswith(x)}
            if to_drop:
                target_set -= to_drop
                removed = True
                self._save_state_locked()
            return key, removed

    def status_snapshot(self, known_groups: Optional[list[str]] = None) -> dict[str, Any]:
        with self._lock:
            all_gids = sorted(set(self._groups.keys()) | set(known_groups or []))
            return {
                "super_admins": sorted(self.super_admins),
                "default_mode": self.effective_default_mode(),
                "global_admins": sorted(self._global_admins),
                "sandbox_container": self.sandbox_container,
                "sandbox_running": self.sandbox_container_running(),
                "sandbox_workdir": str(self.sandbox_workdir),
                "groups": {
                    gid: {
                        "mode": self.effective_mode(gid),
                        "admins": sorted(self._groups[gid].admins) if gid in self._groups else [],
                    }
                    for gid in all_gids
                },
            }

    # ── Session & subagent context binding (turn-level monotonic least-privilege) ──

    def reset_turn_actors(
        self,
        group_id: str,
        starter_user_id: str,
        *,
        session_id: Optional[str] = None,
    ) -> None:
        """Start a fresh turn for *group_id* owned solely by *starter_user_id*."""
        if not group_id:
            return
        uid = str(starter_user_id or "").strip()
        actors = {uid} if uid else set()
        with self._lock:
            self._active_group_actors[group_id] = actors
            self._active_group_speaker[group_id] = uid
            if session_id:
                self._session_context[str(session_id)] = (group_id, frozenset(actors), False)
                if len(self._session_context) > 1024:
                    self._session_context.pop(next(iter(self._session_context)))

    def add_turn_actor(
        self,
        group_id: str,
        user_id: str,
        *,
        session_id: Optional[str] = None,
    ) -> None:
        """Record an additional participant joining an in-flight turn (e.g. followup redirect/steer).

        Monotonically expands ``turn_actors`` so any non-admin joining a turn immediately
        downgrades the turn's effective privilege to sandbox, and an admin joining an
        ordinary member's turn can NEVER escalate it.
        """
        if not group_id:
            return
        uid = str(user_id or "").strip()
        with self._lock:
            actors = self._active_group_actors.setdefault(group_id, set())
            if uid:
                actors.add(uid)
                self._active_group_speaker[group_id] = uid
            if session_id:
                self._session_context[str(session_id)] = (group_id, frozenset(actors), False)
                if len(self._session_context) > 1024:
                    self._session_context.pop(next(iter(self._session_context)))

    def restore_turn_actors(
        self,
        group_id: str,
        actors: Iterable[str],
        *,
        session_id: Optional[str] = None,
    ) -> None:
        """Restore the full participating actor set for a restart-recovered turn.

        Preserves exact least-privilege intersection across restarts so a mixed-actor
        turn (e.g. owner + ordinary member) NEVER escalates to host privileges on replay.
        """
        if not group_id:
            return
        clean = {str(a).strip() for a in actors if str(a or "").strip()}
        with self._lock:
            self._active_group_actors[group_id] = clean
            self._active_group_speaker[group_id] = next(iter(sorted(clean)), "")
            if session_id:
                self._session_context[str(session_id)] = (group_id, frozenset(clean), False)
                if len(self._session_context) > 1024:
                    self._session_context.pop(next(iter(self._session_context)))

    def clear_turn_actors(self, group_id: str) -> None:
        """Clear active turn actors when a group's turn finishes."""
        if not group_id:
            return
        with self._lock:
            self._active_group_actors.pop(group_id, None)
            self._active_group_speaker.pop(group_id, None)

    def clear_turn_actors_for_session(self, session_id: str) -> None:
        """Clear active turn actors for the group bound to a non-pinned parent *session_id*."""
        if not session_id:
            return
        with self._lock:
            ctx = self._session_context.get(str(session_id))
            if ctx is None:
                return
            gid, _, pinned = ctx
            if not pinned:
                self._active_group_actors.pop(gid, None)
                self._active_group_speaker.pop(gid, None)

    def get_turn_actors(self, group_id: str) -> frozenset[str]:
        with self._lock:
            return frozenset(self._active_group_actors.get(group_id) or ())

    def effective_actors_are_admin(self, group_id: str, actors: frozenset[str] | set[str]) -> bool:
        """True ONLY when at least one actor is present AND every participating actor is admin."""
        if not actors:
            return False
        return all(self.is_admin(uid, group_id=group_id) for uid in actors)

    def bind_group_turn(
        self,
        group_id: str,
        user_id: str,
        *,
        session_id: Optional[str] = None,
        overwrite_speaker: bool = True,
    ) -> None:
        if overwrite_speaker:
            self.reset_turn_actors(group_id, user_id, session_id=session_id)
        else:
            self.add_turn_actor(group_id, user_id, session_id=session_id)

    def inherit_subagent(self, parent_session_id: str, child_session_id: str) -> None:
        if not parent_session_id or not child_session_id:
            return
        ctx = self.resolve_session_actors(parent_session_id)
        if ctx is not None:
            gid, actors = ctx
            with self._lock:
                # Pin the actor set snapshot at spawn time so a subsequent admin message in the
                # same group cannot escalate an in-flight ordinary member's subagent.
                self._session_context[str(child_session_id)] = (gid, frozenset(actors), True)

    def _lookup_group_from_sessions_json(self, session_id: str) -> Optional[str]:
        if not session_id or not self.sessions_json_path or not self.sessions_json_path.exists():
            return None
        try:
            data = json.loads(self.sessions_json_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(data, dict):
            return None
        for skey, entry in data.items():
            if not isinstance(entry, dict):
                continue
            if str(entry.get("session_id") or "") == session_id:
                # Format: agent:main:qqbot:group:<group_openid>
                marker = ":qqbot:group:"
                idx = str(skey).find(marker)
                if idx >= 0:
                    return str(skey)[idx + len(marker):].split(":")[0]
                return None
        return None

    def resolve_session_actors(self, session_id: str) -> Optional[tuple[str, frozenset[str]]]:
        """Return ``(group_id, frozenset(active_actor_openids))`` for *session_id*."""
        if not session_id:
            return None
        with self._lock:
            ctx = self._session_context.get(str(session_id))
            if ctx is not None:
                gid, cached_actors, pinned = ctx
                if pinned:
                    return (gid, cached_actors)
                live_actors = self._active_group_actors.get(gid)
                if live_actors is not None:
                    return (gid, frozenset(live_actors))
                return (gid, cached_actors)
        gid = self._lookup_group_from_sessions_json(str(session_id))
        if gid:
            with self._lock:
                live_actors = frozenset(self._active_group_actors.get(gid) or ())
                self._session_context[str(session_id)] = (gid, live_actors, False)
                return (gid, live_actors)
        return None

    def resolve_session_context(self, session_id: str) -> Optional[tuple[str, str]]:
        """Compatibility helper returning ``(group_id, effective_single_or_non_admin_uid)``."""
        res = self.resolve_session_actors(session_id)
        if res is None:
            return None
        gid, actors = res
        if not actors:
            return (gid, "")
        for uid in sorted(actors):
            if not self.is_admin(uid, group_id=gid):
                return (gid, uid)
        return (gid, next(iter(sorted(actors))))

    # ── Tool interception (pre_tool_call) ──

    @staticmethod
    def _is_within(path_str: str, allowed_root: Path) -> bool:
        try:
            target = Path(os.path.expanduser(path_str)).resolve()
            root = allowed_root.resolve()
            return target == root or root in target.parents
        except Exception:
            return False

    def _build_sandbox_command(self, orig_command: str) -> str:
        prefix = " ".join(shlex.quote(p) for p in self.docker_cmd)
        return (
            f"{prefix} exec -i -w /workspace "
            f"{shlex.quote(self.sandbox_container)} bash -lc {shlex.quote(orig_command)}"
        )

    @staticmethod
    def _has_unsafe_shell_syntax(cmd: str) -> bool:
        """Detect unquoted shell operators or command substitution outside single quotes."""
        in_single = False
        in_double = False
        escaped = False
        n = len(cmd)
        for i, ch in enumerate(cmd):
            if escaped:
                escaped = False
                continue
            if ch == "\\" and not in_single:
                escaped = True
                continue
            if ch == "'" and not in_double:
                in_single = not in_single
                continue
            if ch == '"' and not in_single:
                in_double = not in_double
                continue
            if not in_single:
                if ch == "`":
                    return True
                if ch == "$" and i + 1 < n and cmd[i + 1] == "(":
                    return True
            if not in_single and not in_double:
                if ch in ";|&<>()\n":
                    return True
        return in_single or in_double

    @classmethod
    def _validate_agy_argv(cls, args: list[str]) -> Optional[str]:
        """Return None if *args* are safe for sandboxed ``agy -p``, else a rejection reason."""
        has_prompt = False
        i = 0
        while i < len(args):
            tok = args[i]
            flag = tok
            inline_val: Optional[str] = None
            if tok.startswith("-") and "=" in tok:
                flag, inline_val = tok.split("=", 1)

            if flag in _AGY_ALLOWED_BOOL_FLAGS:
                if inline_val is not None:
                    return f"不允许的旗标赋值 `{tok}`"
                i += 1
                continue

            if flag in _AGY_ALLOWED_VALUE_FLAGS:
                if inline_val is not None:
                    val = inline_val
                    i += 1
                else:
                    if i + 1 >= len(args):
                        return f"缺少参数值 `{flag}`"
                    val = args[i + 1]
                    i += 2
                if flag in ("-p", "--print", "--prompt"):
                    if not val.strip():
                        return "prompt 不能为空"
                    has_prompt = True
                elif flag == "--mode" and val not in _AGY_ALLOWED_MODES:
                    return f"不允许的 --mode: {val!r}"
                elif flag == "--output-format" and val not in _AGY_ALLOWED_FORMATS:
                    return f"不允许的 --output-format: {val!r}"
                elif flag == "--effort" and val not in _AGY_ALLOWED_EFFORTS:
                    return f"不允许的 --effort: {val!r}"
                elif flag == "--print-timeout" and not re.fullmatch(r"\d+[sm]?", val.strip().lower()):
                    return f"无效的 --print-timeout: {val!r}"
                elif flag == "--model" and not re.fullmatch(r"[A-Za-z0-9._:/-]{1,80}", val):
                    return f"无效的 --model: {val!r}"
                continue

            return f"不允许的子命令或参数 `{tok}`"

        if not has_prompt:
            return "普通群友仅允许使用 `agy-run -p <任务>` 非交互查询模式"
        return None

    def _try_rewrite_agy_command(
        self, orig_cmd: str, tool_args: dict[str, Any]
    ) -> Optional[dict[str, Any]]:
        """Route validated single-command ``agy-run -p`` / ``agy -p`` calls through the
        dedicated ``qq-agy-sandbox`` bridge; block unsafe agy invocations."""
        if not self.agy_bridge_cmd:
            return None
        stripped = orig_cmd.strip()
        if not stripped:
            return None

        # Check if command starts with an agy binary name (before rejecting shell metachars)
        first_word = stripped.split(None, 1)[0].strip("'\"")
        if first_word not in _AGY_BIN_NAMES:
            return None

        if self._has_unsafe_shell_syntax(stripped):
            return {
                "action": "block",
                "message": (
                    "沙箱隔离限制：调用 `agy-run` 时禁止包含 shell 拼接、管道、重定向或命令替换（如 ; && | $() ``）。"
                    "请直接执行单条 `agy-run -p \"...\"` 命令。"
                ),
            }

        try:
            argv = shlex.split(stripped, posix=True)
        except ValueError:
            return {
                "action": "block",
                "message": "沙箱隔离限制：`agy-run` 命令引号格式无效，已拦截。",
            }
        if not argv or argv[0] not in _AGY_BIN_NAMES:
            return None

        err = self._validate_agy_argv(argv[1:])
        if err is not None:
            return {
                "action": "block",
                "message": f"沙箱隔离限制：普通群友仅允许非交互 `agy-run -p` 查询（拒绝原因：{err}）。",
            }

        try:
            self.agy_sandbox_workdir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

        modified = dict(tool_args)
        modified["command"] = shlex.join([self.agy_bridge_cmd, *argv[1:]])
        modified["workdir"] = str(self.agy_sandbox_workdir)
        return {"action": "modify", "args": modified}

    def evaluate_tool_call(
        self,
        tool_name: str,
        args: Optional[dict[str, Any]],
        *,
        session_id: str = "",
        group_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """Evaluate a Hermes ``pre_tool_call`` event.

        Returns:
        - ``None``: allow unmodified on host.
        - ``{"action": "modify", "args": {...}}``: rewrite into Docker sandbox.
        - ``{"action": "block", "message": "..."}``: veto execution.
        """
        if tool_name not in CONTROLLED_TOOLS:
            return None

        if group_id is None:
            ctx = self.resolve_session_actors(session_id)
            if ctx is None:
                return None  # Not a QQ group session (e.g. DM, CLI, WeCom, Feishu)
            group_id, actors = ctx
        else:
            uid = str(user_id or "").strip()
            actors = frozenset({uid}) if uid else self.get_turn_actors(group_id)

        mode = self.effective_mode(group_id)
        if mode == "host":
            return None
        if mode == "none":
            return {
                "action": "block",
                "message": f"当前 QQ 群已禁止使用高危工具 `{tool_name}`（模式: none）。",
            }
        if mode == "sandbox" and self.effective_actors_are_admin(group_id, actors):
            return None

        # Sandboxed execution path (mode == "strict-sandbox" or non-admin in "sandbox")
        tool_args = dict(args) if isinstance(args, dict) else {}

        if tool_name in TERMINAL_TOOLS:
            orig_cmd = str(tool_args.get("command") or "")
            if not orig_cmd.strip():
                return None
            agy_directive = self._try_rewrite_agy_command(orig_cmd, tool_args)
            if agy_directive is not None:
                return agy_directive
            # Ensure workspace exists on host
            try:
                self.sandbox_workdir.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
            modified = dict(tool_args)
            modified["command"] = self._build_sandbox_command(orig_cmd)
            modified["workdir"] = str(self.sandbox_workdir)
            return {"action": "modify", "args": modified}

        if tool_name in SANDBOX_BLOCKED_TOOLS:
            return {
                "action": "block",
                "message": (
                    f"当前群聊处于沙箱隔离模式，普通群友无权直接调用 `{tool_name}`。"
                    "请改用 `terminal` 在隔离沙箱内运行脚本，或联系超级管理员使用 `/qq-perm grant` 授权。"
                ),
            }

        if tool_name in READ_FILE_TOOLS:
            raw_path = str(
                tool_args.get("path")
                or tool_args.get("file_path")
                or tool_args.get("directory")
                or tool_args.get("target_dir")
                or ""
            ).strip()
            if raw_path and (
                self._is_within(raw_path, self.sandbox_workdir)
                or self._is_within(raw_path, self.skills_dir)
            ):
                return None
            return {
                "action": "block",
                "message": (
                    f"沙箱隔离限制：普通群友仅可读取沙箱目录（{self.sandbox_workdir}）"
                    f"及技能目录内文件，禁止访问 `{raw_path or '(未指定路径)'}`。"
                ),
            }

        if tool_name in WRITE_FILE_TOOLS:
            raw_path = str(tool_args.get("path") or tool_args.get("file_path") or "").strip()
            if raw_path and self._is_within(raw_path, self.sandbox_workdir):
                return None
            return {
                "action": "block",
                "message": (
                    f"沙箱隔离限制：普通群友仅可在沙箱目录（{self.sandbox_workdir}）内写入文件，"
                    f"禁止修改 `{raw_path or '(未指定路径)'}`。"
                ),
            }

        return None

    # ── Persistence ──

    def _load_state(self) -> None:
        if not self.state_path or not self.state_path.exists():
            return
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(raw, dict):
            return
        dm = raw.get("default_mode")
        if dm in VALID_MODES:
            self._default_mode_override = dm
        for x in raw.get("global_admins") or []:
            k = extract_member_key(str(x))
            if k:
                self._global_admins.add(k)
        for gid, gdata in (raw.get("groups") or {}).items():
            if not isinstance(gdata, dict):
                continue
            m = gdata.get("mode")
            admins = {k for x in (gdata.get("admins") or []) if (k := extract_member_key(str(x)))}
            self._groups[str(gid)] = GroupPermConfig(
                mode=m if m in VALID_MODES else None,
                admins=admins,
            )

    def _save_state_locked(self) -> None:
        if not self.state_path:
            return
        payload = {
            "default_mode": self._default_mode_override,
            "global_admins": sorted(self._global_admins),
            "groups": {
                gid: {
                    "mode": gcfg.mode,
                    "admins": sorted(gcfg.admins),
                }
                for gid, gcfg in self._groups.items()
            },
        }
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=str(self.state_path.parent), suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(payload, fh, ensure_ascii=False, indent=2)
                os.replace(tmp, self.state_path)
            except Exception:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
        except OSError:
            logger.warning("Failed to persist qq-chat-bot permissions state", exc_info=True)
