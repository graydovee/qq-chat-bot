"""AGY implementation of ``ExternalAgentRunner`` with rolling warm-session reuse.

Executes heavy/research/PoE2/tool tasks directly via ``qq-agy-exec`` (isolated
Docker sandbox) or host ``agy-run`` (pure admin + ``direct_agy_admin_use_host=True``),
reusing per-``(group_id, tier)`` warm sessions via ``-r <conversation_id>`` to preserve
prompt-cache prefixes, with strict tier & backend isolation, 3-guardrail automatic
rotation (idle TTL, max turns, input-token watermark), automatic retry on resume
failure, and crash-safe JSON persistence.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
import json
import logging
import os
import re
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Optional, Sequence

from .agent_runner import (
    AgentRunResult,
    ExternalAgentRunner,
    WarmSessionRecord,
    register_agent_runner,
)

logger = logging.getLogger(__name__)

DEFAULT_SANDBOX_BRIDGE_CMD = "/home/ubuntu/.local/bin/qq-agy-exec"
DEFAULT_HOST_AGY_CMD = "/home/ubuntu/.local/bin/agy-run"
DEFAULT_SANDBOX_WORKDIR = Path("/var/tmp/qq-agy-sandbox/workspace")
DEFAULT_SANDBOX_CONTAINER_WORKDIR = "/workspace"
_STAGED_IMAGE_MAX_AGE_SECONDS = 3600.0

_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)


def _atomic_fsync_json_write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


@dataclass
class _RunningExec:
    """Per-invocation subprocess handle and isolated cancellation flag."""

    proc: asyncio.subprocess.Process
    cancelled: bool = False


class AgyAgentRunner(ExternalAgentRunner):
    """AGY backend implementing ``ExternalAgentRunner`` with rolling ``-r`` reuse."""

    def __init__(
        self,
        *,
        sandbox_bridge_cmd: str = DEFAULT_SANDBOX_BRIDGE_CMD,
        host_cmd: str = DEFAULT_HOST_AGY_CMD,
        default_timeout_seconds: float = 600.0,
        conversation_ttl_seconds: float = 1800.0,
        max_turns_per_conversation: int = 10,
        max_input_tokens_per_conversation: int = 80_000,
        max_result_chars: int = 12000,
        state_path: Optional[Path] = None,
        sandbox_workdir: Optional[Path] = None,
        sandbox_container_workdir: str = DEFAULT_SANDBOX_CONTAINER_WORKDIR,
    ) -> None:
        self.sandbox_bridge_cmd = str(sandbox_bridge_cmd or DEFAULT_SANDBOX_BRIDGE_CMD).strip()
        self.host_cmd = str(host_cmd or DEFAULT_HOST_AGY_CMD).strip()
        self.default_timeout_seconds = max(10.0, float(default_timeout_seconds))
        self.conversation_ttl_seconds = max(60.0, float(conversation_ttl_seconds))
        self.max_turns_per_conversation = max(1, int(max_turns_per_conversation))
        self.max_input_tokens_per_conversation = max(1000, int(max_input_tokens_per_conversation))
        self.max_result_chars = max(500, int(max_result_chars))
        self.state_path: Optional[Path] = Path(state_path) if state_path is not None else None
        self.sandbox_workdir: Path = (
            Path(sandbox_workdir) if sandbox_workdir is not None else DEFAULT_SANDBOX_WORKDIR
        )
        self.sandbox_container_workdir: str = (
            str(sandbox_container_workdir or DEFAULT_SANDBOX_CONTAINER_WORKDIR).rstrip("/")
            or DEFAULT_SANDBOX_CONTAINER_WORKDIR
        )

        # group_id -> currently running subprocess handle (per-invocation cancel isolation)
        self._running_execs: dict[str, _RunningExec] = {}
        # (group_id, tier) -> WarmSessionRecord ("sandbox" | "host") for THIS backend only
        self._sessions: dict[tuple[str, str], WarmSessionRecord] = {}
        # Preserved persisted entries belonging to other backends (never mixed, never clobbered)
        self._foreign_sessions: dict[str, dict[str, Any]] = {}

        if self.state_path is not None:
            self._load_state()

    @property
    def backend_name(self) -> str:
        return "agy"

    def select_command(self, *, is_pure_admin: bool, admin_use_host: bool = False) -> str:
        """Select execution binary: ordinary / mixed actors ALWAYS use the sandbox bridge."""
        if self.select_tier(is_pure_admin=is_pure_admin, admin_use_host=admin_use_host) == "host":
            return self.host_cmd
        return self.sandbox_bridge_cmd

    @staticmethod
    def _is_valid_conversation_id(value: Optional[str]) -> bool:
        return bool(value and _UUID_RE.match(str(value).strip()))

    # ── Persistence (backend-scoped so switching backends never reuses stale UUIDs) ──

    def _load_state(self) -> None:
        if self.state_path is None:
            return
        load_path = self.state_path
        if not load_path.exists():
            legacy_path = load_path.with_name("qq_chat_bot_agy_sessions.json")
            if legacy_path.exists():
                load_path = legacy_path
            else:
                return
        try:
            raw = json.loads(load_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            logger.warning("[agy-runner] Failed to load warm sessions from %s", load_path, exc_info=True)
            return
        if not isinstance(raw, dict):
            return
        sessions = raw.get("sessions")
        if not isinstance(sessions, dict):
            return
        for key_str, entry in sessions.items():
            if not isinstance(entry, dict) or "::" not in str(key_str):
                continue
            entry_backend = str(entry.get("backend") or "").strip().lower()
            # Legacy entries without a "backend" field belong to "agy" only.
            effective_backend = entry_backend or "agy"
            if effective_backend != self.backend_name:
                self._foreign_sessions[str(key_str)] = dict(entry)
                continue
            parts = str(key_str).split("::")
            if len(parts) == 3:
                # Format: "<backend>::<group_id>::<tier>"
                _, gid, tier = parts
            elif len(parts) == 2:
                # Legacy format: "<group_id>::<tier>"
                gid, tier = parts
            else:
                continue
            if not gid or tier not in ("sandbox", "host"):
                continue
            cid = str(entry.get("conversation_id") or "").strip()
            if not self._is_valid_conversation_id(cid):
                continue
            self._sessions[(gid, tier)] = WarmSessionRecord(
                conversation_id=cid,
                last_used_at=float(entry.get("last_used_at") or 0.0),
                num_turns=max(0, int(entry.get("num_turns") or 0)),
                last_input_tokens=max(0, int(entry.get("last_input_tokens") or 0)),
                backend=self.backend_name,
            )

    def _save_state(self) -> None:
        if self.state_path is None:
            return
        merged: dict[str, dict[str, Any]] = dict(self._foreign_sessions)
        for (gid, tier), rec in sorted(self._sessions.items()):
            merged[f"{self.backend_name}::{gid}::{tier}"] = {
                "backend": self.backend_name,
                "conversation_id": rec.conversation_id,
                "last_used_at": float(rec.last_used_at),
                "num_turns": int(rec.num_turns),
                "last_input_tokens": int(rec.last_input_tokens),
            }
        payload = {
            "version": 2,
            "updated_at": time.time(),
            "sessions": merged,
        }
        try:
            _atomic_fsync_json_write(self.state_path, payload)
        except OSError:
            logger.warning("[agy-runner] Failed to persist warm sessions to %s", self.state_path, exc_info=True)

    # ── Rolling warm-session cache with 3 rotation guardrails ──

    def get_cached_conversation_id(
        self,
        group_id: str,
        *,
        tier: str = "sandbox",
        now: Optional[float] = None,
    ) -> Optional[str]:
        """Return reusable ``conversation_id`` for ``(group_id, tier)`` if all 3 guardrails pass."""
        if not group_id:
            return None
        key = (group_id, tier)
        rec = self._sessions.get(key)
        if rec is None:
            return None
        if rec.backend and rec.backend != self.backend_name:
            return None
        now_ts = time.time() if now is None else float(now)
        rotate_reason: Optional[str] = None
        if not self._is_valid_conversation_id(rec.conversation_id):
            rotate_reason = "invalid_cid"
        elif (now_ts - rec.last_used_at) > self.conversation_ttl_seconds:
            rotate_reason = f"idle_ttl({now_ts - rec.last_used_at:.0f}s>{self.conversation_ttl_seconds:.0f}s)"
        elif rec.num_turns >= self.max_turns_per_conversation:
            rotate_reason = f"max_turns({rec.num_turns}>={self.max_turns_per_conversation})"
        elif rec.last_input_tokens >= self.max_input_tokens_per_conversation:
            rotate_reason = f"input_tokens({rec.last_input_tokens}>={self.max_input_tokens_per_conversation})"

        if rotate_reason is not None:
            logger.info(
                "[agy-runner] Rotating warm session group=%s tier=%s cid=%s reason=%s",
                group_id, tier, rec.conversation_id[:8], rotate_reason,
            )
            self._sessions.pop(key, None)
            self._save_state()
            return None
        return rec.conversation_id

    def get_conversation_id(
        self,
        group_id: str,
        *,
        is_pure_admin: bool = False,
        admin_use_host: bool = False,
        now: Optional[float] = None,
    ) -> Optional[str]:
        tier = self.select_tier(is_pure_admin=is_pure_admin, admin_use_host=admin_use_host)
        return self.get_cached_conversation_id(group_id, tier=tier, now=now)

    def set_cached_conversation_id(
        self,
        group_id: str,
        conversation_id: Optional[str],
        *,
        tier: str = "sandbox",
        num_turns: Optional[int] = None,
        last_input_tokens: int = 0,
        now: Optional[float] = None,
    ) -> None:
        if not group_id or not self._is_valid_conversation_id(conversation_id):
            return
        now_ts = time.time() if now is None else float(now)
        key = (group_id, tier)
        prev = self._sessions.get(key)
        cid = str(conversation_id).strip()
        if num_turns is not None and num_turns > 0:
            turns = int(num_turns)
        elif prev is not None and prev.conversation_id == cid:
            turns = prev.num_turns + 1
        else:
            turns = 1
        self._sessions[key] = WarmSessionRecord(
            conversation_id=cid,
            last_used_at=now_ts,
            num_turns=turns,
            last_input_tokens=max(0, int(last_input_tokens or 0)),
            backend=self.backend_name,
        )
        self._save_state()

    def clear_conversation(self, group_id: str, *, tier: Optional[str] = None) -> None:
        """Clear warm session(s) for *group_id* (all tiers when ``tier=None``) and persist."""
        if not group_id:
            return
        removed = False
        if tier is not None:
            removed = self._sessions.pop((group_id, tier), None) is not None
        else:
            keys = [k for k in self._sessions if k[0] == group_id]
            for k in keys:
                self._sessions.pop(k, None)
                removed = True
        if removed:
            self._save_state()

    def is_running(self, group_id: str) -> bool:
        state = self._running_execs.get(group_id)
        return state is not None and state.proc.returncode is None

    def cancel_sync(self, group_id: str) -> bool:
        """Synchronous cancellation helper for non-async callers."""
        if not group_id:
            return False
        state = self._running_execs.get(group_id)
        if state is None or state.proc.returncode is not None:
            return False
        state.cancelled = True
        try:
            state.proc.terminate()
        except ProcessLookupError:
            return False
        except Exception:
            with contextlib.suppress(Exception):
                state.proc.kill()
        return True

    async def cancel(self, group_id: str) -> bool:
        """Cancel any in-flight AGY subprocess for *group_id*."""
        return self.cancel_sync(group_id)

    def build_prompt(
        self,
        user_text: str,
        *,
        speaker_label: str = "",
        prior_context: str = "",
        image_paths: Sequence[str] = (),
    ) -> str:
        """Assemble the prompt sent to AGY with prior context and cached image paths."""
        parts: list[str] = [
            "请核实并回答以下 QQ 群友的请求。如需联网查资料、查维基/价格/蓝贴、读图或跑脚本验证，请直接完成并给出准确、简洁、结构化的事实结论（无需寒暄或扮演口吻，后续会由群聊主角色转述）。"
        ]
        if prior_context and prior_context.strip():
            parts.append(f"[相关群聊前文]\n{prior_context.strip()}")
        speaker_prefix = f"{speaker_label.strip()}: " if speaker_label and speaker_label.strip() else ""
        parts.append(f"[当前请求]\n{speaker_prefix}{(user_text or '').strip()}")
        valid_imgs = [str(p).strip() for p in (image_paths or ()) if str(p or "").strip()]
        if valid_imgs:
            img_lines = "\n".join(f"- {p}" for p in valid_imgs)
            parts.append(f"[附带图片本地路径（可直接读取分析）]\n{img_lines}")
        return "\n\n".join(parts)

    def _stage_sandbox_images(self, image_paths: Sequence[str]) -> list[str]:
        """Copy host-cached QQ images into the Docker-mounted sandbox workspace
        (``<sandbox_workdir>/.qq_images/``) and return container-visible ``/workspace/.qq_images/...`` paths.
        Automatically prunes staged images older than 1 hour."""
        raw_paths = [str(p).strip() for p in (image_paths or ()) if str(p or "").strip()]
        if not raw_paths:
            return []

        stage_dir = self.sandbox_workdir / ".qq_images"
        try:
            stage_dir.mkdir(parents=True, exist_ok=True)
            now_ts = time.time()
            for child in stage_dir.iterdir():
                if child.is_file():
                    with contextlib.suppress(OSError):
                        if (now_ts - child.stat().st_mtime) > _STAGED_IMAGE_MAX_AGE_SECONDS:
                            child.unlink()
        except OSError:
            logger.warning("[agy-runner] Cannot prepare sandbox image stage dir %s", stage_dir, exc_info=True)
            return raw_paths

        mapped: list[str] = []
        for raw in raw_paths:
            src = Path(raw)
            if not src.is_file():
                mapped.append(raw)
                continue
            ext = src.suffix.lower() if src.suffix and len(src.suffix) <= 10 else ".jpg"
            fname = f"qq_{uuid.uuid4().hex[:12]}{ext}"
            dst = stage_dir / fname
            try:
                shutil.copy2(src, dst)
                with contextlib.suppress(OSError):
                    os.chmod(dst, 0o644)
                mapped.append(f"{self.sandbox_container_workdir}/.qq_images/{fname}")
            except OSError:
                logger.warning("[agy-runner] Failed to stage image %s into %s", src, dst, exc_info=True)
                mapped.append(raw)
        return mapped

    def build_argv(
        self,
        prompt: str,
        *,
        is_pure_admin: bool,
        admin_use_host: bool = False,
        timeout_seconds: Optional[float] = None,
        resume_conversation_id: Optional[str] = None,
    ) -> list[str]:
        cmd = self.select_command(is_pure_admin=is_pure_admin, admin_use_host=admin_use_host)
        timeout_s = max(10, int(timeout_seconds if timeout_seconds is not None else self.default_timeout_seconds))
        argv = [
            cmd,
            "-p",
            prompt,
            "--dangerously-skip-permissions",
            "--output-format",
            "json",
            "--print-timeout",
            f"{timeout_s}s",
        ]
        if self._is_valid_conversation_id(resume_conversation_id):
            argv.extend(["-r", str(resume_conversation_id).strip()])
        return argv

    def parse_output(self, stdout_text: str, stderr_text: str, returncode: int) -> AgentRunResult:
        """Parse ``--output-format json`` stdout into ``AgentRunResult`` including usage stats."""
        raw_out = (stdout_text or "").strip()
        raw_err = (stderr_text or "").strip()

        parsed: Optional[dict[str, Any]] = None
        if raw_out:
            try:
                obj = json.loads(raw_out)
                if isinstance(obj, dict):
                    parsed = obj
            except json.JSONDecodeError:
                for line in reversed(raw_out.splitlines()):
                    s = line.strip()
                    if s.startswith("{") and s.endswith("}"):
                        try:
                            obj = json.loads(s)
                            if isinstance(obj, dict):
                                parsed = obj
                                break
                        except json.JSONDecodeError:
                            continue

        conv_id: str = ""
        if parsed is not None:
            raw_cid = parsed.get("conversation_id") or parsed.get("session_id")
            if self._is_valid_conversation_id(raw_cid):
                conv_id = str(raw_cid).strip()

            num_turns = 0
            try:
                num_turns = max(0, int(parsed.get("num_turns") or 0))
            except (TypeError, ValueError):
                num_turns = 0

            input_tokens = 0
            cache_read_tokens = 0
            usage = parsed.get("usage")
            if isinstance(usage, dict):
                try:
                    input_tokens = max(0, int(usage.get("input_tokens") or 0))
                except (TypeError, ValueError):
                    input_tokens = 0
                try:
                    cache_read_tokens = max(0, int(usage.get("cache_read_tokens") or 0))
                except (TypeError, ValueError):
                    cache_read_tokens = 0

            status_str = str(parsed.get("status") or "").strip().upper()
            is_err_flag = bool(parsed.get("is_error")) or status_str in ("ERROR", "FAILED", "FAILURE")
            result_val = parsed.get("result")
            if result_val is None:
                result_val = parsed.get("response") or parsed.get("text") or parsed.get("content")
            text = str(result_val or "").strip()

            if returncode == 0 and not is_err_flag and text:
                if len(text) > self.max_result_chars:
                    text = text[: self.max_result_chars] + "\n…(已截断)"
                return AgentRunResult(
                    ok=True,
                    text=text,
                    conversation_id=conv_id,
                    backend=self.backend_name,
                    num_turns=num_turns,
                    input_tokens=input_tokens,
                    cache_read_tokens=cache_read_tokens,
                )

            err_msg = str(parsed.get("error") or text or raw_err or f"exit code {returncode}").strip()
            return AgentRunResult(
                ok=False,
                text=text,
                conversation_id=conv_id,
                error=err_msg[:500],
                backend=self.backend_name,
                num_turns=num_turns,
                input_tokens=input_tokens,
                cache_read_tokens=cache_read_tokens,
            )

        if returncode == 0 and raw_out:
            text = raw_out
            if len(text) > self.max_result_chars:
                text = text[: self.max_result_chars] + "\n…(已截断)"
            return AgentRunResult(ok=True, text=text, conversation_id="", backend=self.backend_name)

        err_msg = (raw_err or raw_out or f"AGY exited with code {returncode}").strip()
        return AgentRunResult(ok=False, error=err_msg[:500], backend=self.backend_name)

    async def _exec_once(self, group_id: str, argv: list[str], timeout_s: float) -> AgentRunResult:
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            return AgentRunResult(ok=False, error=f"AGY 可执行文件不存在: {argv[0]} ({exc})", backend=self.backend_name)
        except OSError as exc:
            return AgentRunResult(ok=False, error=f"启动 AGY 失败: {exc}", backend=self.backend_name)

        exec_state = _RunningExec(proc=proc)
        self._running_execs[group_id] = exec_state
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(),
                timeout=timeout_s + 15.0,
            )
        except asyncio.TimeoutError:
            with contextlib.suppress(Exception):
                proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except Exception:
                with contextlib.suppress(Exception):
                    proc.kill()
                with contextlib.suppress(Exception):
                    await proc.wait()
            return AgentRunResult(
                ok=False,
                error=f"AGY 执行超时（>{int(timeout_s)}s）",
                backend=self.backend_name,
                timed_out=True,
            )
        except asyncio.CancelledError:
            exec_state.cancelled = True
            with contextlib.suppress(Exception):
                proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except Exception:
                with contextlib.suppress(Exception):
                    proc.kill()
                with contextlib.suppress(Exception):
                    await proc.wait()
            raise
        finally:
            if self._running_execs.get(group_id) is exec_state:
                self._running_execs.pop(group_id, None)

        if exec_state.cancelled:
            return AgentRunResult(ok=False, cancelled=True, error="cancelled", backend=self.backend_name)

        stdout_text = stdout_bytes.decode("utf-8", errors="replace") if stdout_bytes else ""
        stderr_text = stderr_bytes.decode("utf-8", errors="replace") if stderr_bytes else ""
        return self.parse_output(stdout_text, stderr_text, int(proc.returncode or 0))

    async def run(
        self,
        group_id: str,
        user_text: str,
        *,
        speaker_label: str = "",
        prior_context: str = "",
        image_paths: Sequence[str] = (),
        is_pure_admin: bool = False,
        admin_use_host: bool = False,
        timeout_seconds: Optional[float] = None,
        resume: bool = True,
    ) -> AgentRunResult:
        """Execute AGY asynchronously for ``(group_id, tier)`` with rolling warm-session reuse."""
        timeout_s = max(
            10.0,
            float(timeout_seconds if timeout_seconds is not None else self.default_timeout_seconds),
        )
        tier = self.select_tier(is_pure_admin=is_pure_admin, admin_use_host=admin_use_host)
        resume_cid = self.get_cached_conversation_id(group_id, tier=tier) if resume else None
        effective_images = (
            self._stage_sandbox_images(image_paths)
            if tier == "sandbox" and image_paths
            else list(image_paths or ())
        )
        prompt = self.build_prompt(
            user_text,
            speaker_label=speaker_label,
            prior_context=prior_context,
            image_paths=effective_images,
        )

        if self.is_running(group_id):
            await self.cancel(group_id)

        argv = self.build_argv(
            prompt,
            is_pure_admin=is_pure_admin,
            admin_use_host=admin_use_host,
            timeout_seconds=timeout_s,
            resume_conversation_id=resume_cid,
        )
        res = await self._exec_once(group_id, argv, timeout_s)

        # Automatic fallback: if -r <cid> failed (not timeout, not cancelled), evict & retry fresh once
        if resume_cid and (not res.ok) and (not res.cancelled) and (not res.timed_out):
            logger.warning(
                "[agy-runner] Resume -r %s failed for group=%s tier=%s (%s); clearing warm session and retrying fresh",
                resume_cid[:8], group_id, tier, res.error,
            )
            self.clear_conversation(group_id, tier=tier)
            fresh_argv = self.build_argv(
                prompt,
                is_pure_admin=is_pure_admin,
                admin_use_host=admin_use_host,
                timeout_seconds=timeout_s,
                resume_conversation_id=None,
            )
            res = await self._exec_once(group_id, fresh_argv, timeout_s)
            resume_cid = None

        if res.ok and res.conversation_id:
            self.set_cached_conversation_id(
                group_id,
                res.conversation_id,
                tier=tier,
                num_turns=res.num_turns or None,
                last_input_tokens=res.input_tokens,
            )
            logger.info(
                "[agy-runner] Completed group=%s tier=%s reused=%s cid=%s turns=%d in_tok=%d cache_read=%d",
                group_id, tier, bool(resume_cid), res.conversation_id[:8],
                res.num_turns, res.input_tokens, res.cache_read_tokens,
            )
        return res


# Backward-compatible aliases & built-in backend registration
AgyRunResult = AgentRunResult
AgyRunner = AgyAgentRunner
register_agent_runner("agy", AgyAgentRunner)
