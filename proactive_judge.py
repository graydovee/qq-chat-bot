"""Pure SystemOne auxiliary Judge & Busy-Turn Router for QQ group chats.

Uses OpenCode's SystemOne decision API (default model: ``gemini-decision-2`` at
``POST {base_url}/systemone``) for fast, typed probabilistic decisions without
autoregressive text generation or JSON parsing:

1. **Idle non-@ evaluation** (``evaluate``):
   - Short-circuits immediately with ZERO API calls when ``enabled=False``,
     ``heat=0``, ``group_busy``, ``cooldown``, or ``per_minute_cap`` applies.
   - Evaluates ``addressed_to`` (choice), ``should_reply`` (noul), ``intent``
     (choice), and per-message ``rel_{seq}`` (noul) in a single SystemOne call.
   - Applies ``addressed_to == "bot"`` floor boosting (default >= 80 when
     confidence >= 0.70) to cover short teasing/follow-up replies.
2. **Busy-turn routing** (``evaluate_while_busy``):
   - Classifies incoming messages while a group turn is in-flight into
     ``followup`` (interrupt/steer current turn), ``new_topic`` (queue), or
     ``ignore`` (non-@ chatter), alongside ``intent`` and ``rel_{seq}``.
3. **Idle @-mention routing** (``classify_and_filter`` / ``classify_intent``):
   - Classifies ``chat`` vs ``task`` and selects relevant unread ``seq`` IDs.
4. **Deterministic LLM-free degradation + circuit breaker**:
   - No fallback LLM. On HTTP 402/429 or 3 consecutive timeouts/5xx, opens a
     circuit breaker (60s base cooldown, exponential backoff up to 300s,
     half-open probe recovery) and applies safe deterministic fallbacks.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import threading
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional, Union

import httpx

from .group_window import WindowEntry

logger = logging.getLogger(__name__)

_DEFAULT_USER_AGENT = f"hermes-qq-judge/1.0 python-httpx/{getattr(httpx, '__version__', '0.28')}"
_CIRCUIT_BREAKER_FAILURE_THRESHOLD = 3
_CIRCUIT_BREAKER_MAX_COOLDOWN = 300.0


def heat_to_threshold(heat: int) -> int:
    """Map user-facing heat ``0..100`` to minimum Judge willingness score ``5..101``.

    - ``heat == 0``   -> ``101`` (never triggers; SystemOne call is skipped)
    - ``heat == 1``   -> ``95``  (only explicit direct calls to the bot)
    - ``heat == 30``  -> ``70``  (restrained / helpful)
    - ``heat == 50``  -> ``50``  (balanced conversational)
    - ``heat == 80``  -> ``20``  (lively)
    - ``heat == 100`` -> ``5``   (maximally active)
    """
    h = max(0, min(100, int(heat)))
    if h == 0:
        return 101
    return max(5, min(95, 100 - h))


@dataclass
class JudgeModelConfig:
    base_url: str = "https://opencode.ai/zen/go/v1"
    api_key_env: str = "OPENCODE_API_KEY"
    api_key: str = ""
    model: str = "gemini-decision-2"
    timeout: float = 8.0
    extra_headers: dict[str, str] = field(
        default_factory=lambda: {"x-opencode-session": "hermes-qq-judge"}
    )
    proxy: str = ""
    bot_addressed_min_confidence: float = 0.70
    bot_addressed_floor_score: int = 80
    rel_seq_threshold: float = 0.50
    circuit_breaker_cooldown_seconds: float = 60.0

    def resolve_api_key(self) -> str:
        if self.api_key and self.api_key.strip():
            return self.api_key.strip()
        if self.api_key_env:
            return (os.getenv(self.api_key_env) or "").strip()
        return ""

    @property
    def systemone_url(self) -> str:
        base = self.base_url.rstrip("/")
        if base.endswith("/systemone"):
            return base
        return f"{base}/systemone"


@dataclass
class GroupProactiveOverride:
    enabled: Optional[bool] = None
    heat: Optional[int] = None
    smart_context_filter: Optional[bool] = None


def _thaw_value(val: Any) -> Any:
    if isinstance(val, Mapping):
        return {k: _thaw_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_thaw_value(x) for x in val]
    return val


@dataclass
class ProactiveConfig:
    enabled: bool = False
    heat: int = 30
    smart_context_filter: bool = True
    bot_names: list[str] = field(default_factory=lambda: ["小诗"])
    debounce_seconds: float = 10.0
    busy_debounce_seconds: float = 3.0
    cooldown_seconds: float = 0.0
    max_proactive_per_minute: int = 6
    passive_reply_limit: int = 5
    pass_images_to_main: bool = True
    max_context_images: int = 4
    max_delivered_messages: int = 12
    max_undelivered_messages: int = 15
    queue_ack_text: str = "收到，手上任务做完回你"
    recovery_enabled: bool = True
    recovery_max_age_seconds: float = 600.0
    recovery_startup_delay_seconds: float = 5.0
    recovery_max_attempts: int = 1
    direct_agy_enabled: bool = True
    direct_agent_backend: str = "agy"
    direct_agy_polish_with_main: bool = True
    direct_agy_timeout_seconds: float = 600.0
    direct_agy_admin_use_host: bool = False
    vision_model: Optional[dict[str, Any]] = None
    judge_model: JudgeModelConfig = field(default_factory=JudgeModelConfig)
    groups: dict[str, GroupProactiveOverride] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Any) -> "ProactiveConfig":
        if not isinstance(raw, Mapping):
            return cls()
        jm_raw = raw.get("judge_model") if isinstance(raw.get("judge_model"), Mapping) else {}
        ctx_raw = jm_raw.get("context") if isinstance(jm_raw.get("context"), Mapping) else {}
        default_jm = JudgeModelConfig()
        headers = jm_raw.get("extra_headers")
        if not isinstance(headers, Mapping):
            headers = dict(default_jm.extra_headers)
        jm = JudgeModelConfig(
            base_url=str(jm_raw.get("base_url") or default_jm.base_url).strip().rstrip("/"),
            api_key_env=str(jm_raw.get("api_key_env") or default_jm.api_key_env).strip(),
            api_key=str(jm_raw.get("api_key") or "").strip(),
            model=str(jm_raw.get("model") or default_jm.model).strip(),
            timeout=max(0.5, float(jm_raw.get("timeout", default_jm.timeout))),
            extra_headers={str(k): str(v) for k, v in headers.items()},
            proxy=str(jm_raw.get("proxy") or "").strip(),
            bot_addressed_min_confidence=max(
                0.0,
                min(1.0, float(jm_raw.get("bot_addressed_min_confidence", default_jm.bot_addressed_min_confidence))),
            ),
            bot_addressed_floor_score=max(
                0,
                min(100, int(jm_raw.get("bot_addressed_floor_score", default_jm.bot_addressed_floor_score))),
            ),
            rel_seq_threshold=max(
                0.0,
                min(1.0, float(jm_raw.get("rel_seq_threshold", default_jm.rel_seq_threshold))),
            ),
            circuit_breaker_cooldown_seconds=max(
                1.0,
                float(
                    jm_raw.get(
                        "circuit_breaker_cooldown_seconds",
                        default_jm.circuit_breaker_cooldown_seconds,
                    )
                ),
            ),
        )
        groups_out: dict[str, GroupProactiveOverride] = {}
        raw_groups = raw.get("groups")
        if isinstance(raw_groups, Mapping):
            for gid, gcfg in raw_groups.items():
                if isinstance(gcfg, Mapping):
                    en = gcfg.get("enabled")
                    ht = gcfg.get("heat")
                    sf = gcfg.get("smart_context_filter")
                    groups_out[str(gid)] = GroupProactiveOverride(
                        enabled=bool(en) if en is not None else None,
                        heat=max(0, min(100, int(ht))) if ht is not None else None,
                        smart_context_filter=bool(sf) if sf is not None else None,
                    )
        bot_names_raw = raw.get("bot_names")
        if isinstance(bot_names_raw, (list, tuple)) and bot_names_raw:
            bot_names = [str(x).strip() for x in bot_names_raw if str(x).strip()]
        else:
            bot_names = ["小诗"]

        max_del_raw = raw.get("max_delivered_messages", ctx_raw.get("max_delivered_messages", 12))
        max_undel_raw = raw.get("max_undelivered_messages", ctx_raw.get("max_undelivered_messages", 15))
        if "queue_ack_text" in raw:
            queue_ack_text = str(raw["queue_ack_text"] or "")
        else:
            queue_ack_text = "收到，手上任务做完回你"

        return cls(
            enabled=bool(raw.get("enabled", False)),
            heat=max(0, min(100, int(raw.get("heat", 30)))),
            smart_context_filter=bool(raw.get("smart_context_filter", True)),
            bot_names=bot_names,
            debounce_seconds=max(0.0, float(raw.get("debounce_seconds", 10.0))),
            busy_debounce_seconds=max(0.0, float(raw.get("busy_debounce_seconds", 3.0))),
            cooldown_seconds=max(0.0, float(raw.get("cooldown_seconds", 0.0))),
            max_proactive_per_minute=max(1, int(raw.get("max_proactive_per_minute", 6))),
            passive_reply_limit=max(1, int(raw.get("passive_reply_limit", 5))),
            pass_images_to_main=bool(raw.get("pass_images_to_main", True)),
            max_context_images=max(0, int(raw.get("max_context_images", 4))),
            max_delivered_messages=max(0, int(max_del_raw)),
            max_undelivered_messages=max(1, int(max_undel_raw)),
            queue_ack_text=queue_ack_text,
            recovery_enabled=bool(raw.get("recovery_enabled", True)),
            recovery_max_age_seconds=max(0.0, float(raw.get("recovery_max_age_seconds", 600.0))),
            recovery_startup_delay_seconds=max(0.0, float(raw.get("recovery_startup_delay_seconds", 5.0))),
            recovery_max_attempts=max(0, int(raw.get("recovery_max_attempts", 1))),
            direct_agy_enabled=bool(raw.get("direct_agy_enabled", True)),
            direct_agent_backend=str(raw.get("direct_agent_backend") or "agy").strip().lower() or "agy",
            direct_agy_polish_with_main=bool(raw.get("direct_agy_polish_with_main", True)),
            direct_agy_timeout_seconds=max(5.0, float(raw.get("direct_agy_timeout_seconds", 600.0))),
            direct_agy_admin_use_host=bool(raw.get("direct_agy_admin_use_host", False)),
            vision_model=(
                _thaw_value(raw.get("vision_model"))
                if isinstance(raw.get("vision_model"), Mapping)
                else None
            ),
            judge_model=jm,
            groups=groups_out,
        )


@dataclass
class ActiveTurnContext:
    """Snapshot of the currently executing turn for a group."""

    turn_id: str
    group_id: str
    msg_id: str
    speaker_id: str
    speaker_label: str
    trigger_text: str
    intent: str = "chat"  # "chat" | "task"
    is_proactive: bool = False
    started_at: float = field(default_factory=time.time)


@dataclass
class JudgeDecision:
    should_reply: bool
    score: int
    threshold: int
    reason: str
    reply_hint: str = ""
    relevant_seqs: Optional[list[int]] = None
    intent: str = "chat"  # "chat" | "task"
    addressed_to: str = "unclear"  # "bot" | "others" | "group" | "unclear"
    skipped_reason: str = ""
    degraded: bool = False
    route: str = "quick_chat"  # "quick_chat" | "agy_task" | "hermes_native"
    route_confidence: float = 0.0


@dataclass
class BusyRelationDecision:
    relation: str  # "followup" | "new_topic" | "ignore"
    confidence: float
    intent: str = "chat"  # "chat" | "task"
    relevant_seqs: Optional[list[int]] = None
    reason: str = ""
    degraded: bool = False
    route: str = "quick_chat"  # "quick_chat" | "agy_task" | "hermes_native"
    route_confidence: float = 0.0


@dataclass
class RouteDecision:
    intent: str = "chat"  # "chat" | "task"
    route: str = "quick_chat"  # "quick_chat" | "agy_task" | "hermes_native"
    route_confidence: float = 0.0
    relevant_seqs: list[int] = field(default_factory=list)
    degraded: bool = False


_ROUTE_CHOICES: tuple[str, ...] = ("quick_chat", "agy_task", "hermes_native")


def _has_agy_prefix(text: Optional[str]) -> bool:
    """Return True when *text* starts with the explicit ``/agy `` trigger prefix."""
    if not text:
        return False
    stripped = str(text).lstrip()
    return stripped.lower().startswith("/agy ") or stripped.lower() == "/agy"


class _SystemOneError(Exception):
    """Internal wrapper carrying HTTP status for circuit-breaker classification."""

    def __init__(self, message: str, *, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _extract_choice(
    answers: dict[str, Any],
    key: str,
    allowed: tuple[str, ...],
    default: str,
) -> tuple[str, float]:
    item = answers.get(key)
    if not isinstance(item, dict):
        return default, 0.0
    choice = str(item.get("choice") or "").strip().lower()
    if choice not in allowed:
        choice = default
    try:
        conf = float(item.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = 0.0
    return choice, max(0.0, min(1.0, conf))


def _extract_noul(answers: dict[str, Any], key: str, default: float = 0.0) -> float:
    item = answers.get(key)
    if not isinstance(item, dict):
        return default
    try:
        val = float(item.get("noul", default))
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, val))


class ProactiveJudge:
    """Manages per-group proactive state, debounce, safety limits, and SystemOne Judge calls."""

    def __init__(
        self,
        config: ProactiveConfig,
        *,
        runtime_state_path: Optional[Path] = None,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self.config = config
        self.runtime_state_path = runtime_state_path
        self._injected_http_client = http_client is not None
        self._http_client = http_client
        self._lock = threading.RLock()
        self._busy_until: dict[str, float] = {}
        self._pending_recheck_groups: set[str] = set()
        self._last_proactive_ts: dict[str, float] = {}
        self._recent_proactive_ts: dict[str, deque[float]] = {}
        self._debounce_tasks: dict[str, asyncio.Task] = {}
        self._runtime_overrides: dict[str, GroupProactiveOverride] = {}
        self._global_enabled_override: Optional[bool] = None
        self._global_heat_override: Optional[int] = None
        self._global_smart_filter_override: Optional[bool] = None
        # Circuit breaker state
        self._cb_consecutive_failures: int = 0
        self._cb_backoff_level: int = 0
        self._cb_open_until: float = 0.0
        self._cb_half_open_in_flight: bool = False
        if self.runtime_state_path is not None:
            self._load_runtime_state()

    # ── HTTP lifecycle ──

    def _get_http_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            jm = self.config.judge_model
            kwargs: dict[str, Any] = {
                "timeout": jm.timeout,
                "headers": {"User-Agent": _DEFAULT_USER_AGENT},
            }
            if jm.proxy:
                kwargs["proxy"] = jm.proxy
            self._http_client = httpx.AsyncClient(**kwargs)
        return self._http_client

    async def aclose(self) -> None:
        """Close the internally managed ``httpx.AsyncClient`` (if any)."""
        if self._http_client is not None and not self._injected_http_client:
            client = self._http_client
            self._http_client = None
            await client.aclose()

    # ── Circuit breaker ──

    def circuit_breaker_open(self, *, now: Optional[float] = None) -> bool:
        ts = time.time() if now is None else float(now)
        with self._lock:
            return ts < self._cb_open_until

    def _cb_try_acquire(self, now: float) -> tuple[bool, bool]:
        """Return ``(allowed, is_half_open_probe)``."""
        with self._lock:
            if self._cb_open_until <= 0.0:
                return True, False
            if now < self._cb_open_until:
                return False, False
            if self._cb_half_open_in_flight:
                return False, False
            self._cb_half_open_in_flight = True
            return True, True

    def _cb_record_success(self) -> None:
        with self._lock:
            self._cb_consecutive_failures = 0
            self._cb_backoff_level = 0
            self._cb_open_until = 0.0
            self._cb_half_open_in_flight = False

    def _cb_record_failure(
        self,
        *,
        status_code: Optional[int],
        now: float,
        was_half_open: bool,
    ) -> None:
        base_cd = self.config.judge_model.circuit_breaker_cooldown_seconds
        with self._lock:
            self._cb_half_open_in_flight = False
            immediate_trip = status_code in (402, 429)
            self._cb_consecutive_failures += 1
            if immediate_trip or was_half_open or self._cb_consecutive_failures >= _CIRCUIT_BREAKER_FAILURE_THRESHOLD:
                cooldown = min(
                    _CIRCUIT_BREAKER_MAX_COOLDOWN,
                    base_cd * (2 ** min(self._cb_backoff_level, 4)),
                )
                self._cb_open_until = now + cooldown
                self._cb_backoff_level = min(self._cb_backoff_level + 1, 4)
                logger.warning(
                    "ProactiveJudge circuit breaker opened for %.0fs (status=%s, failures=%d)",
                    cooldown,
                    status_code,
                    self._cb_consecutive_failures,
                )

    # ── Effective config & live runtime controls ──

    def effective_enabled(self, group_id: str) -> bool:
        with self._lock:
            rt = self._runtime_overrides.get(group_id)
            if rt is not None and rt.enabled is not None:
                return rt.enabled
            cfg_ov = self.config.groups.get(group_id)
            if cfg_ov is not None and cfg_ov.enabled is not None:
                return cfg_ov.enabled
            if self._global_enabled_override is not None:
                return self._global_enabled_override
            return self.config.enabled

    def effective_heat(self, group_id: str) -> int:
        with self._lock:
            rt = self._runtime_overrides.get(group_id)
            if rt is not None and rt.heat is not None:
                return rt.heat
            cfg_ov = self.config.groups.get(group_id)
            if cfg_ov is not None and cfg_ov.heat is not None:
                return cfg_ov.heat
            if self._global_heat_override is not None:
                return self._global_heat_override
            return self.config.heat

    def effective_smart_context_filter(self, group_id: str) -> bool:
        with self._lock:
            rt = self._runtime_overrides.get(group_id)
            if rt is not None and rt.smart_context_filter is not None:
                return rt.smart_context_filter
            cfg_ov = self.config.groups.get(group_id)
            if cfg_ov is not None and cfg_ov.smart_context_filter is not None:
                return cfg_ov.smart_context_filter
            if self._global_smart_filter_override is not None:
                return self._global_smart_filter_override
            return self.config.smart_context_filter

    def set_smart_context_filter(self, enabled: bool, *, group_id: Optional[str] = None) -> None:
        with self._lock:
            if group_id:
                ov = self._runtime_overrides.setdefault(group_id, GroupProactiveOverride())
                ov.smart_context_filter = bool(enabled)
            else:
                self._global_smart_filter_override = bool(enabled)
            self._save_runtime_state_locked()

    def set_enabled(self, enabled: bool, *, group_id: Optional[str] = None) -> None:
        with self._lock:
            if group_id:
                ov = self._runtime_overrides.setdefault(group_id, GroupProactiveOverride())
                ov.enabled = bool(enabled)
            else:
                self._global_enabled_override = bool(enabled)
            self._save_runtime_state_locked()

    def set_heat(self, heat: int, *, group_id: Optional[str] = None) -> int:
        clamped = max(0, min(100, int(heat)))
        with self._lock:
            if group_id:
                ov = self._runtime_overrides.setdefault(group_id, GroupProactiveOverride())
                ov.heat = clamped
            else:
                self._global_heat_override = clamped
            self._save_runtime_state_locked()
        return clamped

    def mark_busy(self, group_id: str, *, ttl_seconds: float = 180.0, now: Optional[float] = None) -> None:
        """Mark *group_id* as busy until ``mark_idle`` is called (or *ttl_seconds* elapses)."""
        if not group_id:
            return
        ts = time.time() if now is None else float(now)
        with self._lock:
            self._busy_until[group_id] = ts + max(5.0, float(ttl_seconds))

    def mark_idle(self, group_id: str) -> None:
        with self._lock:
            self._busy_until.pop(group_id, None)

    def is_busy(self, group_id: str, *, now: Optional[float] = None) -> bool:
        ts = time.time() if now is None else float(now)
        with self._lock:
            exp = self._busy_until.get(group_id)
            if exp is None:
                return False
            if ts >= exp:
                self._busy_until.pop(group_id, None)
                return False
            return True

    def mark_pending_recheck(self, group_id: str) -> None:
        """Record that *group_id* should re-run proactive evaluation once the active turn finishes."""
        if not group_id:
            return
        with self._lock:
            self._pending_recheck_groups.add(group_id)

    def consume_pending_recheck(self, group_id: str) -> bool:
        """Return True (once) if Judge was deferred while a turn was running."""
        with self._lock:
            if group_id in self._pending_recheck_groups:
                self._pending_recheck_groups.discard(group_id)
                return True
            return False

    def cancel_debounce(self, group_id: str) -> None:
        task = self._debounce_tasks.pop(group_id, None)
        if task and not task.done():
            task.cancel()

    def schedule_debounced(
        self,
        group_id: str,
        callback: Callable[[], Awaitable[None]],
        *,
        delay_seconds: Optional[float] = None,
    ) -> None:
        """Schedule *callback* after *delay_seconds* (default ``debounce_seconds``)."""
        self.cancel_debounce(group_id)
        delay = self.config.debounce_seconds if delay_seconds is None else max(0.0, float(delay_seconds))

        async def _runner() -> None:
            try:
                if delay > 0:
                    await asyncio.sleep(delay)
                await callback()
            except asyncio.CancelledError:
                return
            except Exception:
                logger.warning("Proactive judge task failed for group %s", group_id, exc_info=True)
            finally:
                if self._debounce_tasks.get(group_id) is asyncio.current_task():
                    self._debounce_tasks.pop(group_id, None)

        self._debounce_tasks[group_id] = asyncio.create_task(_runner())

    # ── Context slicing & formatting (NO character truncation) ──

    def _bot_names_str(self) -> str:
        return " / ".join(self.config.bot_names or ["小诗"])

    def _slice_delivered(self, delivered_entries: list[WindowEntry]) -> list[WindowEntry]:
        limit = self.config.max_delivered_messages
        if limit <= 0 or not delivered_entries:
            return []
        return list(delivered_entries[-limit:])

    def _slice_undelivered(self, undelivered_entries: list[WindowEntry]) -> list[WindowEntry]:
        limit = self.config.max_undelivered_messages
        if not undelivered_entries:
            return []
        return list(undelivered_entries[-limit:])

    def _build_idle_state(
        self,
        delivered_slice: list[WindowEntry],
        undelivered_slice: list[WindowEntry],
    ) -> str:
        parts: list[str] = []
        if delivered_slice:
            parts.append("【之前已聊过的前文（仅供参考语境）】")
            parts.extend(e.format_line(include_seq=False) for e in delivered_slice)
        parts.append("【最新未回复群消息】")
        parts.extend(e.format_line(include_seq=True) for e in undelivered_slice)
        return "\n".join(parts)

    def _build_filter_state(
        self,
        delivered_slice: list[WindowEntry],
        undelivered_prior_slice: list[WindowEntry],
        current_speaker: str,
        current_text: str,
    ) -> str:
        parts: list[str] = []
        if delivered_slice:
            parts.append("【之前已聊过的前文（仅供参考语境）】")
            parts.extend(e.format_line(include_seq=False) for e in delivered_slice)
        if undelivered_prior_slice:
            parts.append("【候选未读前文】")
            parts.extend(e.format_line(include_seq=True) for e in undelivered_prior_slice)
        parts.append(f"【当前消息】\n{current_speaker}: {current_text}")
        return "\n".join(parts)

    def _build_busy_state(
        self,
        active_turn: ActiveTurnContext,
        delivered_slice: list[WindowEntry],
        undelivered_slice: list[WindowEntry],
        *,
        current_msg: Optional[Union[WindowEntry, str]] = None,
        now: Optional[float] = None,
    ) -> str:
        ts_now = time.time() if now is None else float(now)
        elapsed_s = max(0, int(ts_now - active_turn.started_at))
        bot_names = self._bot_names_str()
        parts: list[str] = [
            f"【「{bot_names}」当前正在执行的任务】\n"
            f"发起人: {active_turn.speaker_label} | 意图: {active_turn.intent} | 已执行: {elapsed_s}s\n"
            f"任务内容: {active_turn.trigger_text}"
        ]
        if delivered_slice:
            parts.append("【之前已聊过的前文（仅供参考语境）】\n" + "\n".join(
                e.format_line(include_seq=False) for e in delivered_slice
            ))
        if undelivered_slice:
            parts.append("【最新未回复群消息】\n" + "\n".join(
                e.format_line(include_seq=True) for e in undelivered_slice
            ))
        if current_msg is not None:
            if isinstance(current_msg, WindowEntry):
                already_listed = any(e.seq == current_msg.seq for e in undelivered_slice)
                if not already_listed:
                    parts.append(f"【群里新收到的消息】\n{current_msg.format_line(include_seq=False)}")
            else:
                text = str(current_msg).strip()
                if text:
                    parts.append(f"【群里新收到的消息】\n{text}")
        return "\n\n".join(parts)

    # ── SystemOne Question Builders ──

    def _intent_question(self) -> dict[str, Any]:
        return {
            "type": "choice",
            "instructions": "判断最新/当前消息的意图类型。",
            "criteria": {
                "chat": "日常闲聊、打招呼、夸奖、感谢、吐槽、开玩笑、接梗、取消指令、轻松互动",
                "task": "查数据、查天气、技术求助、游戏数值/配装查询、翻译、写代码、算题或需要严谨详答/工具执行的任务",
            },
        }

    def _route_question(self) -> dict[str, Any]:
        return {
            "type": "choice",
            "instructions": "决定处理最新/当前消息的最佳执行路由。",
            "criteria": {
                "quick_chat": "日常闲聊、吐槽、寒暄、夸奖道谢、简单观点或生活常识回复（如晚饭吃啥、接梗安慰），不需要联网查最新游戏数据/市集/维基、不需要识图长文分析、不需要写脚本或操作本机",
                "agy_task": "需要外部深度执行代理（agy）处理的任务：查 PoE2 维基/市集物价/装备技能机制/POB/蓝贴/赛季开荒攻略、长图或英文截图翻译总结、联网查实时资料、写代码脚本或复杂技术分析",
                "hermes_native": "需要机器人本体（Hermes）直接管理的事务（通常由主人/管理员发起）：设置定时提醒/cron、查询或写入机器人长期记忆、群管配置、查看宿主机状态/磁盘/日志/服务",
            },
        }

    def _rel_seq_questions(
        self,
        candidates: list[WindowEntry],
        *,
        target_desc: str,
    ) -> dict[str, Any]:
        qs: dict[str, Any] = {}
        for entry in candidates:
            qs[f"rel_{entry.seq}"] = {
                "type": "noul",
                "instructions": f"判断未读消息 [#{entry.seq}] 是否是理解或回答{target_desc}真正需要的前文信息。",
                "criteria": f"[#{entry.seq}] 与{target_desc}话题直接相关且回答时需要参考",
            }
        return qs

    def _build_idle_questions(self, undelivered_slice: list[WindowEntry]) -> dict[str, Any]:
        bot_names = self._bot_names_str()
        qs: dict[str, Any] = {
            "addressed_to": {
                "type": "choice",
                "instructions": f"结合前文判断最新一条未回复群消息主要是在对谁说话（机器人名叫「{bot_names}」）。",
                "criteria": {
                    "bot": f"主要是对机器人「{bot_names}」说的（包括直接点名、紧接「{bot_names}」刚说的话继续聊/追问、省略主语对她提建议/要求、或接她的话开玩笑/起哄/夸奖/道谢）",
                    "others": "明确是群友之间互相交流，对话对象是别的群友",
                    "group": "面向群里所有人抛出话题、提问或感慨",
                    "unclear": "对象不明确（如纯笑声、单字感叹等）",
                },
            },
            "should_reply": {
                "type": "noul",
                "instructions": f"结合前文与社交礼貌，判断机器人「{bot_names}」现在是否应该回复最新消息。如果是对「{bot_names}」说的（含夸奖/道谢/追问/起哄）或群里明确的技术求助，应回复；如果是群友私聊、互相约饭、纯水群或切换话题找别人，不应插话。",
                "criteria": f"「{bot_names}」应该回复最新消息",
            },
            "intent": self._intent_question(),
            "route": self._route_question(),
        }
        if len(undelivered_slice) > 1:
            latest_seq = undelivered_slice[-1].seq
            qs.update(
                self._rel_seq_questions(
                    undelivered_slice[:-1],
                    target_desc=f"最新消息（[#{latest_seq}]）",
                )
            )
        return qs

    def _build_busy_questions(
        self,
        *,
        is_direct_mention: bool,
        rel_candidates: list[WindowEntry],
    ) -> dict[str, Any]:
        bot_names = self._bot_names_str()
        if is_direct_mention:
            relation_criteria = {
                "followup": f"新消息是对「{bot_names}」当前正在执行任务的同话题补充、修正、追问或取消（需要打断或合并到当前任务）",
                "new_topic": f"新消息是发给「{bot_names}」的另一个独立新话题，与当前任务无关（应排队等待，不打断当前任务）",
            }
        else:
            relation_criteria = {
                "followup": f"新消息是对「{bot_names}」当前正在执行任务的同话题补充、修正、追问或取消（需要打断或合并到当前任务）",
                "new_topic": f"新消息是发给「{bot_names}」的另一个独立新话题，与当前任务无关（应排队/稍后处理，不打断当前任务）",
                "ignore": f"新消息是群友之间互相聊天或无关水群，不是发给「{bot_names}」的（直接忽略）",
            }
        qs: dict[str, Any] = {
            "relation": {
                "type": "choice",
                "instructions": f"机器人「{bot_names}」当前正在执行一个活跃任务，群里收到了新消息。请判断新消息与当前任务的关系。",
                "criteria": relation_criteria,
            },
            "intent": self._intent_question(),
            "route": self._route_question(),
        }
        if rel_candidates:
            qs.update(self._rel_seq_questions(rel_candidates, target_desc="最新收到的消息"))
        return qs

    # ── SystemOne HTTP transport ──

    async def _post_systemone(
        self,
        state: str,
        questions: dict[str, Any],
        *,
        timeout: Optional[float] = None,
        now: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        """Execute a single SystemOne decision request.

        Returns the parsed ``answers`` dict on success, or ``None`` if the API
        key is missing, the circuit breaker is open, or the request fails.
        """
        ts_now = time.time() if now is None else float(now)
        jm = self.config.judge_model
        api_key = jm.resolve_api_key()
        if not api_key:
            logger.warning(
                "ProactiveJudge: API key missing (env=%s); skipping SystemOne call",
                jm.api_key_env,
            )
            return None

        allowed, is_half_open = self._cb_try_acquire(ts_now)
        if not allowed:
            logger.info("ProactiveJudge: circuit breaker open; skipping SystemOne call")
            return None

        url = jm.systemone_url
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": _DEFAULT_USER_AGENT,
            **jm.extra_headers,
        }
        payload = {
            "model": jm.model,
            "state": state,
            "questions": questions,
        }
        eff_timeout = jm.timeout if timeout is None else max(0.5, float(timeout))
        client = self._get_http_client()
        try:
            resp = await client.post(url, headers=headers, json=payload, timeout=eff_timeout)
            if resp.status_code >= 400:
                raise _SystemOneError(
                    f"HTTP {resp.status_code}: {resp.text[:200]}",
                    status_code=resp.status_code,
                )
            data = resp.json()
            answers = data.get("answers")
            if not isinstance(answers, dict):
                raise _SystemOneError("missing answers dict in SystemOne response", status_code=resp.status_code)
            self._cb_record_success()
            return answers
        except _SystemOneError as exc:
            logger.warning("ProactiveJudge SystemOne error (%s): %s", jm.model, exc)
            self._cb_record_failure(
                status_code=exc.status_code,
                now=ts_now,
                was_half_open=is_half_open,
            )
            return None
        except Exception as exc:
            logger.warning(
                "ProactiveJudge SystemOne request failed (%s): %s: %s",
                jm.model,
                type(exc).__name__,
                exc,
            )
            self._cb_record_failure(
                status_code=None,
                now=ts_now,
                was_half_open=is_half_open,
            )
            return None

    # ── Public Decision Pipelines ──

    async def evaluate(
        self,
        group_id: str,
        delivered_entries: list[WindowEntry],
        undelivered_entries: list[WindowEntry],
        *,
        now: Optional[float] = None,
    ) -> JudgeDecision:
        """Decide whether to proactively reply in *group_id* (idle non-@ path)."""
        ts = time.time() if now is None else float(now)
        enabled = self.effective_enabled(group_id)
        heat = self.effective_heat(group_id)
        threshold = heat_to_threshold(heat)

        if not enabled:
            return JudgeDecision(False, 0, threshold, "", skipped_reason="proactive_disabled")
        if heat <= 0:
            return JudgeDecision(False, 0, threshold, "", skipped_reason="heat_zero")
        if not undelivered_entries:
            return JudgeDecision(False, 0, threshold, "", skipped_reason="no_new_messages")
        if self.is_busy(group_id, now=ts):
            self.mark_pending_recheck(group_id)
            return JudgeDecision(False, 0, threshold, "", skipped_reason="group_busy")

        with self._lock:
            if self.config.cooldown_seconds > 0:
                last_ts = self._last_proactive_ts.get(group_id, 0.0)
                if ts - last_ts < self.config.cooldown_seconds:
                    return JudgeDecision(False, 0, threshold, "", skipped_reason="cooldown")
            dq = self._recent_proactive_ts.setdefault(group_id, deque())
            cutoff = ts - 60.0
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= self.config.max_proactive_per_minute:
                return JudgeDecision(False, 0, threshold, "", skipped_reason="per_minute_cap")

        delivered_slice = self._slice_delivered(delivered_entries)
        undelivered_slice = self._slice_undelivered(undelivered_entries)
        latest_text = undelivered_slice[-1].content if undelivered_slice else ""
        force_agy = _has_agy_prefix(latest_text)
        state = self._build_idle_state(delivered_slice, undelivered_slice)
        questions = self._build_idle_questions(undelivered_slice)

        answers = await self._post_systemone(state, questions, now=ts)
        if answers is None:
            return JudgeDecision(
                should_reply=False,
                score=0,
                threshold=threshold,
                reason="judge_degraded",
                skipped_reason="judge_degraded",
                degraded=True,
                route="agy_task" if force_agy else "quick_chat",
                route_confidence=1.0 if force_agy else 0.0,
            )

        jm = self.config.judge_model
        addressed_to, addr_conf = _extract_choice(
            answers, "addressed_to", ("bot", "others", "group", "unclear"), "unclear"
        )
        should_reply_prob = _extract_noul(answers, "should_reply", 0.0)
        intent, _ = _extract_choice(answers, "intent", ("chat", "task"), "chat")
        route, route_conf = _extract_choice(answers, "route", _ROUTE_CHOICES, "quick_chat")
        if force_agy:
            route = "agy_task"
            route_conf = 1.0
            intent = "task"

        score = max(0, min(100, round(should_reply_prob * 100)))
        boosted = False
        if addressed_to == "bot" and addr_conf >= jm.bot_addressed_min_confidence:
            if score < jm.bot_addressed_floor_score:
                score = jm.bot_addressed_floor_score
                boosted = True

        relevant_seqs: list[int] = []
        if len(undelivered_slice) > 1:
            for entry in undelivered_slice[:-1]:
                if _extract_noul(answers, f"rel_{entry.seq}", 0.0) >= jm.rel_seq_threshold:
                    relevant_seqs.append(entry.seq)

        reason = (
            f"addr={addressed_to}({addr_conf:.2f}) p={should_reply_prob:.2f}"
            f"{' [bot_floor]' if boosted else ''} int={intent} route={route}({route_conf:.2f})"
        )
        should_reply = score >= threshold
        if should_reply:
            with self._lock:
                self._last_proactive_ts[group_id] = ts
                self._recent_proactive_ts.setdefault(group_id, deque()).append(ts)

        return JudgeDecision(
            should_reply=should_reply,
            score=score,
            threshold=threshold,
            reason=reason,
            relevant_seqs=relevant_seqs,
            intent=intent,
            addressed_to=addressed_to,
            degraded=False,
            route=route,
            route_confidence=route_conf,
        )

    async def evaluate_while_busy(
        self,
        group_id: str,
        active_turn: ActiveTurnContext,
        delivered_entries: list[WindowEntry],
        undelivered_entries: list[WindowEntry],
        *,
        is_direct_mention: bool,
        current_msg: Optional[Union[WindowEntry, str]] = None,
        now: Optional[float] = None,
    ) -> BusyRelationDecision:
        """Route incoming messages while *active_turn* is running in *group_id*."""
        ts = time.time() if now is None else float(now)
        delivered_slice = self._slice_delivered(delivered_entries)
        undelivered_slice = self._slice_undelivered(undelivered_entries)

        # Determine which prior undelivered messages are candidates for rel_{seq}
        if isinstance(current_msg, WindowEntry):
            rel_candidates = [e for e in undelivered_slice if e.seq != current_msg.seq]
        elif isinstance(current_msg, str) and current_msg.strip():
            rel_candidates = list(undelivered_slice)
        elif len(undelivered_slice) > 1:
            rel_candidates = undelivered_slice[:-1]
        else:
            rel_candidates = []

        if isinstance(current_msg, WindowEntry):
            latest_text = current_msg.content
        elif isinstance(current_msg, str):
            latest_text = current_msg
        elif undelivered_slice:
            latest_text = undelivered_slice[-1].content
        else:
            latest_text = ""
        force_agy = _has_agy_prefix(latest_text)

        state = self._build_busy_state(
            active_turn,
            delivered_slice,
            undelivered_slice,
            current_msg=current_msg,
            now=ts,
        )
        questions = self._build_busy_questions(
            is_direct_mention=is_direct_mention,
            rel_candidates=rel_candidates,
        )

        answers = await self._post_systemone(state, questions, now=ts)
        if answers is None:
            if is_direct_mention:
                return BusyRelationDecision(
                    relation="new_topic",
                    confidence=0.0,
                    intent="task",
                    relevant_seqs=self._fallback_recent_seqs(rel_candidates, now=ts),
                    reason="judge_degraded: busy_mention_queue",
                    degraded=True,
                    route="agy_task" if force_agy else "quick_chat",
                    route_confidence=1.0 if force_agy else 0.0,
                )
            self.mark_pending_recheck(group_id)
            return BusyRelationDecision(
                relation="ignore",
                confidence=0.0,
                intent="chat",
                relevant_seqs=None,
                reason="judge_degraded: busy_non_mention_defer",
                degraded=True,
                route="agy_task" if force_agy else "quick_chat",
                route_confidence=1.0 if force_agy else 0.0,
            )

        allowed_relations = ("followup", "new_topic") if is_direct_mention else ("followup", "new_topic", "ignore")
        default_relation = "new_topic" if is_direct_mention else "ignore"
        relation, rel_conf = _extract_choice(answers, "relation", allowed_relations, default_relation)
        intent, _ = _extract_choice(answers, "intent", ("chat", "task"), "task" if is_direct_mention else "chat")
        route, route_conf = _extract_choice(answers, "route", _ROUTE_CHOICES, "quick_chat")
        if force_agy:
            route = "agy_task"
            route_conf = 1.0
            intent = "task"

        jm = self.config.judge_model
        relevant_seqs: list[int] = [
            e.seq for e in rel_candidates if _extract_noul(answers, f"rel_{e.seq}", 0.0) >= jm.rel_seq_threshold
        ]
        return BusyRelationDecision(
            relation=relation,
            confidence=rel_conf,
            intent=intent,
            relevant_seqs=relevant_seqs,
            reason=f"rel={relation}({rel_conf:.2f}) int={intent} route={route}({route_conf:.2f})",
            degraded=False,
            route=route,
            route_confidence=route_conf,
        )

    @staticmethod
    def _fallback_recent_seqs(
        undelivered_prior: list[WindowEntry],
        *,
        now: Optional[float] = None,
        max_age_seconds: float = 180.0,
        max_count: int = 3,
    ) -> list[int]:
        ts_now = time.time() if now is None else float(now)
        recent = [e.seq for e in undelivered_prior if (ts_now - e.ts) <= max_age_seconds]
        return recent[-max_count:]

    async def classify_for_dispatch(
        self,
        group_id: str,
        delivered_entries: list[WindowEntry],
        undelivered_prior: list[WindowEntry],
        current_speaker: str,
        current_text: str,
        *,
        timeout: Optional[float] = None,
        now: Optional[float] = None,
    ) -> RouteDecision:
        """Classify ``intent``, 3-way ``route``, and ``relevant_seqs`` in a single SystemOne call."""
        force_agy = _has_agy_prefix(current_text)
        if force_agy and not undelivered_prior:
            return RouteDecision(
                intent="task",
                route="agy_task",
                route_confidence=1.0,
                relevant_seqs=[],
                degraded=False,
            )

        delivered_slice = self._slice_delivered(delivered_entries)
        prior_slice = self._slice_undelivered(undelivered_prior)
        state = self._build_filter_state(delivered_slice, prior_slice, current_speaker, current_text)
        questions: dict[str, Any] = {
            "intent": self._intent_question(),
            "route": self._route_question(),
        }
        if prior_slice:
            questions.update(self._rel_seq_questions(prior_slice, target_desc="当前消息"))

        answers = await self._post_systemone(state, questions, timeout=timeout, now=now)
        if answers is None:
            return RouteDecision(
                intent="task",
                route="agy_task" if force_agy else "quick_chat",
                route_confidence=1.0 if force_agy else 0.0,
                relevant_seqs=self._fallback_recent_seqs(undelivered_prior, now=now) if undelivered_prior else [],
                degraded=True,
            )

        intent, _ = _extract_choice(answers, "intent", ("chat", "task"), "task")
        route, route_conf = _extract_choice(answers, "route", _ROUTE_CHOICES, "quick_chat")
        if force_agy:
            route = "agy_task"
            route_conf = 1.0
            intent = "task"

        threshold = self.config.judge_model.rel_seq_threshold
        selected = [e.seq for e in prior_slice if _extract_noul(answers, f"rel_{e.seq}", 0.0) >= threshold]
        return RouteDecision(
            intent=intent,
            route=route,
            route_confidence=route_conf,
            relevant_seqs=selected,
            degraded=False,
        )

    async def classify_intent(
        self,
        current_speaker: str,
        current_text: str,
        *,
        timeout: Optional[float] = None,
        default: str = "task",
        now: Optional[float] = None,
    ) -> str:
        """Classify ``chat`` vs ``task`` for direct @-mentions without unread prior context."""
        state = f"【当前消息】\n{current_speaker}: {current_text}"
        questions = {"intent": self._intent_question()}
        answers = await self._post_systemone(state, questions, timeout=timeout, now=now)
        if answers is None:
            return default
        intent, _ = _extract_choice(answers, "intent", ("chat", "task"), default)
        return intent

    async def classify_and_filter(
        self,
        group_id: str,
        delivered_entries: list[WindowEntry],
        undelivered_prior: list[WindowEntry],
        current_speaker: str,
        current_text: str,
        *,
        timeout: Optional[float] = None,
        now: Optional[float] = None,
    ) -> tuple[str, list[int]]:
        """Classify ``intent`` (``chat`` vs ``task``) AND select relevant ``seq`` IDs in one call."""
        if not undelivered_prior:
            intent = await self.classify_intent(
                current_speaker,
                current_text,
                timeout=timeout,
                default="task",
                now=now,
            )
            return intent, []

        delivered_slice = self._slice_delivered(delivered_entries)
        prior_slice = self._slice_undelivered(undelivered_prior)
        state = self._build_filter_state(delivered_slice, prior_slice, current_speaker, current_text)
        questions: dict[str, Any] = {"intent": self._intent_question()}
        questions.update(self._rel_seq_questions(prior_slice, target_desc="当前消息"))

        answers = await self._post_systemone(state, questions, timeout=timeout, now=now)
        if answers is None:
            return "task", self._fallback_recent_seqs(undelivered_prior, now=now)

        intent, _ = _extract_choice(answers, "intent", ("chat", "task"), "task")
        threshold = self.config.judge_model.rel_seq_threshold
        selected = [e.seq for e in prior_slice if _extract_noul(answers, f"rel_{e.seq}", 0.0) >= threshold]
        return intent, selected

    async def filter_relevant_context(
        self,
        group_id: str,
        delivered_entries: list[WindowEntry],
        undelivered_prior: list[WindowEntry],
        current_speaker: str,
        current_text: str,
        *,
        timeout: Optional[float] = None,
        now: Optional[float] = None,
    ) -> list[int]:
        """Backward-compatible wrapper returning only ``relevant_seqs``."""
        _, seqs = await self.classify_and_filter(
            group_id,
            delivered_entries,
            undelivered_prior,
            current_speaker,
            current_text,
            timeout=timeout,
            now=now,
        )
        return seqs

    # ── Runtime state persistence ──

    def _load_runtime_state(self) -> None:
        if not self.runtime_state_path or not self.runtime_state_path.exists():
            return
        try:
            data = json.loads(self.runtime_state_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(data, dict):
            return
        if data.get("global_enabled") is not None:
            self._global_enabled_override = bool(data["global_enabled"])
        if data.get("global_heat") is not None:
            self._global_heat_override = max(0, min(100, int(data["global_heat"])))
        if data.get("global_smart_context_filter") is not None:
            self._global_smart_filter_override = bool(data["global_smart_context_filter"])
        for gid, ov in (data.get("groups") or {}).items():
            if isinstance(ov, dict):
                self._runtime_overrides[str(gid)] = GroupProactiveOverride(
                    enabled=bool(ov["enabled"]) if ov.get("enabled") is not None else None,
                    heat=max(0, min(100, int(ov["heat"]))) if ov.get("heat") is not None else None,
                    smart_context_filter=(
                        bool(ov["smart_context_filter"])
                        if ov.get("smart_context_filter") is not None
                        else None
                    ),
                )

    def _save_runtime_state_locked(self) -> None:
        if not self.runtime_state_path:
            return
        payload = {
            "global_enabled": self._global_enabled_override,
            "global_heat": self._global_heat_override,
            "global_smart_context_filter": self._global_smart_filter_override,
            "groups": {
                gid: {
                    "enabled": ov.enabled,
                    "heat": ov.heat,
                    "smart_context_filter": ov.smart_context_filter,
                }
                for gid, ov in self._runtime_overrides.items()
            },
        }
        try:
            self.runtime_state_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=str(self.runtime_state_path.parent), suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(payload, fh, ensure_ascii=False, indent=2)
                os.replace(tmp, self.runtime_state_path)
            except Exception:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
        except OSError:
            logger.warning("Failed to persist proactive runtime state", exc_info=True)
