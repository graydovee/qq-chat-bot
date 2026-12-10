"""Lightweight auxiliary Judge LLM router with 0-100 heat control.

For non-@ messages in allowed QQ groups when proactive mode is enabled:
1. Short-circuits immediately with ZERO LLM calls when ``enabled=False`` or ``heat=0``.
2. Debounces rapid bursts (default 2.0s) so back-to-back messages from group
   members are judged once together.
3. Skips if the main agent is already in-flight for the group, if optional
   ``cooldown_seconds`` has not elapsed (default 0 — disabled so natural
   multi-turn back-and-forth with Xiaoshi works seamlessly), or if the
   per-minute safety cap is hit.
4. Queries a fast, lightweight OpenAI-compatible model (default:
   ``opencode/deepseek-v4.1-flash``) with the full active sliding window
   (marking previously delivered messages + bot replies vs new undelivered
   messages) to obtain a 0-100 willingness ``score``.
5. Triggers the main Hermes agent when ``score >= heat_to_threshold(heat)``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

import httpx

from .group_window import WindowEntry

logger = logging.getLogger(__name__)


def heat_to_threshold(heat: int) -> int:
    """Map user-facing heat ``0..100`` to minimum Judge willingness score ``5..101``.

    - ``heat == 0``   -> ``101`` (never triggers; LLM is skipped)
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
    model: str = "deepseek-v4.1-flash"
    timeout: float = 15.0
    extra_headers: dict[str, str] = field(
        default_factory=lambda: {"x-opencode-session": "hermes-qq-judge"}
    )

    def resolve_api_key(self) -> str:
        if self.api_key and self.api_key.strip():
            return self.api_key.strip()
        if self.api_key_env:
            return (os.getenv(self.api_key_env) or "").strip()
        return ""


@dataclass
class GroupProactiveOverride:
    enabled: Optional[bool] = None
    heat: Optional[int] = None


@dataclass
class ProactiveConfig:
    enabled: bool = False
    heat: int = 30
    bot_names: list[str] = field(default_factory=lambda: ["小诗"])
    debounce_seconds: float = 2.0
    cooldown_seconds: float = 0.0
    max_proactive_per_minute: int = 6
    passive_reply_limit: int = 5
    judge_model: JudgeModelConfig = field(default_factory=JudgeModelConfig)
    groups: dict[str, GroupProactiveOverride] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Any) -> "ProactiveConfig":
        if not isinstance(raw, dict):
            return cls()
        jm_raw = raw.get("judge_model") if isinstance(raw.get("judge_model"), dict) else {}
        default_jm = JudgeModelConfig()
        headers = jm_raw.get("extra_headers")
        if not isinstance(headers, dict):
            headers = dict(default_jm.extra_headers)
        jm = JudgeModelConfig(
            base_url=str(jm_raw.get("base_url") or default_jm.base_url).strip().rstrip("/"),
            api_key_env=str(jm_raw.get("api_key_env") or default_jm.api_key_env).strip(),
            api_key=str(jm_raw.get("api_key") or "").strip(),
            model=str(jm_raw.get("model") or default_jm.model).strip(),
            timeout=float(jm_raw.get("timeout", default_jm.timeout)),
            extra_headers={str(k): str(v) for k, v in headers.items()},
        )
        groups_out: dict[str, GroupProactiveOverride] = {}
        raw_groups = raw.get("groups")
        if isinstance(raw_groups, dict):
            for gid, gcfg in raw_groups.items():
                if isinstance(gcfg, dict):
                    en = gcfg.get("enabled")
                    ht = gcfg.get("heat")
                    groups_out[str(gid)] = GroupProactiveOverride(
                        enabled=bool(en) if en is not None else None,
                        heat=max(0, min(100, int(ht))) if ht is not None else None,
                    )
        bot_names_raw = raw.get("bot_names")
        if isinstance(bot_names_raw, list) and bot_names_raw:
            bot_names = [str(x).strip() for x in bot_names_raw if str(x).strip()]
        else:
            bot_names = ["小诗"]
        return cls(
            enabled=bool(raw.get("enabled", False)),
            heat=max(0, min(100, int(raw.get("heat", 30)))),
            bot_names=bot_names,
            debounce_seconds=max(0.0, float(raw.get("debounce_seconds", 2.0))),
            cooldown_seconds=max(0.0, float(raw.get("cooldown_seconds", 0.0))),
            max_proactive_per_minute=max(1, int(raw.get("max_proactive_per_minute", 6))),
            passive_reply_limit=max(1, int(raw.get("passive_reply_limit", 5))),
            judge_model=jm,
            groups=groups_out,
        )


@dataclass
class JudgeDecision:
    should_reply: bool
    score: int
    threshold: int
    reason: str
    reply_hint: str = ""
    skipped_reason: str = ""


_JUDGE_SYSTEM_PROMPT = """你是一个 QQ 群聊主动搭话路由器，负责替机器人「{bot_names}」判断：结合当前群聊上下文，现在是否适合由她主动插一句嘴回复。

请严格只输出一个 JSON 对象，格式为：
{{"score": 0到100之间的整数, "reason": "不超过20字的简短理由", "reply_hint": "若需回复给主模型的一句简短提示，否则空字符串"}}

评分标准：
- 90-100：群友明确叫了机器人名字（如「{bot_names}」）、直接向机器人提问、或者正在紧接机器人刚才的发言继续追问/对话（即使没有@）。
- 65-89：群友提出了明确的技术/游戏/生活求助问题且机器人能帮上大忙，或者出现很自然适合机器人接梗的话题。
- 40-64：群友普通有趣讨论，机器人偶尔插一句显得活跃但不算必须。
- 0-39：纯表情/单字/水群、群友之间明确的私下点名对话、或者机器人刚发完言而新消息并没有接她的话（避免刷屏抢话）。

不要输出任何 JSON 以外的文字。"""


def _parse_judge_json(raw_text: str) -> tuple[int, str, str]:
    """Extract ``(score, reason, reply_hint)`` defensively from Judge LLM output."""
    text = (raw_text or "").strip()
    if not text:
        return 0, "empty judge response", ""
    # Strip markdown code fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidate = fenced.group(1) if fenced else text
    if not candidate.startswith("{"):
        brace = re.search(r"\{.*\}", candidate, re.S)
        if brace:
            candidate = brace.group(0)
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        m = re.search(r'"score"\s*:\s*(\d+)', text)
        score = int(m.group(1)) if m else 0
        return max(0, min(100, score)), "regex-parsed", ""
    if not isinstance(data, dict):
        return 0, "non-dict json", ""
    try:
        score = int(float(data.get("score", 0)))
    except (TypeError, ValueError):
        score = 0
    score = max(0, min(100, score))
    reason = str(data.get("reason", "")).strip()[:80]
    hint = str(data.get("reply_hint", "")).strip()[:120]
    return score, reason, hint


class ProactiveJudge:
    """Manages per-group proactive state, debounce, safety limits, and Judge LLM calls."""

    def __init__(
        self,
        config: ProactiveConfig,
        *,
        runtime_state_path: Optional[Path] = None,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self.config = config
        self.runtime_state_path = runtime_state_path
        self._http_client = http_client
        self._lock = threading.RLock()
        self._busy_groups: set[str] = set()
        self._last_proactive_ts: dict[str, float] = {}
        self._recent_proactive_ts: dict[str, deque[float]] = {}
        self._debounce_tasks: dict[str, asyncio.Task] = {}
        self._runtime_overrides: dict[str, GroupProactiveOverride] = {}
        self._global_enabled_override: Optional[bool] = None
        self._global_heat_override: Optional[int] = None
        if self.runtime_state_path is not None:
            self._load_runtime_state()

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

    def mark_busy(self, group_id: str) -> None:
        with self._lock:
            self._busy_groups.add(group_id)

    def mark_idle(self, group_id: str) -> None:
        with self._lock:
            self._busy_groups.discard(group_id)

    def is_busy(self, group_id: str) -> bool:
        with self._lock:
            return group_id in self._busy_groups

    def cancel_debounce(self, group_id: str) -> None:
        task = self._debounce_tasks.pop(group_id, None)
        if task and not task.done():
            task.cancel()

    def schedule_debounced(
        self,
        group_id: str,
        callback: Callable[[], Awaitable[None]],
    ) -> None:
        """Schedule *callback* after ``debounce_seconds``, cancelling any prior pending timer."""
        self.cancel_debounce(group_id)
        delay = self.config.debounce_seconds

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

    # ── Decision pipeline ──

    async def evaluate(
        self,
        group_id: str,
        delivered_entries: list[WindowEntry],
        undelivered_entries: list[WindowEntry],
        *,
        now: Optional[float] = None,
    ) -> JudgeDecision:
        """Decide whether to proactively reply in *group_id*."""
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
        if self.is_busy(group_id):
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

        score, reason, reply_hint = await self._call_judge_llm(
            delivered_entries, undelivered_entries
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
            reply_hint=reply_hint,
        )

    def _build_judge_messages(
        self,
        delivered_entries: list[WindowEntry],
        undelivered_entries: list[WindowEntry],
    ) -> list[dict[str, str]]:
        bot_names_str = " / ".join(self.config.bot_names or ["小诗"])
        system_prompt = _JUDGE_SYSTEM_PROMPT.format(bot_names=bot_names_str)
        parts: list[str] = []
        if delivered_entries:
            parts.append("【之前已聊过的前文（仅供参考语境）】")
            parts.extend(e.format_line() for e in delivered_entries[-10:])
        parts.append("【最新未回复的群消息（请基于这部分判断是否需要主动搭话）】")
        parts.extend(e.format_line() for e in undelivered_entries)
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "\n".join(parts)},
        ]

    async def _call_judge_llm(
        self,
        delivered_entries: list[WindowEntry],
        undelivered_entries: list[WindowEntry],
    ) -> tuple[int, str, str]:
        jm = self.config.judge_model
        api_key = jm.resolve_api_key()
        if not api_key:
            logger.warning(
                "ProactiveJudge: API key missing (env=%s); skipping proactive judge",
                jm.api_key_env,
            )
            return 0, "missing_api_key", ""

        url = f"{jm.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            **jm.extra_headers,
        }
        payload = {
            "model": jm.model,
            "messages": self._build_judge_messages(delivered_entries, undelivered_entries),
            "temperature": 0.1,
            "max_tokens": 150,
            "stream": False,
        }

        own_client = self._http_client is None
        client = self._http_client or httpx.AsyncClient(timeout=jm.timeout)
        try:
            resp = await client.post(url, headers=headers, json=payload, timeout=jm.timeout)
            resp.raise_for_status()
            data = resp.json()
            content = (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
            return _parse_judge_json(str(content or ""))
        except Exception as exc:
            logger.warning("ProactiveJudge LLM request failed (%s): %s", jm.model, exc)
            return 0, f"judge_error: {type(exc).__name__}", ""
        finally:
            if own_client:
                await client.aclose()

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
        for gid, ov in (data.get("groups") or {}).items():
            if isinstance(ov, dict):
                self._runtime_overrides[str(gid)] = GroupProactiveOverride(
                    enabled=bool(ov["enabled"]) if ov.get("enabled") is not None else None,
                    heat=max(0, min(100, int(ov["heat"]))) if ov.get("heat") is not None else None,
                )

    def _save_runtime_state_locked(self) -> None:
        if not self.runtime_state_path:
            return
        payload = {
            "global_enabled": self._global_enabled_override,
            "global_heat": self._global_heat_override,
            "groups": {
                gid: {"enabled": ov.enabled, "heat": ov.heat}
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
