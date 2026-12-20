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
    smart_context_filter: Optional[bool] = None


@dataclass
class ProactiveConfig:
    enabled: bool = False
    heat: int = 30
    smart_context_filter: bool = True
    bot_names: list[str] = field(default_factory=lambda: ["小诗"])
    debounce_seconds: float = 10.0
    cooldown_seconds: float = 0.0
    max_proactive_per_minute: int = 6
    passive_reply_limit: int = 5
    pass_images_to_main: bool = True
    max_context_images: int = 4
    vision_model: Optional[dict[str, Any]] = None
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
                    sf = gcfg.get("smart_context_filter")
                    groups_out[str(gid)] = GroupProactiveOverride(
                        enabled=bool(en) if en is not None else None,
                        heat=max(0, min(100, int(ht))) if ht is not None else None,
                        smart_context_filter=bool(sf) if sf is not None else None,
                    )
        bot_names_raw = raw.get("bot_names")
        if isinstance(bot_names_raw, list) and bot_names_raw:
            bot_names = [str(x).strip() for x in bot_names_raw if str(x).strip()]
        else:
            bot_names = ["小诗"]
        return cls(
            enabled=bool(raw.get("enabled", False)),
            heat=max(0, min(100, int(raw.get("heat", 30)))),
            smart_context_filter=bool(raw.get("smart_context_filter", True)),
            bot_names=bot_names,
            debounce_seconds=max(0.0, float(raw.get("debounce_seconds", 10.0))),
            cooldown_seconds=max(0.0, float(raw.get("cooldown_seconds", 0.0))),
            max_proactive_per_minute=max(1, int(raw.get("max_proactive_per_minute", 6))),
            passive_reply_limit=max(1, int(raw.get("passive_reply_limit", 5))),
            pass_images_to_main=bool(raw.get("pass_images_to_main", True)),
            max_context_images=max(0, int(raw.get("max_context_images", 4))),
            vision_model=raw.get("vision_model") if isinstance(raw.get("vision_model"), dict) else None,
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
    relevant_seqs: Optional[list[int]] = None
    intent: str = "chat"  # "chat" | "task"
    addressed_to: str = "unclear"  # "bot" | "others" | "group" | "unclear"
    skipped_reason: str = ""


_JUDGE_SYSTEM_PROMPT = """你是 QQ 群聊中机器人「{bot_names}」的发言直觉判断器。
消息格式为 `[HH:MM] 昵称 [身份:..., id:短ID]: 内容`（`id:...` 仅用于区分不同群友）。

请先结合前文判断最新消息**是在对谁说话**，再像一个懂分寸、有礼貌的真实群成员一样判断是否应该由「{bot_names}」回应。

请严格只输出一个 JSON 对象，按以下字段顺序：
{{"addressed_to": "bot"|"others"|"group"|"unclear", "reason": "不超过25字的简短判断，先说明谁在对谁说", "score": 0到100之间的整数, "intent": "chat"或"task", "relevant_seqs": [相关未读消息的整数seq编号]}}

字段说明：
- addressed_to（必须先判断对话对象）：
  - "bot"：最新消息主要是对「{bot_names}」说的（包括直接点名、紧接「{bot_names}」刚说的话继续聊、省略主语对她提建议/要求，或接她的话开玩笑/起哄/夸奖/道谢）；
  - "others"：明确是群友之间互相交流，对话对象是别的群友；
  - "group"：面向群里所有人抛出话题、提问或感慨；
  - "unclear"：对象不明确（如纯笑声、单字感叹等）。
- score（结合 addressed_to 与语境自主打分）：
  - addressed_to 为 "bot" 时，对方正在跟「{bot_names}」说话（即使是开玩笑或打趣），按正常社交礼貌应自然回应，请打高分（75–100）；
  - 其他情况（"group" / "others" / "unclear"），请结合群聊氛围与常识自行判断是否适合「{bot_names}」插话，自由给出 0–100 之间的分数。
- intent：
  - "chat"：日常闲聊、打招呼、夸奖、感谢、吐槽、开玩笑、接梗、轻松互动；
  - "task"：查数据、技术求助、游戏数值/配装查询、翻译、写代码、算题或需要严谨详答的任务。
- relevant_seqs：
  - 只能从「最新未回复群消息」中带有 [#数字] 标记的条目里挑选，只选理解或回应当前话题真正需要的前文；若最新消息本身已完整，请输出空数组 []。

不要输出任何 JSON 以外的文字。"""

_CONTEXT_FILTER_SYSTEM_PROMPT = """你是 QQ 群聊路由器。群友刚刚在群里发了一条「当前消息」给机器人「{bot_names}」，请同时判断：
1. 这条消息属于日常闲聊("chat")还是查数据/技术求助/工具任务("task")；
2. 若提供了「候选未读前文」，挑出回答「当前消息」真正需要的相关前文编号。

请严格只输出一个 JSON 对象，格式为：
{{"intent": "chat"或"task", "relevant_seqs": [相关候选消息的整数seq编号]}}

规则：
- intent："chat" = 日常闲聊/打招呼/夸奖/接梗/轻松互动；"task" = 查数据/技术求助/游戏数值查询/翻译/写代码/算题/跑工具。
- relevant_seqs：只能从「候选未读前文」中带有 [#数字] 标记的条目里挑选；若无候选前文或当前消息已独立完整，请输出 []。

不要输出任何 JSON 以外的文字。"""

_INTENT_ONLY_SYSTEM_PROMPT = """请判断群友发给机器人「{bot_names}」的这条消息属于日常闲聊("chat")还是查数据/技术求助/工具任务("task")。
严格只输出一个 JSON 对象：{{"intent": "chat"或"task"}}。不要输出其他任何文字。"""


def _coerce_intent(raw: Any, *, default: str = "chat") -> str:
    val = str(raw or "").strip().lower()
    if val in ("chat", "task"):
        return val
    return default


def _coerce_addressed_to(raw: Any, *, default: str = "unclear") -> str:
    val = str(raw or "").strip().lower()
    if val in ("bot", "others", "group", "unclear"):
        return val
    return default


def _coerce_seq_list(raw_seqs: Any) -> Optional[list[int]]:
    if not isinstance(raw_seqs, list):
        return None
    out: list[int] = []
    seen: set[int] = set()
    for item in raw_seqs:
        try:
            val = int(item)
        except (TypeError, ValueError):
            continue
        if val > 0 and val not in seen:
            seen.add(val)
            out.append(val)
    return out


def _extract_json_dict(raw_text: str) -> Optional[dict[str, Any]]:
    text = (raw_text or "").strip()
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidate = fenced.group(1) if fenced else text
    if not candidate.startswith("{"):
        brace = re.search(r"\{.*\}", candidate, re.S)
        if brace:
            candidate = brace.group(0)
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _parse_judge_json(raw_text: str) -> tuple[int, str, str, Optional[list[int]], str, str]:
    """Extract ``(score, reason, reply_hint, relevant_seqs, intent, addressed_to)`` defensively."""
    text = (raw_text or "").strip()
    if not text:
        return 0, "empty judge response", "", None, "chat", "unclear"
    data = _extract_json_dict(text)
    if data is None:
        m = re.search(r'"score"\s*:\s*(\d+)', text)
        score = int(m.group(1)) if m else 0
        seqs: Optional[list[int]] = None
        m_seq = re.search(r'"relevant_seqs"\s*:\s*\[([^\]]*)\]', text)
        if m_seq:
            seqs = [int(x) for x in re.findall(r"\d+", m_seq.group(1))]
        m_int = re.search(r'"intent"\s*:\s*"(chat|task)"', text, re.I)
        intent = _coerce_intent(m_int.group(1) if m_int else None, default="chat")
        m_addr = re.search(r'"addressed_to"\s*:\s*"(bot|others|group|unclear)"', text, re.I)
        addressed_to = _coerce_addressed_to(m_addr.group(1) if m_addr else None, default="unclear")
        return max(0, min(100, score)), "regex-parsed", "", seqs, intent, addressed_to
    try:
        score = int(float(data.get("score", 0)))
    except (TypeError, ValueError):
        score = 0
    score = max(0, min(100, score))
    reason = str(data.get("reason", "")).strip()[:80]
    hint = str(data.get("reply_hint", "")).strip()[:120]
    relevant_seqs = _coerce_seq_list(data.get("relevant_seqs"))
    intent = _coerce_intent(data.get("intent"), default="chat")
    addressed_to = _coerce_addressed_to(data.get("addressed_to"), default="unclear")
    return score, reason, hint, relevant_seqs, intent, addressed_to


def _parse_filter_json(raw_text: str) -> tuple[Optional[str], Optional[list[int]]]:
    """Extract ``(intent, relevant_seqs)`` from classify_and_filter output."""
    text = (raw_text or "").strip()
    if not text:
        return None, None
    data = _extract_json_dict(text)
    if data is not None:
        raw_int = data.get("intent")
        intent = _coerce_intent(raw_int, default="") if raw_int is not None else None
        return (intent or None), _coerce_seq_list(data.get("relevant_seqs"))
    m_int = re.search(r'"intent"\s*:\s*"(chat|task)"', text, re.I)
    m_seq = re.search(r'"relevant_seqs"\s*:\s*\[([^\]]*)\]', text)
    intent = m_int.group(1).lower() if m_int else None
    seqs = [int(x) for x in re.findall(r"\d+", m_seq.group(1))] if m_seq else None
    return intent, seqs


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
        self._busy_until: dict[str, float] = {}
        self._pending_recheck_groups: set[str] = set()
        self._last_proactive_ts: dict[str, float] = {}
        self._recent_proactive_ts: dict[str, deque[float]] = {}
        self._debounce_tasks: dict[str, asyncio.Task] = {}
        self._runtime_overrides: dict[str, GroupProactiveOverride] = {}
        self._global_enabled_override: Optional[bool] = None
        self._global_heat_override: Optional[int] = None
        self._global_smart_filter_override: Optional[bool] = None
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

    def consume_pending_recheck(self, group_id: str) -> bool:
        """Return True (once) if Judge was skipped due to ``group_busy`` while a turn was running."""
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
        if self.is_busy(group_id, now=ts):
            with self._lock:
                self._pending_recheck_groups.add(group_id)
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

        score, reason, reply_hint, relevant_seqs, intent, addressed_to = await self._call_judge_llm(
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
            relevant_seqs=relevant_seqs,
            intent=intent,
            addressed_to=addressed_to,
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
            parts.append("【之前已聊过的前文（仅供参考语境，不要选入 relevant_seqs）】")
            parts.extend(e.format_line(include_seq=False) for e in delivered_entries[-10:])
        parts.append("【最新未回复群消息（请基于这部分打分，并从 [#seq] 中选出与当前待回复话题相关的 relevant_seqs）】")
        parts.extend(e.format_line(include_seq=True) for e in undelivered_entries)
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "\n".join(parts)},
        ]

    def _build_filter_messages(
        self,
        delivered_entries: list[WindowEntry],
        undelivered_prior: list[WindowEntry],
        current_speaker: str,
        current_text: str,
    ) -> list[dict[str, str]]:
        bot_names_str = " / ".join(self.config.bot_names or ["小诗"])
        system_prompt = _CONTEXT_FILTER_SYSTEM_PROMPT.format(bot_names=bot_names_str)
        parts: list[str] = []
        if delivered_entries:
            parts.append("【之前已聊过的前文（仅供参考语境，不要选入 relevant_seqs）】")
            parts.extend(e.format_line(include_seq=False) for e in delivered_entries[-6:])
        parts.append("【候选未读前文（请从中挑出回答当前消息真正需要的 [#seq]）】")
        parts.extend(e.format_line(include_seq=True) for e in undelivered_prior)
        parts.append(f"【当前消息】\n{current_speaker}: {current_text}")
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "\n".join(parts)},
        ]

    async def _post_judge_chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 512,
        timeout: Optional[float] = None,
    ) -> Optional[str]:
        jm = self.config.judge_model
        api_key = jm.resolve_api_key()
        if not api_key:
            logger.warning(
                "ProactiveJudge: API key missing (env=%s); skipping judge call",
                jm.api_key_env,
            )
            return None
        url = f"{jm.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            **jm.extra_headers,
        }
        payload = {
            "model": jm.model,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": max_tokens,
            "stream": False,
        }
        eff_timeout = jm.timeout if timeout is None else float(timeout)
        own_client = self._http_client is None
        client = self._http_client or httpx.AsyncClient(timeout=eff_timeout)
        try:
            resp = await client.post(url, headers=headers, json=payload, timeout=eff_timeout)
            resp.raise_for_status()
            data = resp.json()
            msg = data.get("choices", [{}])[0].get("message", {})
            return str(msg.get("content") or "")
        finally:
            if own_client:
                await client.aclose()

    async def _call_judge_llm(
        self,
        delivered_entries: list[WindowEntry],
        undelivered_entries: list[WindowEntry],
    ) -> tuple[int, str, str, Optional[list[int]], str, str]:
        try:
            content = await self._post_judge_chat(
                self._build_judge_messages(delivered_entries, undelivered_entries),
                max_tokens=512,
            )
            if content is None:
                return 0, "missing_api_key", "", None, "chat", "unclear"
            return _parse_judge_json(content)
        except Exception as exc:
            logger.warning("ProactiveJudge LLM request failed (%s): %s", self.config.judge_model.model, exc)
            return 0, f"judge_error: {type(exc).__name__}", "", None, "chat", "unclear"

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

    async def classify_intent(
        self,
        current_speaker: str,
        current_text: str,
        *,
        timeout: float = 8.0,
        default: str = "task",
    ) -> str:
        """Fast lightweight classification (``chat`` vs ``task``) designed to run in parallel
        with the main agent on @-mention turns that have no unread prior messages."""
        bot_names_str = " / ".join(self.config.bot_names or ["小诗"])
        messages = [
            {"role": "system", "content": _INTENT_ONLY_SYSTEM_PROMPT.format(bot_names=bot_names_str)},
            {"role": "user", "content": f"{current_speaker}: {current_text}"},
        ]
        try:
            content = await self._post_judge_chat(messages, max_tokens=192, timeout=timeout)
            if content is None:
                return default
            intent, _ = _parse_filter_json(content)
            return intent if intent in ("chat", "task") else default
        except Exception as exc:
            logger.debug("classify_intent failed (%s); falling back to %s", exc, default)
            return default

    async def classify_and_filter(
        self,
        group_id: str,
        delivered_entries: list[WindowEntry],
        undelivered_prior: list[WindowEntry],
        current_speaker: str,
        current_text: str,
        *,
        timeout: float = 8.0,
        now: Optional[float] = None,
    ) -> tuple[str, list[int]]:
        """Classify ``intent`` (``chat`` vs ``task``) AND select relevant ``seq`` IDs in one call."""
        if not undelivered_prior:
            intent = await self.classify_intent(current_speaker, current_text, timeout=timeout, default="task")
            return intent, []
        valid_seqs = {e.seq for e in undelivered_prior}
        try:
            content = await self._post_judge_chat(
                self._build_filter_messages(delivered_entries, undelivered_prior, current_speaker, current_text),
                max_tokens=384,
                timeout=timeout,
            )
            if content is None:
                return "task", self._fallback_recent_seqs(undelivered_prior, now=now)
            intent, parsed_seqs = _parse_filter_json(content)
            eff_intent = intent if intent in ("chat", "task") else "task"
            if parsed_seqs is None:
                logger.warning("Smart context filter returned unparseable output for group %s; using recent fallback", group_id)
                return eff_intent, self._fallback_recent_seqs(undelivered_prior, now=now)
            return eff_intent, [s for s in parsed_seqs if s in valid_seqs]
        except Exception as exc:
            logger.warning("Smart context filter failed for group %s (%s); using recent fallback", group_id, exc)
            return "task", self._fallback_recent_seqs(undelivered_prior, now=now)

    async def filter_relevant_context(
        self,
        group_id: str,
        delivered_entries: list[WindowEntry],
        undelivered_prior: list[WindowEntry],
        current_speaker: str,
        current_text: str,
        *,
        timeout: float = 8.0,
        now: Optional[float] = None,
    ) -> list[int]:
        """Backward-compatible wrapper returning only ``relevant_seqs``."""
        _, seqs = await self.classify_and_filter(
            group_id, delivered_entries, undelivered_prior, current_speaker, current_text,
            timeout=timeout, now=now,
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
