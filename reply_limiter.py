"""Passive reply limiter with automatic fallback to proactive QQ messaging.

Tencent QQ Bot API v2 rules:
- Passive replies (with ``msg_id``) are valid within 60 minutes of the inbound
  message and capped at 5 replies per ``msg_id`` (up to 50 when the bot
  developer is group owner/admin).
- Proactive group messages (without ``msg_id``) allow up to 20 QPM and 1,000/day
  per group (60 QPM per verified bot).

``ReplyLimiter`` tracks passive reply counts/TTLs per ``msg_id`` and returns
``None`` once a passive reply window expires or hits its cap, letting the caller
seamlessly fall back to a proactive send. It also enforces a per-group proactive
QPM guard so runaway loops cannot trip QQ's rate limit.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional


@dataclass
class _MsgRecord:
    first_seen_ts: float
    count: int = 0


class ReplyLimiter:
    """Tracks passive reply eligibility and proactive per-group QPM safety."""

    def __init__(
        self,
        *,
        passive_ttl_seconds: int = 3540,  # 59 min safety margin under QQ's 60 min cap
        passive_max_replies: int = 5,
        proactive_qpm_per_group: int = 18,  # safety margin under QQ's 20/min cap
        max_tracked_ids: int = 2000,
    ) -> None:
        self.passive_ttl_seconds = max(1, int(passive_ttl_seconds))
        self.passive_max_replies = max(1, int(passive_max_replies))
        self.proactive_qpm_per_group = max(1, int(proactive_qpm_per_group))
        self.max_tracked_ids = max(100, int(max_tracked_ids))
        self._lock = threading.RLock()
        self._records: dict[str, _MsgRecord] = {}
        self._order: deque[str] = deque()
        self._proactive_ts: dict[str, deque[float]] = {}

    def note_inbound(self, msg_id: str, *, now: Optional[float] = None) -> None:
        """Record when an inbound ``msg_id`` was first observed."""
        if not msg_id:
            return
        ts = time.time() if now is None else float(now)
        with self._lock:
            if msg_id not in self._records:
                self._records[msg_id] = _MsgRecord(first_seen_ts=ts, count=0)
                self._order.append(msg_id)
                while len(self._order) > self.max_tracked_ids:
                    old = self._order.popleft()
                    self._records.pop(old, None)

    def resolve_reply_to(
        self, msg_id: Optional[str], *, now: Optional[float] = None
    ) -> tuple[Optional[str], Optional[str]]:
        """Return ``(effective_reply_to, fallback_reason)``.

        - If ``msg_id`` is eligible for passive reply, increments its count and
          returns ``(msg_id, None)``.
        - If ``msg_id`` is None/empty, returns ``(None, None)`` (already proactive).
        - If expired or over ``passive_max_replies``, returns ``(None, reason)``
          so the sender omits ``msg_id`` and sends proactively.
        """
        if not msg_id:
            return None, None
        ts = time.time() if now is None else float(now)
        with self._lock:
            rec = self._records.get(msg_id)
            if rec is None:
                rec = _MsgRecord(first_seen_ts=ts, count=0)
                self._records[msg_id] = rec
                self._order.append(msg_id)
            age = ts - rec.first_seen_ts
            if age > self.passive_ttl_seconds:
                return None, f"msg_id expired ({int(age)}s > {self.passive_ttl_seconds}s)"
            if rec.count >= self.passive_max_replies:
                return None, f"passive reply limit reached ({rec.count}/{self.passive_max_replies})"
            rec.count += 1
            return msg_id, None

    def allow_proactive_send(self, target_id: str, *, now: Optional[float] = None) -> bool:
        """Per-target sliding 60s QPM check for proactive messages."""
        if not target_id:
            return False
        ts = time.time() if now is None else float(now)
        with self._lock:
            dq = self._proactive_ts.setdefault(target_id, deque())
            cutoff = ts - 60.0
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= self.proactive_qpm_per_group:
                return False
            dq.append(ts)
            return True
