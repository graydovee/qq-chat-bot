"""Anti-duplication sliding window buffer for QQ group chats.

Each group maintains:
- A bounded deque of recent messages (pruned by ``ttl_seconds`` and ``max_messages``).
- A monotonically increasing sequence number ``seq`` per message.
- A high-water mark ``last_delivered_seq`` recording the newest ``seq`` already
  delivered to the Hermes main agent.

Key invariant:
- ``get_judge_view(group_id)`` returns the full active window (both previously
  delivered context and new undelivered messages, including bot replies) so the
  lightweight Judge LLM has accurate conversational context.
- ``consume_for_main(group_id, exclude_msg_id=...)`` returns ONLY undelivered
  user messages (``seq > last_delivered_seq``) and immediately advances
  ``last_delivered_seq`` to the current max ``seq``. Messages already delivered
  to the main agent are NEVER repeated in subsequent turns.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)


@dataclass
class WindowEntry:
    seq: int
    ts: float
    sender_id: str
    role: str  # "user" | "bot"
    content: str
    msg_id: str = ""
    attachments_summary: str = ""
    sender_name: str = ""
    attachments: list[dict[str, Any]] = field(default_factory=list)
    cached_images: list[dict[str, str]] = field(default_factory=list)

    def format_line(
        self,
        *,
        include_seq: bool = False,
        media_labels: Optional[list[str]] = None,
    ) -> str:
        ts_str = datetime.fromtimestamp(self.ts).strftime("%H:%M")
        if self.role == "bot":
            who = "小诗"
        elif self.sender_name:
            who = self.sender_name
        else:
            who = f"群友({self.sender_id[-6:]})"
        parts: list[str] = []
        body = self.content.strip()
        if body:
            parts.append(body)
        if media_labels is not None:
            parts.extend(lbl for lbl in media_labels if lbl)
        elif self.cached_images:
            for img in self.cached_images:
                cap = str(img.get("caption") or "").strip()
                parts.append(f"[图片: {cap}]" if cap else "[图片]")
        elif self.attachments_summary:
            parts.append(self.attachments_summary.strip())
        rendered = " ".join(parts).strip()
        prefix = f"[#{self.seq} {ts_str}]" if include_seq else f"[{ts_str}]"
        return f"{prefix} {who}: {rendered}"


@dataclass
class _GroupState:
    next_seq: int = 1
    last_delivered_seq: int = 0
    delivered_seqs: set[int] = field(default_factory=set)
    last_active_ts: float = 0.0
    entries: deque[WindowEntry] = field(default_factory=deque)


class GroupWindowStore:
    """Thread-safe per-group sliding window with high-water-mark deduplication."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        max_messages: int = 20,
        ttl_seconds: int = 1800,
        persist_path: Optional[Path] = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.max_messages = max(1, int(max_messages))
        self.ttl_seconds = max(0, int(ttl_seconds))
        self.persist_path = persist_path
        self._lock = threading.RLock()
        self._groups: dict[str, _GroupState] = {}
        if self.persist_path is not None:
            self._load()

    def _prune(self, state: _GroupState, now: float) -> None:
        if self.ttl_seconds > 0:
            cutoff = now - self.ttl_seconds
            while state.entries and state.entries[0].ts < cutoff:
                evicted = state.entries.popleft()
                state.delivered_seqs.discard(evicted.seq)
        while len(state.entries) > self.max_messages:
            evicted = state.entries.popleft()
            state.delivered_seqs.discard(evicted.seq)

    def record_message(
        self,
        group_id: str,
        sender_id: str,
        content: str,
        *,
        msg_id: str = "",
        role: str = "user",
        ts: Optional[float] = None,
        attachments_summary: str = "",
        sender_name: str = "",
        attachments: Optional[list[dict[str, Any]]] = None,
        cached_images: Optional[list[dict[str, str]]] = None,
    ) -> Optional[WindowEntry]:
        """Append a message to the group's sliding window.

        Deduplicates by non-empty ``msg_id`` within the active window.
        """
        if not self.enabled or not group_id:
            return None
        clean_content = (content or "").strip()
        clean_att = (attachments_summary or "").strip()
        clean_atts = [dict(a) for a in (attachments or []) if isinstance(a, dict)]
        clean_imgs = [dict(im) for im in (cached_images or []) if isinstance(im, dict)]
        if not clean_content and not clean_att and not clean_atts and not clean_imgs:
            return None

        now = time.time() if ts is None else float(ts)
        with self._lock:
            state = self._groups.setdefault(group_id, _GroupState())
            self._prune(state, now)
            if msg_id:
                for existing in state.entries:
                    if existing.msg_id == msg_id:
                        return existing
            entry = WindowEntry(
                seq=state.next_seq,
                ts=now,
                sender_id=str(sender_id or ""),
                role="bot" if role == "bot" else "user",
                content=clean_content,
                msg_id=str(msg_id or ""),
                attachments_summary=clean_att,
                sender_name=str(sender_name or "").strip(),
                attachments=clean_atts,
                cached_images=clean_imgs,
            )
            state.next_seq += 1
            state.last_active_ts = max(state.last_active_ts, now)
            state.entries.append(entry)
            if entry.role == "bot":
                state.delivered_seqs.add(entry.seq)
            self._prune(state, now)
            self._save_locked()
            return entry

    def update_entry_images(
        self,
        group_id: str,
        msg_id: str,
        cached_images: list[dict[str, str]],
    ) -> bool:
        """Attach preprocessed ``cached_images`` (path + media_type + caption) to an existing entry."""
        if not self.enabled or not group_id or not msg_id:
            return False
        with self._lock:
            state = self._groups.get(group_id)
            if not state:
                return False
            for entry in reversed(state.entries):
                if entry.msg_id == msg_id:
                    entry.cached_images = [dict(im) for im in cached_images if isinstance(im, dict)]
                    self._save_locked()
                    return True
            return False

    def get_entry_by_msg_id(self, group_id: str, msg_id: str) -> Optional[WindowEntry]:
        """Look up an active window entry by ``msg_id``."""
        if not self.enabled or not group_id or not msg_id:
            return None
        with self._lock:
            state = self._groups.get(group_id)
            if not state:
                return None
            for entry in reversed(state.entries):
                if entry.msg_id == msg_id:
                    return entry
            return None

    def get_judge_view(
        self, group_id: str, *, now: Optional[float] = None
    ) -> tuple[list[WindowEntry], list[WindowEntry]]:
        """Return ``(previously_delivered, undelivered)`` entries for the Judge LLM."""
        if not self.enabled or not group_id:
            return [], []
        ts_now = time.time() if now is None else float(now)
        with self._lock:
            state = self._groups.get(group_id)
            if not state:
                return [], []
            self._prune(state, ts_now)
            delivered = [e for e in state.entries if e.seq in state.delivered_seqs]
            undelivered = [e for e in state.entries if e.seq not in state.delivered_seqs]
            return delivered, undelivered

    def peek_undelivered_prior(
        self,
        group_id: str,
        *,
        exclude_msg_id: str = "",
        now: Optional[float] = None,
    ) -> list[WindowEntry]:
        """Read-only view of undelivered user messages prior to *exclude_msg_id*."""
        if not self.enabled or not group_id:
            return []
        ts_now = time.time() if now is None else float(now)
        with self._lock:
            state = self._groups.get(group_id)
            if not state:
                return []
            self._prune(state, ts_now)
            return [
                e
                for e in state.entries
                if e.seq not in state.delivered_seqs
                and e.role == "user"
                and (not exclude_msg_id or e.msg_id != exclude_msg_id)
            ]

    def peek_recent(
        self, group_id: str, *, limit: Optional[int] = None, now: Optional[float] = None
    ) -> list[WindowEntry]:
        """Read-only view of the active window (does NOT advance cursor)."""
        if not self.enabled or not group_id:
            return []
        ts_now = time.time() if now is None else float(now)
        with self._lock:
            state = self._groups.get(group_id)
            if not state:
                return []
            self._prune(state, ts_now)
            items = list(state.entries)
            if limit is not None and limit > 0:
                items = items[-limit:]
            return items

    def consume_for_main(
        self,
        group_id: str,
        *,
        exclude_msg_id: str = "",
        selected_seqs: Optional[Iterable[int]] = None,
        now: Optional[float] = None,
    ) -> list[WindowEntry]:
        """Return undelivered user messages and mark ONLY delivered entries in ``delivered_seqs``.

        - When ``selected_seqs is None``: returns all undelivered user messages (excluding
          ``exclude_msg_id``) and marks them (plus ``exclude_msg_id``) as delivered.
        - When ``selected_seqs`` is provided (e.g. from the smart context filter): returns
          ONLY undelivered user messages whose ``seq`` is in ``selected_seqs`` and marks ONLY
          those selected entries (plus ``exclude_msg_id``) as delivered. Unselected messages
          stay undelivered so a later related turn can still pick them up.
        - Guaranteed anti-duplication: any ``seq`` already in ``delivered_seqs`` is never
          returned again.
        """
        if not self.enabled or not group_id:
            return []
        ts_now = time.time() if now is None else float(now)
        sel_set: Optional[set[int]] = None if selected_seqs is None else {int(s) for s in selected_seqs}
        with self._lock:
            state = self._groups.get(group_id)
            if not state:
                return []
            self._prune(state, ts_now)
            changed = False
            chosen: list[WindowEntry] = []
            for e in state.entries:
                if exclude_msg_id and e.msg_id == exclude_msg_id:
                    if e.seq not in state.delivered_seqs:
                        state.delivered_seqs.add(e.seq)
                        changed = True
                    continue
                if e.seq in state.delivered_seqs or e.role != "user":
                    continue
                if sel_set is None or e.seq in sel_set:
                    chosen.append(e)
                    state.delivered_seqs.add(e.seq)
                    changed = True
            if state.delivered_seqs:
                new_hwm = max(state.last_delivered_seq, max(state.delivered_seqs))
                if new_hwm != state.last_delivered_seq:
                    state.last_delivered_seq = new_hwm
                    changed = True
            if changed:
                self._save_locked()
            return chosen

    def mark_delivered(self, group_id: str, *, up_to_seq: Optional[int] = None) -> None:
        """Mark entries up to ``up_to_seq`` (or all current entries) as delivered."""
        if not group_id:
            return
        with self._lock:
            state = self._groups.get(group_id)
            if not state:
                return
            target = (state.next_seq - 1) if up_to_seq is None else int(up_to_seq)
            changed = False
            for e in state.entries:
                if e.seq <= target and e.seq not in state.delivered_seqs:
                    state.delivered_seqs.add(e.seq)
                    changed = True
            if target > state.last_delivered_seq:
                state.last_delivered_seq = target
                changed = True
            if changed:
                self._save_locked()

    @staticmethod
    def format_context_block(
        entries: list[WindowEntry],
        *,
        media_labels_by_seq: Optional[dict[int, list[str]]] = None,
    ) -> str:
        if not entries:
            return ""
        labels_map = media_labels_by_seq or {}
        lines = [e.format_line(media_labels=labels_map.get(e.seq)) for e in entries]
        return "[近期群聊]\n" + "\n".join(lines)

    def clear(self, group_id: str) -> None:
        with self._lock:
            state = self._groups.get(group_id)
            if not state:
                return
            state.entries.clear()
            state.delivered_seqs.clear()
            state.last_delivered_seq = state.next_seq - 1
            self._save_locked()

    def status(self, group_id: str, *, now: Optional[float] = None) -> dict[str, Any]:
        ts_now = time.time() if now is None else float(now)
        with self._lock:
            state = self._groups.get(group_id)
            if not state:
                return {
                    "enabled": self.enabled,
                    "max_messages": self.max_messages,
                    "ttl_seconds": self.ttl_seconds,
                    "buffered": 0,
                    "undelivered": 0,
                    "last_delivered_seq": 0,
                }
            self._prune(state, ts_now)
            undeliv = sum(1 for e in state.entries if e.seq not in state.delivered_seqs and e.role == "user")
            return {
                "enabled": self.enabled,
                "max_messages": self.max_messages,
                "ttl_seconds": self.ttl_seconds,
                "buffered": len(state.entries),
                "undelivered": undeliv,
                "last_delivered_seq": state.last_delivered_seq,
                "last_active_ts": state.last_active_ts,
            }

    def list_groups(self) -> list[dict[str, Any]]:
        now = time.time()
        with self._lock:
            out = []
            for gid, state in sorted(self._groups.items()):
                self._prune(state, now)
                out.append({
                    "group_id": gid,
                    "buffered": len(state.entries),
                    "last_delivered_seq": state.last_delivered_seq,
                    "last_active_ts": state.last_active_ts,
                })
            return out

    # ── Persistence ──

    def _load(self) -> None:
        if not self.persist_path or not self.persist_path.exists():
            return
        try:
            raw = json.loads(self.persist_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            logger.warning("Failed to load group window state from %s", self.persist_path, exc_info=True)
            return
        if not isinstance(raw, dict):
            return
        now = time.time()
        for gid, gdata in raw.get("groups", {}).items():
            if not isinstance(gdata, dict):
                continue
            entries = deque()
            for item in gdata.get("entries", []):
                if not isinstance(item, dict):
                    continue
                try:
                    raw_atts = item.get("attachments")
                    atts = [dict(a) for a in raw_atts if isinstance(a, dict)] if isinstance(raw_atts, list) else []
                    raw_imgs = item.get("cached_images")
                    imgs = [dict(im) for im in raw_imgs if isinstance(im, dict)] if isinstance(raw_imgs, list) else []
                    entries.append(WindowEntry(
                        seq=int(item["seq"]),
                        ts=float(item["ts"]),
                        sender_id=str(item.get("sender_id", "")),
                        role=str(item.get("role", "user")),
                        content=str(item.get("content", "")),
                        msg_id=str(item.get("msg_id", "")),
                        attachments_summary=str(item.get("attachments_summary", "")),
                        sender_name=str(item.get("sender_name", "")),
                        attachments=atts,
                        cached_images=imgs,
                    ))
                except (KeyError, TypeError, ValueError):
                    continue
            last_hwm = max(0, int(gdata.get("last_delivered_seq", 0)))
            raw_deliv = gdata.get("delivered_seqs")
            if isinstance(raw_deliv, list):
                delivered_seqs = {int(s) for s in raw_deliv}
            else:
                # Backward-compatible migration from legacy last_delivered_seq watermark
                delivered_seqs = {e.seq for e in entries if e.seq <= last_hwm or e.role == "bot"}
            state = _GroupState(
                next_seq=max(1, int(gdata.get("next_seq", 1))),
                last_delivered_seq=last_hwm,
                delivered_seqs=delivered_seqs,
                last_active_ts=float(gdata.get("last_active_ts", 0.0)),
                entries=entries,
            )
            self._prune(state, now)
            self._groups[str(gid)] = state

    def _save_locked(self) -> None:
        if not self.persist_path:
            return
        payload = {
            "groups": {
                gid: {
                    "next_seq": state.next_seq,
                    "last_delivered_seq": state.last_delivered_seq,
                    "delivered_seqs": sorted(state.delivered_seqs),
                    "last_active_ts": state.last_active_ts,
                    "entries": [asdict(e) for e in state.entries],
                }
                for gid, state in self._groups.items()
            }
        }
        try:
            self.persist_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=str(self.persist_path.parent), suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(payload, fh, ensure_ascii=False)
                os.replace(tmp, self.persist_path)
            except Exception:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
        except OSError:
            logger.warning("Failed to persist group window state to %s", self.persist_path, exc_info=True)
