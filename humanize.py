"""Human-like casual chat delivery helpers for qq-chat-bot.

Only applied when a QQ group turn is classified as ``intent == "chat"``:
- Splits short conversational replies into 1..max_parts natural bubbles.
- Automatically preserves structured responses (code blocks, lists, URLs,
  or long detailed answers) as a single unsplit message.
- Computes natural typing cadence delays between consecutive bubbles.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_CODE_FENCE_RE = re.compile(r"```")
_URL_RE = re.compile(r"https?://", re.I)
_LIST_LINE_RE = re.compile(r"^\s*(?:[-*·•]|\d+[.)、])\s+", re.M)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?\uFF5E~])\s*")


@dataclass
class HumanizeConfig:
    enabled: bool = True
    split_chat_messages: bool = True
    max_split_parts: int = 3
    max_split_total_chars: int = 260
    typing_delay_min: float = 0.6
    typing_delay_max: float = 1.6

    @classmethod
    def from_dict(cls, raw: Any) -> "HumanizeConfig":
        if not isinstance(raw, dict):
            return cls()
        dmin = max(0.0, float(raw.get("typing_delay_min", 0.6)))
        dmax = max(dmin, float(raw.get("typing_delay_max", 1.6)))
        return cls(
            enabled=bool(raw.get("enabled", True)),
            split_chat_messages=bool(raw.get("split_chat_messages", True)),
            max_split_parts=max(1, min(5, int(raw.get("max_split_parts", 3)))),
            max_split_total_chars=max(60, int(raw.get("max_split_total_chars", 260))),
            typing_delay_min=dmin,
            typing_delay_max=dmax,
        )


def _is_structured_text(text: str, max_total_chars: int) -> bool:
    if len(text) > max_total_chars:
        return True
    if _CODE_FENCE_RE.search(text):
        return True
    if _URL_RE.search(text):
        return True
    if _LIST_LINE_RE.search(text):
        return True
    return False


def split_chat_reply(
    text: str,
    *,
    max_parts: int = 3,
    max_total_chars: int = 260,
    min_part_chars: int = 4,
) -> list[str]:
    """Gently split a casual chat reply into ``1..max_parts`` natural short messages.

    Returns ``[text.strip()]`` unchanged if the reply looks structured (code blocks,
    lists, URLs) or exceeds ``max_total_chars``.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if max_parts <= 1 or _is_structured_text(cleaned, max_total_chars):
        return [cleaned]

    # 1. Prefer explicit line breaks / paragraphs first
    raw_lines = [ln.strip() for ln in re.split(r"\n+", cleaned) if ln.strip()]
    pieces: list[str] = []
    if len(raw_lines) > 1:
        pieces = raw_lines
    else:
        # 2. Single paragraph: only split on sentence punctuation when moderately long
        if len(cleaned) <= 28:
            return [cleaned]
        pieces = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]

    if len(pieces) <= 1:
        return [cleaned]

    # 3. Merge tiny fragments (< min_part_chars) into an adjacent piece
    merged: list[str] = []
    for seg in pieces:
        if merged and len(seg) < min_part_chars:
            merged[-1] = f"{merged[-1]}{seg}"
        elif merged and len(merged[-1]) < min_part_chars:
            merged[-1] = f"{merged[-1]} {seg}" if merged[-1][-1].isascii() and seg[0].isascii() else f"{merged[-1]}{seg}"
        else:
            merged.append(seg)

    # 4. Cap at max_parts by folding tail into the last bubble
    if len(merged) > max_parts:
        head = merged[: max_parts - 1]
        tail = "\n".join(merged[max_parts - 1 :])
        merged = head + [tail]

    return merged or [cleaned]


def compute_typing_delay(
    next_chunk: str,
    *,
    min_s: float = 0.6,
    max_s: float = 1.6,
) -> float:
    """Compute a human-like typing pause (seconds) proportional to *next_chunk* length."""
    if max_s <= 0:
        return 0.0
    chars = len((next_chunk or "").strip())
    # Roughly ~15 Chinese/mixed chars per second, bounded to [min_s, max_s]
    raw = chars / 15.0
    return round(max(min_s, min(max_s, raw)), 2)
