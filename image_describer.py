"""Lightweight vision captioner for QQ group inbound image preprocessing.

When an image arrives in a QQ group (mentioned or not), the adapter caches the
original file locally and calls :class:`ImageDescriber` to produce a compact,
factual Chinese caption. That caption is stored in the group sliding window so
the text-only Judge LLM can read it directly and decide whether the image is
relevant to the current conversation — without modifying Judge prompts or
passing raw images to the Judge.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import httpx

logger = logging.getLogger(__name__)

_CAPTION_PROMPT = (
    "请用1到2句简短客观的中文描述这张图片的核心内容"
    "（主体、关键可见文字、游戏装备/技能名或数值、代码/报错信息等），"
    "不超过100字，直接输出描述，不要客套或猜测。"
)

_MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB safety cap


def _load_yaml_safe(path: Path) -> dict[str, Any]:
    if not path or not path.exists():
        return {}
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except Exception:
        pass
    try:
        from ruamel.yaml import YAML  # type: ignore

        data = YAML(typ="safe").load(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _match_provider_key_env(base_url: str, hermes_cfg: dict[str, Any]) -> tuple[str, dict[str, str]]:
    """Find matching ``key_env`` and optional default headers for *base_url* in ``custom_providers``."""
    norm = base_url.strip().rstrip("/").lower()
    if not norm:
        return "", {}
    providers = hermes_cfg.get("custom_providers")
    if isinstance(providers, list):
        for p in providers:
            if not isinstance(p, dict):
                continue
            p_url = str(p.get("base_url") or "").strip().rstrip("/").lower()
            if p_url and p_url == norm:
                key_env = str(p.get("key_env") or "").strip()
                hdrs = p.get("default_headers")
                extra_headers = (
                    {str(k): str(v) for k, v in hdrs.items()}
                    if isinstance(hdrs, dict)
                    else {}
                )
                return key_env, extra_headers
    return "", {}


@dataclass
class VisionModelConfig:
    enabled: bool = True
    base_url: str = ""
    api_key_env: str = ""
    api_key: str = ""
    model: str = ""
    timeout: float = 15.0
    max_tokens: int = 200
    extra_headers: dict[str, str] = field(default_factory=dict)

    def resolve_api_key(self) -> str:
        if self.api_key and self.api_key.strip():
            return self.api_key.strip()
        if self.api_key_env:
            return (os.getenv(self.api_key_env) or "").strip()
        return ""

    @property
    def is_configured(self) -> bool:
        return bool(self.enabled and self.base_url and self.model and self.resolve_api_key())

    @classmethod
    def resolve(
        cls,
        explicit_raw: Any = None,
        *,
        hermes_config_path: Optional[Path] = None,
        fallback_base_url: str = "",
        fallback_api_key_env: str = "",
        fallback_api_key: str = "",
        fallback_headers: Optional[dict[str, str]] = None,
    ) -> "VisionModelConfig":
        """Resolve vision captioner settings.

        Priority:
        1. Explicit ``platforms.qqbot.extra.proactive.vision_model`` dict.
        2. ``auxiliary.vision`` from ``~/.hermes/config.yaml`` (matching its
           ``base_url`` against ``custom_providers`` for ``key_env``).
        """
        raw = explicit_raw if isinstance(explicit_raw, dict) else {}
        if raw.get("enabled") is False:
            return cls(enabled=False)

        hermes_cfg = _load_yaml_safe(hermes_config_path) if hermes_config_path else {}
        aux_vision = (
            (hermes_cfg.get("auxiliary") or {}).get("vision")
            if isinstance(hermes_cfg.get("auxiliary"), dict)
            else None
        )
        aux = aux_vision if isinstance(aux_vision, dict) else {}

        base_url = str(raw.get("base_url") or aux.get("base_url") or "").strip().rstrip("/")
        model = str(raw.get("model") or aux.get("model") or "").strip()
        api_key = str(raw.get("api_key") or aux.get("api_key") or "").strip()
        api_key_env = str(raw.get("api_key_env") or aux.get("api_key_env") or "").strip()
        headers: dict[str, str] = {}

        if base_url and not api_key and not api_key_env:
            matched_env, matched_hdrs = _match_provider_key_env(base_url, hermes_cfg)
            if matched_env:
                api_key_env = matched_env
            headers.update(matched_hdrs)

        if base_url and fallback_base_url and base_url.lower() == fallback_base_url.strip().rstrip("/").lower():
            if not api_key and not api_key_env:
                api_key = fallback_api_key
                api_key_env = fallback_api_key_env
            if fallback_headers:
                for k, v in fallback_headers.items():
                    headers.setdefault(str(k), str(v))

        raw_hdrs = raw.get("extra_headers")
        if isinstance(raw_hdrs, dict):
            for k, v in raw_hdrs.items():
                headers[str(k)] = str(v)

        if base_url and "opencode.ai" in base_url.lower():
            headers.setdefault("x-opencode-session", "hermes-qq-vision")

        try:
            timeout = max(3.0, float(raw.get("timeout", 15.0)))
        except (TypeError, ValueError):
            timeout = 15.0
        try:
            max_tokens = max(64, int(raw.get("max_tokens", 200)))
        except (TypeError, ValueError):
            max_tokens = 200

        return cls(
            enabled=bool(raw.get("enabled", True)),
            base_url=base_url,
            api_key_env=api_key_env,
            api_key=api_key,
            model=model,
            timeout=timeout,
            max_tokens=max_tokens,
            extra_headers=headers,
        )


def _clean_caption(text: str, *, max_chars: int = 160) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    cleaned = cleaned.strip('"\'“”')
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 1].rstrip() + "…"
    return cleaned


class ImageDescriber:
    """Async OpenAI-compatible vision captioner with bounded concurrency."""

    def __init__(
        self,
        config: VisionModelConfig,
        *,
        http_client: Optional[httpx.AsyncClient] = None,
        max_concurrency: int = 3,
    ) -> None:
        self.config = config
        self._http_client = http_client
        self._sem = asyncio.Semaphore(max(1, int(max_concurrency)))

    @property
    def enabled(self) -> bool:
        return self.config.is_configured

    async def describe(
        self,
        image_path: str,
        media_type: str = "image/jpeg",
    ) -> Optional[str]:
        """Generate a concise Chinese caption for *image_path*, or None on skip/failure."""
        if not self.config.is_configured:
            return None
        path = Path(image_path)
        if not path.is_file():
            return None
        try:
            size = path.stat().st_size
            if size <= 0 or size > _MAX_IMAGE_BYTES:
                logger.debug("ImageDescriber: skipping %s (size=%d)", path.name, size)
                return None
            raw_bytes = await asyncio.to_thread(path.read_bytes)
        except OSError as exc:
            logger.debug("ImageDescriber: failed to read %s: %s", path, exc)
            return None

        mime = (media_type or "image/jpeg").split(";")[0].strip().lower()
        if not mime.startswith("image/"):
            mime = "image/jpeg"
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        data_uri = f"data:{mime};base64,{b64}"

        api_key = self.config.resolve_api_key()
        url = f"{self.config.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            **self.config.extra_headers,
        }
        payload = {
            "model": self.config.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": _CAPTION_PROMPT},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                }
            ],
            "temperature": 0.1,
            "max_tokens": self.config.max_tokens,
            "stream": False,
        }

        async with self._sem:
            own_client = self._http_client is None
            client = self._http_client or httpx.AsyncClient(timeout=self.config.timeout)
            try:
                resp = await client.post(url, headers=headers, json=payload, timeout=self.config.timeout)
                resp.raise_for_status()
                data = resp.json()
                msg = (data.get("choices") or [{}])[0].get("message") or {}
                content = msg.get("content")
                if isinstance(content, list):
                    text_parts = [
                        str(p.get("text") or "")
                        for p in content
                        if isinstance(p, dict) and p.get("type") == "text"
                    ]
                    content = " ".join(text_parts)
                caption = _clean_caption(str(content or ""))
                return caption or None
            except Exception as exc:
                logger.warning(
                    "ImageDescriber: vision request failed (model=%s): %s",
                    self.config.model, exc,
                )
                return None
            finally:
                if own_client:
                    await client.aclose()
