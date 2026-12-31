"""QQ Bot platform adapter (Official QQ Bot API v2): WebSocket gateway for inbound
events, REST (``api.sgroup.qq.com``) for outbound messages and media uploads.

config.yaml ``platforms.qq.extra``: app_id / client_secret (or QQ_APP_ID /
QQ_CLIENT_SECRET), markdown_support, dm_policy + allow_from, group_policy +
group_allow_from (open | allowlist | disabled | pairing), and optional ``stt``
{provider, baseUrl, apiKey, model} (or QQ_STT_* env vars). Voice transcription
tries QQ's free ``asr_refer_text`` first, then the configured STT provider.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import mimetypes
import os
import re
import time
import uuid
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, UTC
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal, Optional
from urllib.parse import urlparse

try:
    from pm import install_hint
except ImportError:
    def install_hint(extra: str = "") -> str:  # type: ignore[misc]
        return f"pip install {extra}".strip()

try:
    import aiohttp
    AIOHTTP_AVAILABLE = True
except ImportError:
    AIOHTTP_AVAILABLE = False
    aiohttp = None  # type: ignore[assignment]

try:
    import httpx
    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False
    httpx = None  # type: ignore[assignment]

try:
    from hermes_sdk.platform import (
        ApprovalCard,
        Attachment,
        ChatInfo,
        ClarifyCard,
        Inbound,
        Media,
        Outbound,
        PlatformSettings,
        Receipt,
    )
    HERMES_SDK_AVAILABLE = True
except ImportError:
    HERMES_SDK_AVAILABLE = False

    @dataclass(frozen=True)
    class Attachment:  # type: ignore[no-redef]
        path: str
        mime_type: str
        text_inlined: Optional[bool] = None

    @dataclass(frozen=True)
    class Inbound:  # type: ignore[no-redef]
        chat_id: str
        user_id: str
        text: str
        message_id: Optional[str] = None
        thread_id: Optional[str] = None
        chat_type: str = "dm"
        chat_name: Optional[str] = None
        user_name: Optional[str] = None
        is_bot: bool = False
        reply_to: Optional[str] = None
        media: tuple[Attachment, ...] = ()
        kind: str = "text"
        user_id_alt: Optional[str] = None
        allow_gateway_control: Optional[bool] = None
        reply_expected: Optional[bool] = None
        channel_prompt: Optional[str] = None
        reply_to_text: Optional[str] = None
        reply_to_author_id: Optional[str] = None
        is_own_message: bool = False
        acl_chat_id: Optional[str] = None

    @dataclass(frozen=True)
    class Media:  # type: ignore[no-redef]
        kind: str
        source: str
        filename: Optional[str] = None
        is_voice: bool = False

    @dataclass(frozen=True)
    class ApprovalCard:  # type: ignore[no-redef]
        session_key: str
        request_id: Optional[str]
        actions: tuple[tuple[str, str, str], ...]

    @dataclass(frozen=True)
    class ClarifyCard:  # type: ignore[no-redef]
        session_key: str
        clarify_id: str
        choices: tuple[str, ...]
        multi_select: bool

    @dataclass(frozen=True)
    class Outbound:  # type: ignore[no-redef]
        chat_id: str
        text: str
        reply_to: Optional[str] = None
        thread_id: Optional[str] = None
        payload: Any = None
        metadata: Optional[dict[str, Any]] = None
        origin: Optional[str] = None
        interim: bool = False
        plain_text: bool = False
        origin_session_id: Optional[str] = None
        delegated: bool = False

    @dataclass(frozen=True)
    class Receipt:  # type: ignore[no-redef]
        success: bool
        message_id: Optional[str] = None
        error: Optional[str] = None
        retry_after: Optional[float] = None
        delivered_ids: tuple[str, ...] = ()
        final: bool = True
        uncertain: bool = False
        never_sent: bool = False
        link_fallback: bool = False
        delivered_text: Optional[str] = None
        permanent: bool = False
        resume_token: Optional[str] = None

    @dataclass(frozen=True)
    class ChatInfo:  # type: ignore[no-redef]
        name: str
        kind: Literal["dm", "group", "channel", "forum"]

    @dataclass(frozen=True)
    class PlatformSettings:  # type: ignore[no-redef]
        enabled: bool = True
        token: Optional[str] = None
        api_key: Optional[str] = None
        home_channel: Any = None
        reply_to_mode: str = "first"
        typing_indicator: bool = True
        typing_status_text: Optional[str] = None
        extra: dict[str, Any] = field(default_factory=dict)

try:
    from gateway.platforms.base import (
        gateway_trust_env,
        cache_document_from_bytes_async,
        cache_image_from_bytes_async,
    )
    from gateway.platforms.helpers import cancel_task, platform_http_client, send_chunks, strip_markdown
    from gateway.platforms._shared import get_scoped_secret as _resolve_qq_secret
    from hermes_constants import get_hermes_home
    from utils import atomic_json_write
except ImportError:
    def gateway_trust_env() -> bool:  # type: ignore[misc]
        return True

    async def cache_document_from_bytes_async(data: bytes, filename: str) -> str:  # type: ignore[misc]
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=Path(filename).suffix or ".bin", delete=False) as f:
            f.write(data)
            return f.name

    async def cache_image_from_bytes_async(data: bytes, ext: str) -> str:  # type: ignore[misc]
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=ext or ".jpg", delete=False) as f:
            f.write(data)
            return f.name

    async def cancel_task(task: Optional[asyncio.Task]) -> None:  # type: ignore[misc]
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    def platform_http_client() -> Any:  # type: ignore[misc]
        return httpx.AsyncClient(timeout=DEFAULT_API_TIMEOUT) if httpx else None

    async def send_chunks(chunks: list[str], send_one: Callable[[str], Awaitable[Any]]) -> Any:  # type: ignore[misc]
        last = Receipt(success=True)
        for chunk in chunks:
            last = await send_one(chunk)
            if not getattr(last, "success", False):
                return last
        return last

    def strip_markdown(text: str) -> str:  # type: ignore[misc]
        return text

    def _resolve_qq_secret(name: str, default: str = "") -> str:  # type: ignore[misc]
        return os.getenv(name, default)

    def get_hermes_home() -> Path:  # type: ignore[misc]
        return Path(os.getenv("HERMES_HOME") or (Path.home() / ".hermes"))

    def atomic_json_write(path: Path, payload: Any, indent: Optional[int] = 2) -> None:  # type: ignore[misc]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=indent), encoding="utf-8")

from .constants import (
    API_BASE, TOKEN_URL, GATEWAY_URL_PATH, DEFAULT_API_TIMEOUT, FILE_UPLOAD_TIMEOUT,
    CONNECT_TIMEOUT_SECONDS, RECONNECT_BACKOFF, MAX_RECONNECT_ATTEMPTS, RATE_LIMIT_DELAY,
    QUICK_DISCONNECT_THRESHOLD, MAX_QUICK_DISCONNECT_COUNT, MAX_MESSAGE_LENGTH,
    TRANSPORT_HEARTBEAT_SECONDS,
    DEDUP_WINDOW_SECONDS, DEDUP_MAX_SIZE, MSG_TYPE_TEXT, MSG_TYPE_MARKDOWN, MSG_TYPE_MEDIA,
    MSG_TYPE_INPUT_NOTIFY, MEDIA_TYPE_IMAGE, MEDIA_TYPE_VIDEO, MEDIA_TYPE_VOICE, MEDIA_TYPE_FILE,
    SLEEP_RESUME_THRESHOLD_SECONDS)
from .utils import coerce_list as _coerce_list, build_user_agent, describe_connect_proxy_error
from .agent_runner import AgentRunResult, ExternalAgentRunner, create_agent_runner
from . import agy_runner as _agy_runner_registration  # noqa: F401  (registers built-in 'agy' backend)
from .chunked_upload import (
    ChunkedUploader, UploadDailyLimitExceededError, UploadFileTooLargeError)
from .group_window import GroupWindowStore
from .humanize import HumanizeConfig, compute_typing_delay, split_chat_reply
from .image_describer import ImageDescriber, VisionModelConfig
from .permissions import PermissionManager
from .proactive_judge import ActiveTurnContext, ProactiveConfig, ProactiveJudge
from .reply_limiter import ReplyLimiter
from .tools import _profile_from_services, transports
from .keyboards import (
    ApprovalRequest, InlineKeyboard, InteractionEvent, approval_button_request_id, build_approval_keyboard,
    build_update_prompt_keyboard, parse_approval_button_data, parse_interaction_event,
    parse_update_prompt_button_data)

logger = logging.getLogger(__name__)

# The registry name. ``Platform(PLATFORM_NAME)`` resolves only once the plugin registered it (core has
# no ``Platform.QQBOT`` member any more), so it is looked up at call time, never at import.
PLATFORM_NAME = "qqbot"

# Shared STT client default (seconds), the value core's ``tools.transcription_common`` uses: a
# self-hosted model's cold start is not cut off at 30s (#112939).
DEFAULT_STT_TIMEOUT = 60.0


def _config_number(cfg: dict, key: str, default, cast=float):
    """Read ``cfg[key]`` through *cast*, falling back to *default* on bad values."""
    try:
        return cast(cfg.get(key, default))
    except (TypeError, ValueError):
        return default


class QQCloseError(Exception):
    """Raised when the QQ WebSocket closes; carries code + reason for the reconnect loop."""

    def __init__(self, code, reason=""):
        self.code = int(code) if code else None
        self.reason = str(reason) if reason else ""
        super().__init__(f"WebSocket closed (code={self.code}, reason={self.reason})")




def check_qq_requirements() -> bool:
    return AIOHTTP_AVAILABLE and HTTPX_AVAILABLE


def _ws_proxy() -> str | None:  # the WebSocket honours proxy env vars (WSL setups need this)
    return next((v for v in map(os.getenv, ("WSS_PROXY", "wss_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy")) if v), None)


_VOICE_EXTENSIONS = (".silk", ".amr", ".mp3", ".wav", ".ogg", ".m4a", ".aac", ".speex", ".flac")
_STT_PROVIDER_BASE_URLS = {
    "zai": "https://open.bigmodel.cn/api/coding/paas/v4",
    # Aliases that target direct REST APIs not modeled as first-class providers in PROVIDER_REGISTRY. Used
    # for ``auxiliary.<task>.provider`` so users can write the obvious name and have it resolve to a working
    # ``custom`` endpoint without needing to know our internal provider IDs. Why these specifically:
    # PROVIDER_REGISTRY has ``openai-codex`` (OAuth) and ``custom`` (manual base_url + OPENAI_API_KEY) but
    # no plain ``openai`` for direct API-key access. Users predictably type ``provider: openai`` and expect
    # it to use OPENAI_API_KEY against api.openai.com. Previously this silently fell back to the user's main
    # provider, sending OpenAI model names to e.g. DeepSeek and producing cryptic ``unknown variant
    # 'image_url'`` errors (issue #31179).
    "openai": "https://api.openai.com/v1",
    "glm": "https://open.bigmodel.cn/api/coding/paas/v4"}
_AUDIO_URL_EXTENSIONS = {".silk", ".amr", ".mp3", ".wav", ".ogg", ".m4a", ".aac", ".flac"}
_QQ_FACE_TAG_RE = re.compile(r"<faceType=\d+[^>]*>")
_QQ_GROUP_CHANNEL_PROMPT = (
    "当前为 QQ 群聊，每条群消息的格式为 `[HH:MM] 昵称 [身份:..., id:短ID]: 内容`（普通群员省略身份字段）。\n"
    "- `昵称` 是群友的显示名，称呼对方时请使用昵称或你记住的外号；\n"
    "- `id:...` 仅用于区分不同群友（防止对方改昵称后认错人），聊天时不要把 id 当作称呼念出来；\n"
    "- `身份:...` 表示对方在群里的权限/角色（如主人、管理员）。\n"
    "- 你在群里擅长自然闲聊、PoE2 维基/查价/装备机制/POB/蓝贴解读、看图翻译、查资料与写脚本，以及面向主人/管理员的记忆管理、定时提醒和本机运维；被问到能做什么时直接用自己的口吻介绍即可。"
)
_AGY_PREFIX_RE = re.compile(r"^/agy(?:\s+|$)(.*)$", re.IGNORECASE | re.DOTALL)

# Control commands ALWAYS bypass busy topic judgment & queueing and dispatch directly to Hermes.
_CONTROL_COMMANDS = frozenset({
    "stop", "new", "reset", "approve", "deny", "btw", "bg",
    "qq-perm", "qq-proactive", "qq-heat", "qq-window", "qq-alias",
})


def _extract_slash_command_name(text: str) -> Optional[str]:
    s = (text or "").strip()
    if not s.startswith("/"):
        return None
    tok = s[1:].split(None, 1)[0].strip().lower()
    return tok or None


def _thaw_extra(value: Any) -> Any:
    """Recursively convert ``hermes_sdk.PlatformSettings`` frozen ``MappingProxyType``/``tuple``
    trees back into plain mutable ``dict``/``list`` structures."""
    if isinstance(value, Mapping):
        return {str(k): _thaw_extra(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw_extra(item) for item in value]
    return value


def extract_receipt_from_send_result(result: Any) -> Receipt:
    """Convert a legacy dict / SendResult / Receipt into a ``hermes_sdk.platform.Receipt``."""
    if isinstance(result, Receipt):
        return result
    if isinstance(result, dict):
        ok = bool(result.get("success", False))
        return Receipt(
            success=ok,
            message_id=str(result.get("message_id")) if result.get("message_id") else None,
            error=str(result.get("error")) if result.get("error") else None,
            never_sent=bool(result.get("never_sent", False)),
        )
    return Receipt(
        success=bool(getattr(result, "success", False)),
        message_id=getattr(result, "message_id", None),
        error=getattr(result, "error", None),
        link_fallback=bool(getattr(result, "link_fallback", False)),
    )


def _atomic_fsync_json_write(path: Path, payload: Any) -> None:
    """Crash-safe atomic JSON write (temp file + flush + fsync + os.replace)."""
    import tempfile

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
class QueuedGroupTurn:
    """Pending different-topic group @-mention (or recovered turn) waiting for dispatch."""

    group_id: str
    d: dict[str, Any]
    msg_id: str
    clean_text: str
    member: str
    speaker_label: str
    timestamp: str
    intent: str = "task"
    enqueued_at: float = field(default_factory=time.time)
    merged_msg_ids: list[str] = field(default_factory=list)
    attachments: list[dict[str, Any]] = field(default_factory=list)
    is_recovery: bool = False
    turn_actors: list[str] = field(default_factory=list)
    resume_attempts: int = 0
    is_proactive: bool = False
    route: str = ""


class QQTransport:
    """QQ Bot transport implementing ``PlatformAdapter``, ``ProcessingTransport``,
    ``DeleteTransport``, and ``TypingTransport`` for Hermes v1.1.0 ``hermes_sdk``."""

    SUPPORTS_MESSAGE_EDITING = False
    MAX_MESSAGE_LENGTH = MAX_MESSAGE_LENGTH
    ALLOW_ALL_ENV_PREFIX = "QQ"
    _TYPING_INPUT_SECONDS = 60  # input_notify duration reported to QQ
    _TYPING_DEBOUNCE_SECONDS = 50  # refresh before it expires
    _MAX_QUEUE_PER_GROUP = 8

    # WS close codes that are unrecoverable → stop reconnecting.
    _FATAL_CLOSE_CODES = {
        4001: "invalid opcode", 4002: "invalid payload", 4010: "invalid shard",
        4011: "sharding required", 4012: "invalid API version", 4013: "invalid intent",
        4014: "intent not authorized", 4914: "offline/sandbox-only", 4915: "banned"}
    _SESSION_INVALID_CLOSE_CODES = {4006, 4007} | set(range(4900, 4914))

    @property
    def _log_tag(self) -> str:
        app_id = getattr(self, "_app_id", None)
        return f"QQBot:{app_id}" if app_id else "QQBot"

    def _fail_pending(self, reason: str) -> None:
        for fut in self._pending_responses.values():
            if not fut.done():
                fut.set_exception(RuntimeError(reason))
        self._pending_responses.clear()

    def _set_fatal_error(self, code: str, message: str, *, retryable: bool = True) -> None:
        self._fatal_error_code = code
        self._fatal_error_message = message
        self.has_fatal_error = True
        if self._report_failure is not None:
            self._create_task(self._report_failure(message, retryable=retryable))

    def _mark_transport_disconnected(self) -> None:
        if self.has_fatal_error:
            return
        if self._report_status is not None:
            self._create_task(self._report_status("retrying", "WebSocket disconnected"))

    def _mark_connected(self) -> None:
        self._running = True
        self.has_fatal_error = False
        if self._report_status is not None:
            self._create_task(self._report_status("connected", None))

    def _mark_disconnected(self) -> None:
        self._running = False

    @property
    def is_connected(self) -> bool:
        """Return True only when the QQ WebSocket transport is usable."""
        return bool(self._running and self._ws and not self._ws.closed)

    def __init__(self, settings: Any, *, services: Any = None):
        self.config = settings
        self.services = services
        self._running = False
        self.has_fatal_error = False
        self._fatal_error_code: Optional[str] = None
        self._fatal_error_message: Optional[str] = None
        self._dispatch: Optional[Callable[[Inbound], Awaitable[None]]] = None
        self._report_failure: Optional[Callable[..., Awaitable[None]]] = None
        self._report_status: Optional[Callable[..., Awaitable[None]]] = None
        self._authorized: Optional[Callable[..., Awaitable[bool]]] = None
        self._intake_allowed: Optional[Callable[..., Awaitable[bool]]] = None

        self._profile_name = _profile_from_services(services) or "default"

        raw_extra = getattr(settings, "extra", None) or {}
        extra = _thaw_extra(raw_extra) if isinstance(raw_extra, Mapping) else {}
        self._extra: dict[str, Any] = extra
        self._app_id = str(extra.get("app_id") or self._read_secret("QQ_APP_ID")).strip()
        self._client_secret = str(extra.get("client_secret") or self._read_secret("QQ_CLIENT_SECRET")).strip()
        self._markdown_support = bool(extra.get("markdown_support", True))
        self._dm_policy = str(extra.get("dm_policy", "pairing")).strip().lower()
        self._allow_from = _coerce_list(extra.get("allow_from") or extra.get("allowFrom"))
        self._group_policy = str(extra.get("group_policy", "pairing")).strip().lower()
        self._group_allow_from = _coerce_list(extra.get("group_allow_from") or extra.get("groupAllowFrom"))

        self._session: Optional[aiohttp.ClientSession] = None
        self._ws: Optional[aiohttp.ClientWebSocketResponse] = None
        self._http_client: Optional[httpx.AsyncClient] = None
        self._listen_task: Optional[asyncio.Task] = None
        self._heartbeat_task: Optional[asyncio.Task] = None
        self._heartbeat_interval: float = 30.0
        self._last_ack_at: Optional[float] = None
        self._session_id: Optional[str] = None
        self._last_seq: Optional[int] = None
        self._chat_type_map: dict[str, str] = {}
        self._pending_responses: dict[str, asyncio.Future] = {}
        self._seen_message_ids: dict[str, float] = {}
        self._seen_message_order: list[str] = []
        hermes_home = self._resolve_hermes_home()
        self._dedup_state_path = hermes_home / "qqbot_seen_message_ids.json"
        self._load_seen_message_ids()
        self._last_msg_id: dict[str, str] = {}
        self._typing_sent_at: dict[str, float] = {}
        self._access_token: Optional[str] = None
        self._token_expires_at: float = 0.0
        self._token_lock = asyncio.Lock()

        self._interaction_callback: Optional[Callable[[InteractionEvent], Awaitable[None]]] = (
            self._default_interaction_dispatch)

        # Enhanced group sliding window, pure-SystemOne proactive Judge, and reply limiter
        gw_raw = extra.get("group_window") if isinstance(extra.get("group_window"), Mapping) else {}
        gw_persist = bool(gw_raw.get("persist", True))
        self.group_window = GroupWindowStore(
            enabled=bool(gw_raw.get("enabled", True)),
            max_messages=int(gw_raw.get("max_messages", 20)),
            ttl_seconds=int(gw_raw.get("ttl_seconds", 1800)),
            persist_path=(hermes_home / "qq_chat_bot_windows.json") if gw_persist else None,
        )
        proactive_cfg = ProactiveConfig.from_dict(extra.get("proactive"))
        self.proactive_judge = ProactiveJudge(
            proactive_cfg,
            runtime_state_path=hermes_home / "qq_chat_bot_runtime.json",
        )
        vision_cfg = VisionModelConfig.resolve(
            proactive_cfg.vision_model,
            hermes_config_path=hermes_home / "config.yaml",
            fallback_base_url=proactive_cfg.judge_model.base_url,
            fallback_api_key_env=proactive_cfg.judge_model.api_key_env,
            fallback_api_key=proactive_cfg.judge_model.api_key,
            fallback_headers=proactive_cfg.judge_model.extra_headers,
        )
        self.image_describer = ImageDescriber(vision_cfg)
        self._pending_image_tasks: dict[str, asyncio.Task[None]] = {}
        self.reply_limiter = ReplyLimiter(
            passive_max_replies=proactive_cfg.passive_reply_limit,
        )
        self._latest_group_event: dict[str, dict[str, Any]] = {}
        self._blocked_group_log_ts: dict[str, float] = {}
        self._quote_msg_ids: dict[str, None] = {}
        self._proactive_msg_ids: dict[str, None] = {}
        self.humanize_cfg = HumanizeConfig.from_dict(extra.get("humanize"))
        self._active_group_intent: dict[str, str] = {}
        self._pending_intent_tasks: dict[str, tuple[str, asyncio.Task[str]]] = {}

        # Active turn tracking, different-topic FIFO queue, and crash-safe restart recovery
        self._active_turns: dict[str, ActiveTurnContext] = {}
        self._active_turn_meta: dict[str, dict[str, Any]] = {}
        self._queued_group_turns: dict[str, deque[QueuedGroupTurn]] = {}
        self._recovery_path = hermes_home / "qq_chat_bot_recovery.json"
        self._shutting_down: bool = False
        self._recovery_scheduled: bool = False
        self._recovery_task: Optional[asyncio.Task[None]] = None
        self._user_stopped_groups: set[str] = set()

        self._member_aliases_path = hermes_home / "qq_chat_bot_aliases.json"
        self._config_member_aliases: dict[str, str] = {}
        raw_aliases = extra.get("member_aliases")
        if isinstance(raw_aliases, Mapping):
            for k, v in raw_aliases.items():
                ks, vs = str(k or "").strip().upper(), str(v or "").strip()
                if ks and vs:
                    self._config_member_aliases[ks] = vs
        self._runtime_member_aliases: dict[str, str] = {}
        self._auto_member_nicks: dict[str, str] = {}
        self._load_member_aliases()

        super_admins = _coerce_list(extra.get("super_admins") or extra.get("superAdmins"))
        perm_raw = extra.get("permissions") if isinstance(extra.get("permissions"), Mapping) else {}
        self.permissions = PermissionManager(
            super_admins=super_admins,
            default_mode=str(perm_raw.get("default_mode") or "sandbox"),
            sandbox_container=str(perm_raw.get("sandbox_container") or "qq-sandbox"),
            sandbox_workdir=Path(str(perm_raw.get("sandbox_workdir") or "/tmp/qq-sandbox")),
            skills_dir=hermes_home / "skills",
            state_path=hermes_home / "qq_chat_bot_permissions.json",
            sessions_json_path=hermes_home / "sessions" / "sessions.json",
            agy_bridge_cmd=perm_raw.get("agy_bridge_cmd", "/home/ubuntu/.local/bin/qq-agy-exec"),
            agy_sandbox_workdir=Path(str(perm_raw.get("agy_sandbox_workdir") or "/var/tmp/qq-agy-sandbox/workspace")),
        )
        # Per-group main-LLM tool mode ("none" | "full"), subagent result archive & external runner
        self._turn_tool_mode: dict[str, str] = {}
        self._pending_subagent_results: dict[str, dict[str, str]] = {}
        self._subagent_results_path = hermes_home / "qq_chat_bot_subagent_results.json"
        self._subagent_results_max_per_group: int = 20
        self._subagent_results: dict[str, list[dict[str, Any]]] = {}
        self._load_subagent_results()
        self._agy_tasks: dict[str, asyncio.Task[None]] = {}
        backend_name = str(getattr(proactive_cfg, "direct_agent_backend", "agy") or "agy").strip().lower()
        self._agent_runner: ExternalAgentRunner = create_agent_runner(
            backend=backend_name,
            sandbox_bridge_cmd=self.permissions.agy_bridge_cmd or "/home/ubuntu/.local/bin/qq-agy-exec",
            sandbox_workdir=self.permissions.agy_sandbox_workdir,
            default_timeout_seconds=float(getattr(proactive_cfg, "direct_agy_timeout_seconds", 600.0)),
            state_path=hermes_home / "qq_chat_bot_agent_sessions.json",
        )
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def _read_secret(self, name: str, default: str = "") -> str:
        if self.services is not None:
            secrets = getattr(self.services, "secrets", None)
            if secrets is not None and callable(getattr(secrets, "get", None)):
                val = secrets.get(name)
                if val is not None and str(val).strip():
                    return str(val).strip()
        return str(_resolve_qq_secret(name, default) or default).strip()

    def _resolve_hermes_home(self) -> Path:
        if self.services is not None:
            state = getattr(self.services, "state", None)
            if state is not None and getattr(state, "data_dir", None):
                return Path(state.data_dir)
        return get_hermes_home()

    def _is_dm_intake_allowed(self, user_id: str) -> bool:
        if self._dm_policy == "disabled":
            return False
        if self._dm_policy == "allowlist":
            return self._entry_matches(self._allow_from, user_id)
        return True

    def _is_group_allowed(self, group_id: str, user_id: str = "") -> bool:
        del user_id
        if self._group_policy == "disabled":
            return False
        if self._group_policy == "allowlist":
            return self._entry_matches(self._group_allow_from, group_id)
        return True

    # ── Properties ──

    @property
    def name(self) -> str:
        return "QQBot"

    # ── Connection lifecycle (PlatformAdapter) ──

    async def connect(
        self,
        dispatch: Optional[Callable[[Inbound], Awaitable[None]]] = None,
        *,
        report_failure: Optional[Callable[..., Awaitable[None]]] = None,
        is_reconnect: bool = False,
        report_status: Optional[Callable[..., Awaitable[None]]] = None,
        authorized: Optional[Callable[..., Awaitable[bool]]] = None,
        intake_allowed: Optional[Callable[..., Awaitable[bool]]] = None,
    ) -> bool:
        """Authenticate, obtain gateway URL, and open the WebSocket."""
        del is_reconnect
        self._dispatch = dispatch
        self._report_failure = report_failure
        self._report_status = report_status
        self._authorized = authorized
        self._intake_allowed = intake_allowed

        for ok, code, what, hint in (
            (AIOHTTP_AVAILABLE, "qq_missing_dependency", "aiohttp not installed",
             f". Run: {install_hint('messaging')}"),
            (HTTPX_AVAILABLE, "qq_missing_dependency", "httpx not installed", ". Run: hermes pm repair"),
            (self._app_id and self._client_secret, "qq_missing_credentials",
             "QQ_APP_ID and QQ_CLIENT_SECRET are required", "")):
            if not ok:
                message = f"QQ startup failed: {what}"
                self._set_fatal_error(code, message, retryable=True)
                logger.warning("[%s] %s%s", self._log_tag, message, hint)
                return False

        self._shutting_down = False
        self._recovery_scheduled = False
        try:
            self._http_client = platform_http_client()
            await self._open_gateway_ws(log_url=True)
            self._mark_connected()
            self._listen_task = asyncio.create_task(self._listen_loop())
            self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
            self._loop = asyncio.get_running_loop()
            transports.register(self, profile=self._profile_name)
            logger.info("[%s] Connected (profile=%s)", self._log_tag, self._profile_name)
            return True
        except Exception as exc:
            message = f"QQ startup failed: {(shown := describe_connect_proxy_error(exc, _ws_proxy())) or exc}"
            self._set_fatal_error("qq_connect_error", message, retryable=True)
            logger.error("[%s] %s", self._log_tag, message, exc_info=not shown)
            await self._cleanup()
            return False

    async def disconnect(self) -> None:
        self._shutting_down = True
        self._running = False
        self._save_recovery_state()
        transports.unregister(self, profile=self._profile_name)
        await cancel_task(self._recovery_task)
        self._recovery_task = None
        for gid in list(self._latest_group_event.keys()):
            self.proactive_judge.cancel_debounce(gid)
        for task in list(self._pending_image_tasks.values()):
            if not task.done():
                task.cancel()
        self._pending_image_tasks.clear()
        self._mark_disconnected()
        await cancel_task(self._listen_task)
        await cancel_task(self._heartbeat_task)
        self._listen_task = self._heartbeat_task = None
        await self._cleanup()
        with contextlib.suppress(Exception):
            await self.proactive_judge.aclose()
        logger.info("[%s] Disconnected", self._log_tag)

    # ── Crash-safe restart recovery persistence & startup replay ──

    _RECOVERY_PROMPT_PREFIX = "[系统恢复] 上一条请求因服务重启中断，请直接继续完成并回复："

    def _serialize_recovery_state(self) -> dict[str, Any]:
        groups_out: dict[str, Any] = {}
        all_gids = set(self._active_turns.keys()) | set(self._queued_group_turns.keys())
        for gid in sorted(all_gids):
            entry: dict[str, Any] = {}
            at = self._active_turns.get(gid)
            if at is not None:
                meta = self._active_turn_meta.get(gid) or {}
                actors = sorted(self.permissions.get_turn_actors(gid))
                if not actors and at.speaker_id:
                    actors = [at.speaker_id]
                entry["active_turn"] = {
                    "turn_id": at.turn_id,
                    "group_id": gid,
                    "msg_id": at.msg_id,
                    "speaker_id": at.speaker_id,
                    "speaker_label": at.speaker_label,
                    "trigger_text": at.trigger_text,
                    "intent": at.intent,
                    "is_proactive": at.is_proactive,
                    "started_at": float(at.started_at),
                    "timestamp": str(meta.get("timestamp") or ""),
                    "attachments": list(meta.get("attachments") or []),
                    "turn_actors": actors,
                    "reply_delivered": bool(meta.get("reply_delivered", False)),
                    "resume_attempts": int(meta.get("resume_attempts", 0)),
                }
            q = self._queued_group_turns.get(gid)
            if q:
                entry["queued_turns"] = [
                    {
                        "group_id": item.group_id,
                        "msg_id": item.msg_id,
                        "clean_text": item.clean_text,
                        "member": item.member,
                        "speaker_label": item.speaker_label,
                        "timestamp": item.timestamp,
                        "intent": item.intent,
                        "enqueued_at": float(item.enqueued_at),
                        "merged_msg_ids": list(item.merged_msg_ids),
                        "attachments": list(item.attachments),
                        "is_recovery": bool(item.is_recovery),
                        "turn_actors": list(item.turn_actors),
                        "resume_attempts": int(item.resume_attempts),
                        "is_proactive": bool(item.is_proactive),
                    }
                    for item in q
                ]
            if entry:
                groups_out[gid] = entry
        return {"version": 1, "updated_at": time.time(), "groups": groups_out}

    def _save_recovery_state(self) -> None:
        """Atomically persist active turns and queued turns (temp + fsync + replace)."""
        path = getattr(self, "_recovery_path", None)
        if path is None:
            return
        try:
            payload = self._serialize_recovery_state()
            _atomic_fsync_json_write(path, payload)
        except OSError:
            logger.warning("[%s] Failed to persist restart recovery state to %s", self._log_tag, path, exc_info=True)

    @property
    def agy_runner(self) -> ExternalAgentRunner:
        """Backward-compatible alias for ``self._agent_runner``."""
        return self._agent_runner

    @agy_runner.setter
    def agy_runner(self, runner: ExternalAgentRunner) -> None:
        self._agent_runner = runner

    @property
    def _agy_runner(self) -> ExternalAgentRunner:
        return self._agent_runner

    def set_turn_tool_mode(self, group_id: str, mode: str) -> None:
        if not group_id:
            return
        m = str(mode or "full").strip().lower()
        self._turn_tool_mode[group_id] = "none" if m == "none" else "full"

    def get_turn_tool_mode(self, group_id: str) -> str:
        if not group_id:
            return "full"
        return self._turn_tool_mode.get(group_id, "full")

    def clear_turn_tool_mode(self, group_id: str) -> None:
        if group_id:
            self._turn_tool_mode.pop(group_id, None)
            self._pending_subagent_results.pop(group_id, None)

    def _load_subagent_results(self) -> None:
        path = getattr(self, "_subagent_results_path", None)
        if path is None or not path.exists():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            return
        groups = raw.get("groups") if isinstance(raw, dict) else None
        if not isinstance(groups, dict):
            return
        limit = max(1, int(getattr(self, "_subagent_results_max_per_group", 20)))
        for gid, entries in groups.items():
            if not isinstance(entries, list):
                continue
            cleaned: list[dict[str, Any]] = []
            for item in entries:
                if not isinstance(item, dict):
                    continue
                rid = str(item.get("result_id") or "").strip()
                if not rid:
                    continue
                cleaned.append({
                    "result_id": rid,
                    "goal": str(item.get("goal") or ""),
                    "status": str(item.get("status") or "completed"),
                    "result": str(item.get("result") or ""),
                    "error": str(item.get("error") or ""),
                    "backend": str(item.get("backend") or ""),
                    "created_at": float(item.get("created_at") or 0.0),
                })
            if cleaned:
                self._subagent_results[str(gid)] = cleaned[-limit:]

    def _save_subagent_results(self) -> None:
        path = getattr(self, "_subagent_results_path", None)
        if path is None:
            return
        try:
            _atomic_fsync_json_write(
                path,
                {
                    "version": 1,
                    "updated_at": time.time(),
                    "groups": self._subagent_results,
                },
            )
        except OSError:
            logger.warning("[%s] Failed to persist subagent results to %s", self._log_tag, path, exc_info=True)

    def record_subagent_result(
        self,
        group_id: str,
        *,
        goal: str,
        status: str,
        result: str = "",
        error: str = "",
        backend: str = "",
        result_id: Optional[str] = None,
        created_at: Optional[float] = None,
    ) -> dict[str, Any]:
        """Persist a subagent lookup result in the per-group FIFO archive (no TTL, capped at 20)
        and stage it as the synthetic ``qq_get_subagent_result`` tool call for the current turn."""
        rid = str(result_id or f"sub_{uuid.uuid4().hex[:8]}")
        rec: dict[str, Any] = {
            "result_id": rid,
            "goal": str(goal or ""),
            "status": str(status or "completed"),
            "result": str(result or ""),
            "error": str(error or ""),
            "backend": str(backend or ""),
            "created_at": float(created_at if created_at is not None else time.time()),
        }
        if group_id:
            bucket = self._subagent_results.setdefault(group_id, [])
            bucket.append(rec)
            limit = max(1, int(getattr(self, "_subagent_results_max_per_group", 20)))
            if len(bucket) > limit:
                del bucket[:-limit]
            self._save_subagent_results()

            payload: dict[str, Any] = {
                "ok": True,
                "result_id": rid,
                "goal": rec["goal"],
                "status": rec["status"],
            }
            if rec["status"] == "completed":
                payload["result"] = rec["result"]
            else:
                payload["error"] = rec["error"] or "暂未查到相关实时数据"
            self.set_pending_subagent_result(
                group_id,
                goal=rec["goal"],
                output=json.dumps(payload, ensure_ascii=False),
                result_id=rid,
                backend=rec["backend"],
            )
        return rec

    def has_subagent_results(self, group_id: str) -> bool:
        if not group_id:
            return False
        return bool(self._subagent_results.get(group_id))

    def get_subagent_result(
        self,
        group_id: str,
        result_id: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """Read a single cached subagent result strictly scoped to *group_id*."""
        if not group_id:
            return None
        bucket = self._subagent_results.get(group_id)
        if not bucket:
            return None
        rid = str(result_id or "").strip()
        if not rid or rid.lower() == "latest":
            return dict(bucket[-1])
        for item in reversed(bucket):
            if item.get("result_id") == rid:
                return dict(item)
        return None

    def search_subagent_results(
        self,
        group_id: str,
        *,
        query: str = "",
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """List or keyword-search archived subagent results strictly scoped to *group_id* (newest first)."""
        if not group_id:
            return []
        bucket = self._subagent_results.get(group_id)
        if not bucket:
            return []
        q = str(query or "").strip().lower()
        cap = max(1, min(int(limit or 10), int(getattr(self, "_subagent_results_max_per_group", 20))))
        matches: list[dict[str, Any]] = []
        for item in reversed(bucket):
            if q:
                haystack = f"{item.get('goal', '')}\n{item.get('result', '')}\n{item.get('error', '')}".lower()
                if q not in haystack:
                    continue
            body = str(item.get("result") or item.get("error") or "")
            matches.append({
                "result_id": item.get("result_id", ""),
                "goal": item.get("goal", ""),
                "status": item.get("status", "completed"),
                "created_at": item.get("created_at", 0.0),
                "preview": body[:200] + ("…" if len(body) > 200 else ""),
            })
            if len(matches) >= cap:
                break
        return matches

    def set_pending_subagent_result(
        self,
        group_id: str,
        *,
        goal: str,
        output: str,
        result_id: Optional[str] = None,
        call_id: Optional[str] = None,
        backend: str = "",
    ) -> dict[str, str]:
        """Store a synthetic ``qq_get_subagent_result`` tool call to be injected by ``llm_request`` middleware."""
        rid = str(result_id or "latest")
        rec = {
            "call_id": str(call_id or f"call_subagent_{uuid.uuid4().hex[:12]}"),
            "tool_name": "qq_get_subagent_result",
            "result_id": rid,
            "goal": str(goal or ""),
            "output": str(output or ""),
            "backend": str(backend or ""),
        }
        if group_id:
            self._pending_subagent_results[group_id] = rec
        return rec

    def get_pending_subagent_result(self, group_id: str) -> Optional[dict[str, str]]:
        if not group_id:
            return None
        return self._pending_subagent_results.get(group_id)

    def clear_pending_subagent_result(self, group_id: str) -> None:
        if group_id:
            self._pending_subagent_results.pop(group_id, None)

    def _cancel_inflight_agy(self, group_id: str, *, clear_conversation: bool = False) -> bool:
        cancelled = False
        cancel_sync = getattr(self._agent_runner, "cancel_sync", None)
        if callable(cancel_sync):
            cancelled = bool(cancel_sync(group_id))
        else:
            self._create_task(self._agent_runner.cancel(group_id))
        task = self._agy_tasks.pop(group_id, None)
        if task is not None and not task.done():
            task.cancel()
            cancelled = True
        if clear_conversation:
            self._agent_runner.clear_conversation(group_id)
        return cancelled

    async def _cancel_inflight_agent_async(self, group_id: str, *, clear_conversation: bool = False) -> bool:
        cancelled = bool(await self._agent_runner.cancel(group_id))
        task = self._agy_tasks.pop(group_id, None)
        if task is not None and not task.done():
            task.cancel()
            cancelled = True
            with contextlib.suppress(Exception):
                await asyncio.wait({task}, timeout=3.5)
        if clear_conversation:
            self._agent_runner.clear_conversation(group_id)
        return cancelled

    @staticmethod
    def _strip_agy_prefix(text: str) -> tuple[bool, str]:
        s = (text or "").strip()
        m = _AGY_PREFIX_RE.match(s)
        if not m:
            return False, s
        return True, (m.group(1) or "").strip()

    def clear_recovery_for_group(
        self,
        group_id: str,
        *,
        keep_queue: bool = True,
        user_stopped: bool = False,
        clear_agy_session: bool = False,
    ) -> None:
        """Clear active turn recovery state for *group_id* (e.g. user /stop, /new, /reset)."""
        if not group_id:
            return
        if user_stopped:
            self._user_stopped_groups.add(group_id)
            self._cancel_inflight_agy(group_id, clear_conversation=clear_agy_session)
        elif clear_agy_session:
            self._agent_runner.clear_conversation(group_id)
        self._active_turns.pop(group_id, None)
        self._active_turn_meta.pop(group_id, None)
        self.clear_turn_tool_mode(group_id)
        if not keep_queue:
            self._queued_group_turns.pop(group_id, None)
        self._save_recovery_state()

    def _schedule_startup_recovery(self) -> None:
        """Schedule one-shot startup replay once QQ WS is READY."""
        if self._recovery_scheduled or self._shutting_down:
            return
        cfg = self.proactive_judge.config
        if not bool(getattr(cfg, "recovery_enabled", True)):
            self._recovery_scheduled = True
            return
        self._recovery_scheduled = True
        task = self._create_task(self._run_startup_recovery())
        if task is not None:
            self._recovery_task = task

    async def _run_startup_recovery(self, *, now: Optional[float] = None) -> int:
        """Load persisted unfinished turns after startup delay and replay them in FIFO order."""
        cfg = self.proactive_judge.config
        if not bool(getattr(cfg, "recovery_enabled", True)):
            return 0
        delay = max(0.0, float(getattr(cfg, "recovery_startup_delay_seconds", 5.0)))
        if delay > 0:
            await asyncio.sleep(delay)
        if self._shutting_down or self._dispatch is None:
            return 0

        path = getattr(self, "_recovery_path", None)
        if path is None or not path.exists():
            return 0
        try:
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            logger.warning("[%s] Failed to read recovery state from %s", self._log_tag, path, exc_info=True)
            return 0
        if not isinstance(raw, dict):
            return 0

        ts_now = time.time() if now is None else float(now)
        max_age = max(0.0, float(getattr(cfg, "recovery_max_age_seconds", 600.0)))
        max_attempts = max(1, int(getattr(cfg, "recovery_max_attempts", 1)))
        raw_groups = raw.get("groups")
        if not isinstance(raw_groups, dict) or not raw_groups:
            return 0

        groups_to_drain: list[str] = []
        for gid, gdata in raw_groups.items():
            if not isinstance(gdata, dict) or not gid:
                continue
            self._chat_type_map[gid] = "group"
            recovered_items: list[QueuedGroupTurn] = []

            at = gdata.get("active_turn")
            if isinstance(at, dict):
                started_at = float(at.get("started_at") or 0.0)
                age = ts_now - started_at if started_at > 0 else max_age + 1.0
                reply_delivered = bool(at.get("reply_delivered", False))
                attempts = int(at.get("resume_attempts", 0))
                if reply_delivered:
                    logger.info("[%s] Recovery skipped group=%s active_turn (already delivered)", self._log_tag, gid)
                elif age > max_age:
                    logger.info("[%s] Recovery dropped stale active_turn group=%s (age=%.0fs > %.0fs)", self._log_tag, gid, age, max_age)
                elif attempts >= max_attempts:
                    logger.info("[%s] Recovery dropped active_turn group=%s (attempts=%d >= %d)", self._log_tag, gid, attempts, max_attempts)
                else:
                    raw_text = str(at.get("trigger_text") or "").strip()
                    if raw_text and not raw_text.startswith(self._RECOVERY_PROMPT_PREFIX):
                        rec_text = f"{self._RECOVERY_PROMPT_PREFIX}\n{raw_text}"
                    else:
                        rec_text = raw_text or self._RECOVERY_PROMPT_PREFIX
                    atts = [dict(a) for a in (at.get("attachments") or []) if isinstance(a, dict)]
                    actors = [str(a).strip() for a in (at.get("turn_actors") or []) if str(a or "").strip()]
                    speaker_id = str(at.get("speaker_id") or "")
                    if not actors and speaker_id:
                        actors = [speaker_id]
                    recovered_items.append(
                        QueuedGroupTurn(
                            group_id=gid,
                            d={"group_openid": gid, "attachments": atts},
                            msg_id=str(at.get("msg_id") or ""),
                            clean_text=rec_text,
                            member=speaker_id,
                            speaker_label=str(at.get("speaker_label") or self.resolve_speaker_label(speaker_id, group_id=gid)),
                            timestamp=str(at.get("timestamp") or ""),
                            intent=str(at.get("intent") or "task"),
                            enqueued_at=started_at or ts_now,
                            attachments=atts,
                            is_recovery=True,
                            turn_actors=actors,
                            resume_attempts=attempts + 1,
                            is_proactive=bool(at.get("is_proactive", False)),
                        )
                    )

            for qitem in gdata.get("queued_turns") or []:
                if not isinstance(qitem, dict):
                    continue
                enq_at = float(qitem.get("enqueued_at") or 0.0)
                age = ts_now - enq_at if enq_at > 0 else max_age + 1.0
                attempts = int(qitem.get("resume_attempts", 0))
                if age > max_age:
                    logger.info("[%s] Recovery dropped stale queued turn group=%s (age=%.0fs > %.0fs)", self._log_tag, gid, age, max_age)
                    continue
                if attempts >= max_attempts:
                    logger.info("[%s] Recovery dropped queued turn group=%s (attempts=%d >= %d)", self._log_tag, gid, attempts, max_attempts)
                    continue
                atts = [dict(a) for a in (qitem.get("attachments") or []) if isinstance(a, dict)]
                member = str(qitem.get("member") or "")
                actors = [str(a).strip() for a in (qitem.get("turn_actors") or []) if str(a or "").strip()]
                if not actors and member:
                    actors = [member]
                recovered_items.append(
                    QueuedGroupTurn(
                        group_id=gid,
                        d={"group_openid": gid, "attachments": atts},
                        msg_id=str(qitem.get("msg_id") or ""),
                        clean_text=str(qitem.get("clean_text") or ""),
                        member=member,
                        speaker_label=str(qitem.get("speaker_label") or self.resolve_speaker_label(member, group_id=gid)),
                        timestamp=str(qitem.get("timestamp") or ""),
                        intent=str(qitem.get("intent") or "task"),
                        enqueued_at=enq_at or ts_now,
                        merged_msg_ids=[str(m) for m in (qitem.get("merged_msg_ids") or []) if m],
                        attachments=atts,
                        is_recovery=True,
                        turn_actors=actors,
                        resume_attempts=attempts + 1,
                        is_proactive=bool(qitem.get("is_proactive", False)),
                    )
                )

            if recovered_items:
                existing = self._queued_group_turns.get(gid)
                new_q: deque[QueuedGroupTurn] = deque(recovered_items)
                if existing:
                    new_q.extend(existing)
                self._queued_group_turns[gid] = new_q
                groups_to_drain.append(gid)

        # Persist incremented resume_attempts (and drop stale/delivered entries) BEFORE dispatching!
        self._save_recovery_state()

        dispatched_count = 0
        for gid in groups_to_drain:
            if self._shutting_down or gid in self._active_turns:
                continue
            if await self._drain_next_queued_turn(gid):
                dispatched_count += 1
                logger.info("[%s] Startup recovery dispatched head turn for group=%s", self._log_tag, gid)
        return dispatched_count

    # ── ProcessingTransport lifecycle hooks (exact turn start/end from Hermes) ──

    async def processing_started(self, chat_id: str, message_id: Optional[str]) -> None:
        """Called by Hermes ``PluginAdapter`` when a turn begins processing."""
        if not chat_id or self._guess_chat_type(chat_id) != "group":
            return
        self.proactive_judge.mark_busy(chat_id)
        if chat_id not in self._active_turns:
            self._active_turns[chat_id] = ActiveTurnContext(
                turn_id=uuid.uuid4().hex[:10],
                group_id=chat_id,
                msg_id=str(message_id or ""),
                speaker_id="",
                speaker_label="群友",
                trigger_text="",
                intent=self._active_group_intent.get(chat_id, "task"),
            )

    async def processing_finished(
        self,
        chat_id: str,
        message_id: Optional[str],
        outcome: Literal["success", "failure", "cancelled"] = "success",
    ) -> None:
        """Called by Hermes ``PluginAdapter`` when a turn finishes (success/failure/cancelled).

        - During shutdown or non-user-initiated ``cancelled``: preserves persisted recovery state
          and NEVER drains queued turns (prevents dispatching into ``runtime_draining``).
        - On normal completion (or explicit user ``/stop``): clears active turn + turn_actors,
          persists state, then drains next queued turn (FIFO) or re-evaluates non-@ messages.
        """
        del message_id
        if not chat_id or self._guess_chat_type(chat_id) != "group":
            return

        was_user_stopped = chat_id in self._user_stopped_groups
        self._user_stopped_groups.discard(chat_id)

        if self._shutting_down or (outcome == "cancelled" and not was_user_stopped):
            logger.info(
                "[%s] Preserving recovery state on %s finish for group=%s (shutting_down=%s)",
                self._log_tag, outcome, chat_id, self._shutting_down,
            )
            self._save_recovery_state()
            return

        self._active_turns.pop(chat_id, None)
        self._active_turn_meta.pop(chat_id, None)
        self.clear_turn_tool_mode(chat_id)
        self.proactive_judge.mark_idle(chat_id)
        self.permissions.clear_turn_actors(chat_id)
        self._save_recovery_state()

        # Drain next queued different-topic @-mention (FIFO)
        if await self._drain_next_queued_turn(chat_id):
            return

        # Otherwise re-evaluate unread non-@ messages that arrived while busy
        if (
            self.proactive_judge.consume_pending_recheck(chat_id)
            and self.proactive_judge.effective_enabled(chat_id)
            and self.proactive_judge.effective_heat(chat_id) > 0
        ):
            recheck_delay = min(float(self.proactive_judge.config.busy_debounce_seconds), 2.0)
            self.proactive_judge.schedule_debounced(
                chat_id,
                lambda gid=chat_id: self._run_proactive_judge(gid),
                delay_seconds=recheck_delay,
            )

    async def _close_ws(self) -> None:
        """Close the WebSocket + its aiohttp session (keeps _http_client alive)."""
        if self._ws and not self._ws.closed:
            await self._ws.close()
        self._ws = None
        if self._session and not self._session.closed:
            await self._session.close()
        self._session = None

    async def _cleanup(self) -> None:
        """Close WebSocket, HTTP session, and client; fail pending futures."""
        await self._close_ws()
        if self._http_client:
            await self._http_client.aclose()
            self._http_client = None
        self._fail_pending("Disconnected")

    # ── Token management ──

    async def _fetch_json(self, what: str, request: Callable[[], Awaitable[Any]]) -> dict[str, Any]:
        """Run an httpx request and return its JSON; any failure → RuntimeError."""
        try:
            resp = await request()
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            raise RuntimeError(f"Failed to get QQ Bot {what}: {type(exc).__name__}: {exc}") from exc

    def _token_fresh(self) -> bool:
        return bool(self._access_token) and time.time() < self._token_expires_at - 60

    async def _ensure_token(self) -> str:
        """Return a valid access token, refreshing if needed (with singleflight)."""
        if self._token_fresh():
            return self._access_token
        async with self._token_lock:
            if self._token_fresh():  # double-check after acquiring lock
                return self._access_token
            data = await self._fetch_json("access token", lambda: self._http_client.post(
                TOKEN_URL, json={"appId": self._app_id, "clientSecret": self._client_secret},
                timeout=DEFAULT_API_TIMEOUT))
            token = data.get("access_token")
            if not token:
                raise RuntimeError(f"QQ Bot token response missing access_token: {data}")
            expires_in = int(data.get("expires_in", 7200))
            self._access_token = token
            self._token_expires_at = time.time() + expires_in
            logger.info("[%s] Access token refreshed, expires in %ds", self._log_tag, expires_in)
            return self._access_token

    async def _get_gateway_url(self) -> str:
        token = await self._ensure_token()
        data = await self._fetch_json("gateway URL", lambda: self._http_client.get(
            f"{API_BASE}{GATEWAY_URL_PATH}",
            headers={"Authorization": f"QQBot {token}", "User-Agent": build_user_agent()},
            timeout=DEFAULT_API_TIMEOUT))
        url = data.get("url")
        if not url:
            raise RuntimeError(f"QQ Bot gateway response missing url: {data}")
        return url

    # ── WebSocket lifecycle ──

    async def _open_gateway_ws(self, *, log_url: bool = False) -> None:
        """Token → gateway URL → WebSocket (shared by connect and _reconnect)."""
        await self._ensure_token()
        gateway_url = await self._get_gateway_url()
        if log_url:
            logger.info("[%s] Gateway URL: %s", self._log_tag, gateway_url)
        await self._open_ws(gateway_url)

    async def _open_ws(self, gateway_url: str) -> None:
        await self._close_ws()
        self._session = aiohttp.ClientSession(trust_env=gateway_trust_env())
        self._ws = await self._session.ws_connect(
            gateway_url, headers={"User-Agent": build_user_agent()}, timeout=CONNECT_TIMEOUT_SECONDS,
            proxy=_ws_proxy(), heartbeat=TRANSPORT_HEARTBEAT_SECONDS)
        logger.info("[%s] WebSocket connected to %s", self._log_tag, gateway_url)

    async def _listen_loop(self) -> None:
        """Read WebSocket events and reconnect on errors. Close codes: 4004 → refresh
        token; 4006/4007/49xx → clear session and re-identify; 4008 → rate limited,
        back off; _FATAL_CLOSE_CODES → stop. A wall-clock jump larger than
        SLEEP_RESUME_THRESHOLD_SECONDS resets backoff state so suspend/wake cycles
        do not exhaust MAX_RECONNECT_ATTEMPTS."""
        backoff_idx = 0
        connect_time = 0.0
        quick_disconnect_count = 0
        last_loop_wall = time.time()

        async def reconnect() -> None:
            nonlocal backoff_idx, quick_disconnect_count
            if await self._reconnect(backoff_idx):
                backoff_idx = quick_disconnect_count = 0
            else:
                backoff_idx += 1

        while self._running:
            now_wall = time.time()
            wall_jump = now_wall - last_loop_wall
            last_loop_wall = now_wall
            if wall_jump > SLEEP_RESUME_THRESHOLD_SECONDS and (backoff_idx or quick_disconnect_count):
                logger.info(
                    "[%s] System sleep/wake suspected (wall clock jumped %.0fs); "
                    "resetting reconnect backoff (was attempt %d)",
                    self._log_tag, wall_jump, backoff_idx + 1,
                )
                backoff_idx = quick_disconnect_count = 0
            try:
                connect_time = time.monotonic()
                await self._read_events()
                backoff_idx = quick_disconnect_count = 0
            except asyncio.CancelledError:
                return
            except QQCloseError as exc:
                if not self._running:
                    return
                code = exc.code
                logger.warning("[%s] WebSocket closed: code=%s reason=%s", self._log_tag, code, exc.reason)

                # Quick disconnect detection (permission issues, misconfiguration)
                duration = time.monotonic() - connect_time
                if duration < QUICK_DISCONNECT_THRESHOLD and connect_time > 0:
                    quick_disconnect_count += 1
                    logger.info(
                        "[%s] Quick disconnect (%.1fs), count: %d", self._log_tag, duration, quick_disconnect_count
                    )
                    if quick_disconnect_count >= MAX_QUICK_DISCONNECT_COUNT:
                        logger.error(
                            "[%s] Too many quick disconnects. "
                            "Check: 1) AppID/Secret correct 2) Bot permissions on QQ Open Platform",
                            self._log_tag)
                        self._set_fatal_error(
                            "qq_quick_disconnect", "Too many quick disconnects — check bot permissions", retryable=True
                        )
                        return
                else:
                    quick_disconnect_count = 0

                self._mark_transport_disconnected()
                self._fail_pending("Connection closed")

                desc = self._FATAL_CLOSE_CODES.get(code)
                if desc:
                    logger.error("[%s] Bot is %s. Check QQ Open Platform.", self._log_tag, desc)
                    self._set_fatal_error(f"qq_{desc}", f"Bot is {desc}", retryable=False)
                    return

                if code == 4008:
                    logger.info("[%s] Rate limited (4008), waiting %ds", self._log_tag, RATE_LIMIT_DELAY)
                    if backoff_idx >= MAX_RECONNECT_ATTEMPTS:
                        self._mark_disconnected()
                        return
                    await asyncio.sleep(RATE_LIMIT_DELAY)
                    await reconnect()
                    continue

                if code == 4004:
                    logger.info("[%s] Invalid token (4004), will refresh and reconnect", self._log_tag)
                    self._access_token = None
                    self._token_expires_at = 0.0

                if code in self._SESSION_INVALID_CLOSE_CODES:
                    logger.info("[%s] Session error (%d), clearing session for re-identify", self._log_tag, code)
                    self._session_id = None
                    self._last_seq = None

                await reconnect()
                if backoff_idx >= MAX_RECONNECT_ATTEMPTS:
                    logger.error("[%s] Max reconnect attempts reached (QQCloseError)", self._log_tag)
                    self._mark_disconnected()
                    return

            except Exception as exc:
                if not self._running:
                    return
                logger.warning("[%s] WebSocket error: %s", self._log_tag, exc)
                self._mark_transport_disconnected()
                self._fail_pending("Connection interrupted")

                if backoff_idx >= MAX_RECONNECT_ATTEMPTS:
                    logger.error("[%s] Max reconnect attempts reached", self._log_tag)
                    self._mark_disconnected()
                    return
                await reconnect()

    async def _reconnect(self, backoff_idx: int) -> bool:
        delay = RECONNECT_BACKOFF[min(backoff_idx, len(RECONNECT_BACKOFF) - 1)]
        logger.info("[%s] Reconnecting in %ds (attempt %d)...", self._log_tag, delay, backoff_idx + 1)
        await asyncio.sleep(delay)

        self._heartbeat_interval = 30.0  # reset until Hello
        self._last_ack_at = None
        try:
            await self._open_gateway_ws()
            self._mark_connected()
            logger.info("[%s] Reconnected", self._log_tag)
            return True
        except Exception as exc:
            logger.warning("[%s] Reconnect failed: %s", self._log_tag, describe_connect_proxy_error(exc, _ws_proxy()) or exc)
            return False

    async def _read_events(self) -> None:
        if not self._ws:
            raise RuntimeError("WebSocket not connected")
        if self._ws.closed:
            # Returning normally here would make _listen_loop treat it as a clean
            # read and retry with backoff reset → 100% CPU spin. Raise instead.
            raise RuntimeError("WebSocket closed")

        while self._running and self._ws and not self._ws.closed:
            msg = await self._ws.receive()
            if msg.type == aiohttp.WSMsgType.TEXT:
                payload = self._parse_json(msg.data)
                if payload:
                    self._dispatch_payload(payload)
            elif msg.type == aiohttp.WSMsgType.CLOSE:
                raise QQCloseError(msg.data, msg.extra)
            elif msg.type in {aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR}:
                raise RuntimeError("WebSocket closed")

    def _ack_timeout_seconds(self) -> float:
        """How long an op-1 may go unanswered before the socket is presumed dead.

        Tolerates one lost ACK (2.5x the send interval) but never waits longer than
        the 60s floor — a deaf adapter is worse than a spurious reconnect.
        """
        return max(self._heartbeat_interval * 2.5, 60.0)

    async def _force_reconnect(self) -> None:
        """Tear down a socket that will not see a clean close.

        A dead peer wedges the WS close handshake, so ``ws.close()`` never returns and
        ``receive()`` keeps blocking. Abort the transport in that case so the reader
        raises and ``_listen_loop`` reconnects with Resume.
        """
        ws = self._ws
        if ws is None:
            return
        with contextlib.suppress(Exception):
            await asyncio.wait_for(ws.close(), 5)
        if not ws.closed:
            transport = getattr(getattr(getattr(ws, "_response", None), "connection", None), "transport", None)
            if transport is not None:
                with contextlib.suppress(Exception):
                    transport.abort()

    async def _heartbeat_loop(self) -> None:
        """Send op 1 heartbeats with the latest seq at 80% of the Hello interval, and
        reconnect when the server stops ACKing them."""
        with contextlib.suppress(asyncio.CancelledError):
            while self._running:
                await asyncio.sleep(self._heartbeat_interval)
                if not self._ws or self._ws.closed:
                    continue
                if self._last_ack_at is not None:
                    ack_age = time.monotonic() - self._last_ack_at
                    if ack_age > self._ack_timeout_seconds():
                        logger.warning(
                            "[%s] No heartbeat ACK for %.0fs (interval %.1fs) — forcing reconnect",
                            self._log_tag, ack_age, self._heartbeat_interval)
                        # Move the window forward so a slow teardown cannot re-fire.
                        self._last_ack_at = time.monotonic()
                        self._create_task(self._force_reconnect())
                        continue
                try:
                    await self._ws.send_json({"op": 1, "d": self._last_seq})
                except Exception as exc:
                    logger.debug("[%s] Heartbeat failed: %s", self._log_tag, exc)

    async def _send_ws_auth(self, name: str, payload: dict[str, Any], sent_msg: str, *log_args) -> bool:
        """Send an Identify/Resume payload; returns False if the send raised."""
        try:
            if self._ws and not self._ws.closed:
                await self._ws.send_json(payload)
                logger.info("[%s] " + sent_msg, self._log_tag, *log_args)
            else:
                logger.warning("[%s] Cannot send %s: WebSocket not connected", self._log_tag, name)
        except Exception as exc:
            logger.error("[%s] Failed to send %s: %s", self._log_tag, name, exc)
            return False
        return True

    async def _send_identify(self) -> None:
        """Send op 2 Identify (reply to Hello); server answers with READY. Intents:
        C2C_GROUP_AT_MESSAGES | PUBLIC_GUILD_MESSAGES | DIRECT_MESSAGE | INTERACTION."""
        token = await self._ensure_token()
        payload = {"op": 2, "d": {
            "token": f"QQBot {token}",
            "intents": (1 << 0) | (1 << 1) | (1 << 25) | (1 << 30) | (1 << 12) | (1 << 26),
            "shard": [0, 1],
            "properties": {"$os": "macOS", "$browser": "hermes-agent", "$device": "hermes-agent"}}}
        await self._send_ws_auth("Identify", payload, "Identify sent")

    async def _send_resume(self) -> None:
        """Send op 6 Resume after a reconnect; on failure clear session → Identify next Hello."""
        token = await self._ensure_token()
        payload = {"op": 6, "d": {"token": f"QQBot {token}", "session_id": self._session_id, "seq": self._last_seq}}
        if not await self._send_ws_auth(
            "Resume", payload, "Resume sent (session_id=%s, seq=%s)", self._session_id, self._last_seq
        ):
            self._session_id = None
            self._last_seq = None

    @staticmethod
    def _create_task(coro):
        """Schedule a coroutine; returns None (no error) when no loop is running
        (tests call _dispatch_payload synchronously)."""
        try:
            return asyncio.get_running_loop().create_task(coro)
        except RuntimeError:
            return None

    def _close_ws_soon(self) -> None:
        """Close the WS so _read_events raises and _listen_loop reconnects (with Resume)."""
        if self._ws and not self._ws.closed:
            self._create_task(self._ws.close())

    def _dispatch_payload(self, payload: dict[str, Any]) -> None:
        """Route inbound WebSocket payloads (dispatch synchronously, spawn async handlers)."""
        op, t, s, d = payload.get("op"), payload.get("t"), payload.get("s"), payload.get("d")
        if isinstance(s, int) and (self._last_seq is None or s > self._last_seq):
            self._last_seq = s

        if op == 10:  # Hello — reply with Resume (have session) or Identify
            interval_ms = (d if isinstance(d, dict) else {}).get("heartbeat_interval", 30000)
            self._heartbeat_interval = interval_ms / 1000.0 * 0.8  # 80% of server interval
            self._last_ack_at = time.monotonic()  # new connection, fresh ACK window
            logger.debug(
                "[%s] Hello received, heartbeat_interval=%dms (sending every %.1fs)",
                self._log_tag, interval_ms, self._heartbeat_interval)
            resume = self._session_id and self._last_seq is not None
            self._create_task(self._send_resume() if resume else self._send_identify())
        elif op == 0 and t:  # Dispatch
            if t == "READY":
                if isinstance(d, dict):  # store session_id for resume
                    self._session_id = d.get("session_id")
                    logger.info("[%s] Ready, session_id=%s", self._log_tag, self._session_id)
                self._schedule_startup_recovery()
            elif t == "RESUMED":
                logger.info("[%s] Session resumed", self._log_tag)
            elif t in self._INBOUND_HANDLERS:
                asyncio.create_task(self._on_message(t, d))
            elif t == "INTERACTION_CREATE":
                self._create_task(self._on_interaction(d))
            else:
                logger.debug("[%s] Unhandled dispatch: %s", self._log_tag, t)
        elif op == 11:  # Heartbeat ACK — proof the socket is still readable
            self._last_ack_at = time.monotonic()
        elif op == 7:  # Server Reconnect
            logger.info("[%s] Server requested reconnect (op 7)", self._log_tag)
            self._close_ws_soon()
        elif op == 9:  # Invalid Session — d=True resumable, d=False re-identify from scratch
            if d is not None and bool(d):
                logger.info("[%s] Invalid session (op 9, resumable)", self._log_tag)
            else:
                logger.info("[%s] Invalid session (op 9, not resumable), clearing session", self._log_tag)
                self._session_id = None
                self._last_seq = None
            self._close_ws_soon()
        else:
            logger.debug("[%s] Unknown op: %s", self._log_tag, op)

    # ── JSON helpers ──

    @staticmethod
    def _parse_json(raw: Any) -> Optional[dict[str, Any]]:
        try:
            payload = json.loads(raw)
        except Exception:
            logger.warning("[QQBot] Failed to parse JSON: %r", raw)
            return None
        return payload if isinstance(payload, dict) else None

    @staticmethod
    def _next_msg_seq(msg_id: str) -> int:
        """Generate a message sequence number in 0..65535 range."""
        time_part = int(time.time()) % 100000000
        rand = int(uuid.uuid4().hex[:4], 16)
        return (time_part ^ rand) % 65536

    # ── Inbound message dispatch (PlatformAdapter) ──

    async def _dispatch_inbound(self, inbound: Inbound) -> None:
        """Cache last inbound message ID per chat, then forward to Hermes ``dispatch``."""
        if inbound.message_id and inbound.chat_id:
            self._last_msg_id[inbound.chat_id] = inbound.message_id
        if self._dispatch is not None:
            await self._dispatch(inbound)

    def _load_seen_message_ids(self) -> None:
        try:
            payload = json.loads(self._dedup_state_path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            return
        except (OSError, json.JSONDecodeError):
            logger.warning("[%s] Failed to load dedup state from %s", self._log_tag, self._dedup_state_path, exc_info=True)
            return
        seen_data = payload.get("message_ids", {}) if isinstance(payload, dict) else {}
        if not isinstance(seen_data, dict):
            return
        now = time.time()
        entries = {k: float(v) for k, v in seen_data.items()
                   if isinstance(k, str) and k.strip() and isinstance(v, (int, float))
                   and now - float(v) < DEDUP_WINDOW_SECONDS}
        sorted_ids = sorted(entries, key=lambda k: entries[k], reverse=True)[:DEDUP_MAX_SIZE]
        self._seen_message_order = list(reversed(sorted_ids))
        self._seen_message_ids = {k: entries[k] for k in sorted_ids}

    def _persist_seen_message_ids(self) -> None:
        recent = self._seen_message_order[-DEDUP_MAX_SIZE:]
        payload = {"message_ids": {k: self._seen_message_ids[k] for k in recent if k in self._seen_message_ids}}
        try:
            atomic_json_write(self._dedup_state_path, payload, indent=None)
        except OSError:
            logger.warning("[%s] Failed to persist dedup state to %s", self._log_tag, self._dedup_state_path, exc_info=True)

    async def _is_duplicate_message(self, msg_id: str) -> bool:
        """True for an id seen within DEDUP_WINDOW_SECONDS, also across restarts (Resume replays, #119848)."""
        now = time.time()
        seen_at = self._seen_message_ids.get(msg_id)
        if seen_at is not None and now - seen_at < DEDUP_WINDOW_SECONDS:
            return True
        self._seen_message_ids[msg_id] = now
        self._seen_message_order.append(msg_id)
        while len(self._seen_message_order) > DEDUP_MAX_SIZE:
            self._seen_message_ids.pop(self._seen_message_order.pop(0), None)
        await asyncio.to_thread(self._persist_seen_message_ids)
        return False

    async def _on_message(self, event_type: str, d: Any) -> None:
        if not isinstance(d, dict):
            return
        msg_id = str(d.get("id", ""))
        if not msg_id or await self._is_duplicate_message(msg_id):
            logger.debug("[%s] Duplicate or missing message id: %s", self._log_tag, msg_id)
            return
        handler = self._INBOUND_HANDLERS.get(event_type)
        if handler:
            author = d.get("author") if isinstance(d.get("author"), dict) else {}
            await getattr(self, handler)(
                d, msg_id, str(d.get("content", "")).strip(), author, str(d.get("timestamp", "")))

    # ── Inline-keyboard interactions (INTERACTION_CREATE) ──

    def set_interaction_callback(self, callback: Optional[Callable[[InteractionEvent], Awaitable[None]]]) -> None:
        """Register (or clear) the callback invoked per ACKed INTERACTION_CREATE."""
        self._interaction_callback = callback

    async def _on_interaction(self, d: Any) -> None:
        """Parse INTERACTION_CREATE, ACK it promptly (else the client shows an error
        icon on the button), then dispatch to the registered callback."""
        if not isinstance(d, dict):
            return
        try:
            event = parse_interaction_event(d)
        except Exception as exc:
            logger.warning("[%s] Failed to parse INTERACTION_CREATE: %s", self._log_tag, exc)
            return
        if not event.id:
            logger.warning("[%s] INTERACTION_CREATE missing id, skipping ACK", self._log_tag)
            return

        try:
            await self._acknowledge_interaction(event.id)
        except Exception as exc:
            logger.warning("[%s] Failed to ACK interaction %s: %s", self._log_tag, event.id, exc)

        logger.info(
            "[%s] Interaction: scene=%s button_data=%r operator=%s",
            self._log_tag, event.scene, event.button_data, event.operator_openid)
        callback = self._interaction_callback
        if callback is None:
            logger.debug(
                "[%s] No interaction callback registered; dropping button click %r", self._log_tag, event.button_data
            )
            return
        try:
            await callback(event)
        except Exception as exc:
            logger.error("[%s] Interaction callback raised: %s", self._log_tag, exc, exc_info=True)

    async def _acknowledge_interaction(self, interaction_id: str, code: int = 0) -> None:
        """ACK a button interaction via ``PUT /interactions/{id}`` (code 0 = success)."""
        resp = await self._require_http_client().put(
            f"{API_BASE}/interactions/{interaction_id}",
            headers=await self._auth_headers(), json={"code": code}, timeout=DEFAULT_API_TIMEOUT)
        if resp.status_code >= 400:
            raise RuntimeError(f"Interaction ACK failed [{resp.status_code}]: {resp.text[:200]}")

    # Button decision → ``choice`` for tools.approval.resolve_gateway_approval. The
    # 3-button layout folds "session" into "always"; ``/approve session`` still works.
    _APPROVAL_BUTTON_TO_CHOICE = {"allow-once": "once", "allow-always": "always", "deny": "deny"}

    @staticmethod
    def _parse_gateway_session_key(session_key: str) -> Optional[dict[str, str]]:
        """Parse ``agent:<namespace>:<platform>:<chat_type>:<chat_id>[:<user_id>]``.

        The namespace slot carries the multiplex profile ("main" for the
        default profile — see ``gateway.session._session_key_namespace``);
        it takes no part in any authorization decision, so any non-empty
        value is accepted and every later slot keeps its position.
        """
        parts = str(session_key or "").split(":")
        if len(parts) < 5 or parts[0] != "agent" or not parts[1]:
            return None
        parsed = {"platform": parts[2], "chat_type": parts[3], "chat_id": parts[4]}
        if len(parts) > 5:
            parsed["user_id"] = parts[5]
        return parsed

    def _is_authorized_interaction_for_session(self, event: InteractionEvent, session_key: str) -> bool:
        """Authorize approval/update interactions against session + operator."""
        parsed = self._parse_gateway_session_key(session_key)
        operator = str(event.operator_openid or "").strip()
        if not parsed or parsed.get("platform") != "qqbot" or not operator:
            return False

        chat_type = parsed.get("chat_type", "")
        chat_id = parsed.get("chat_id", "")
        # Approval keys come from build_source (chat_type="dm"); update-prompt keys from event.scene ("c2c").
        if chat_type in {"c2c", "dm"}:
            return bool(chat_id) and operator == chat_id
        if chat_type in {"group", "guild"}:
            event_chat = str(event.group_openid or event.guild_id or "").strip()
            if not event_chat or event_chat != chat_id:
                return False
            session_user = str(parsed.get("user_id", "")).strip()
            return bool(session_user) and operator == session_user
        return False

    def _update_prompt_session_key(self, event: InteractionEvent, chat: str) -> str:
        """Session key an update-prompt click is authorized against."""
        ns = "main" if self._profile_name in ("", "default") else self._profile_name
        return f"agent:{ns}:qqbot:{event.scene}:{chat}"

    async def _default_interaction_dispatch(self, event: InteractionEvent) -> None:
        """Default interaction callback: ``approve:<session_key>:<decision>`` →
        tools.approval.resolve_gateway_approval; ``update_prompt:<answer>`` →
        ``~/.hermes/.update_response``; anything else is ignored at DEBUG."""
        button_data = event.button_data
        if not button_data:
            return

        approval = parse_approval_button_data(button_data)
        if approval is not None:
            session_key, decision = approval
            choice = self._APPROVAL_BUTTON_TO_CHOICE.get(decision)
            if choice is None:
                logger.warning("[%s] Unknown approval decision %r (session=%s)", self._log_tag, decision, session_key)
                return
            if not self._is_authorized_interaction_for_session(event, session_key):
                logger.warning(
                    "[%s] Rejected unauthorized approval click for session %s (operator=%s)",
                    self._log_tag, session_key, event.operator_openid)
                return
            try:
                from tools.approval import resolve_gateway_approval_card  # lazy: keep adapter light
                count = resolve_gateway_approval_card(  # refuses approve on Deny-only and a refused clicker
                    session_key, choice, approval_button_request_id(button_data),
                    actor_id=event.operator_openid, extra=self.config.extra)
                logger.info(
                    "[%s] Button resolved %d approval(s) for session %s (choice=%s, operator=%s)",
                    self._log_tag, count, session_key, choice, event.operator_openid)
            except Exception as exc:
                logger.error("[%s] resolve_gateway_approval failed for session %s: %s", self._log_tag, session_key, exc)
            return

        update_answer = parse_update_prompt_button_data(button_data)
        if update_answer is not None:
            chat = event.group_openid or event.guild_id or event.user_openid
            if not self._is_authorized_interaction_for_session(event, self._update_prompt_session_key(event, chat)):
                logger.warning(
                    "[%s] Rejected unauthorized update prompt click (operator=%s)", self._log_tag, event.operator_openid
                )
                return
            self._write_update_response(update_answer, event.operator_openid)
            return

        logger.debug("[%s] Unrecognised button_data %r from interaction %s", self._log_tag, button_data, event.id)

    @staticmethod
    def _write_update_response(answer: str, operator: str = "") -> None:
        """Atomically (tmp + rename) write the update-prompt answer to
        ``.update_response``, polled by the detached ``hermes update --gateway`` watcher."""
        try:
            from hermes_constants import get_hermes_home
            response_path = get_hermes_home() / ".update_response"
            tmp = response_path.with_suffix(".tmp")
            tmp.write_text(answer, encoding="utf-8")
            tmp.replace(response_path)
            logger.info("QQ update prompt answered %r by %s", answer, operator or "(unknown)")
        except Exception as exc:
            logger.error("Failed to write update response: %s", exc)

    async def _handle_c2c_message(self, d, msg_id, content, author, timestamp) -> None:
        user_openid = str(author.get("user_openid", ""))
        if not user_openid or not self._is_dm_intake_allowed(user_openid):
            return

        attachments_raw = d.get("attachments")
        logger.info(
            "[%s] C2C message: id=%s content_len=%d attachments=%s",
            self._log_tag, msg_id, len(content or ""),
            f"{len(attachments_raw) if isinstance(attachments_raw, list) else 0} items" if attachments_raw else "None",
        )
        if attachments_raw and isinstance(attachments_raw, list):
            for _i, _att in enumerate(attachments_raw):
                if isinstance(_att, dict):
                    logger.info(
                        "[%s] attachment[%d]: content_type=%s url_len=%d filename_len=%d",
                        self._log_tag, _i, _att.get("content_type", ""),
                        len(str(_att.get("url") or "")), len(str(_att.get("filename") or "")))
                    logger.debug(
                        "[%s] attachment[%d]: url=%s filename=%s",
                        self._log_tag, _i, _att.get("url", ""), _att.get("filename", ""))

        await self._ingest(
            d, msg_id, content, attachments_raw, timestamp, verbose=True,
            chat_id=user_openid, qq_chat_type="c2c", user_id=user_openid, chat_type="dm")

    @staticmethod
    def _extract_window_attachments(attachments: Any) -> list[dict[str, Any]]:
        """Keep compact attachment metadata for the group sliding window."""
        if not isinstance(attachments, list) or not attachments:
            return []
        out: list[dict[str, Any]] = []
        for att in attachments:
            if not isinstance(att, dict):
                continue
            url = str(att.get("url") or "").strip()
            if not url:
                continue
            item: dict[str, Any] = {
                "content_type": str(att.get("content_type") or "").strip().lower(),
                "url": url,
            }
            for key in ("filename", "asr_refer_text", "voice_wav_url"):
                val = att.get(key)
                if isinstance(val, str) and val.strip():
                    item[key] = val.strip()
            out.append(item)
        return out

    @staticmethod
    def _has_image_attachments(attachments: Any) -> bool:
        if not isinstance(attachments, list):
            return False
        return any(
            isinstance(a, dict)
            and str(a.get("content_type") or "").strip().lower().startswith("image/")
            and str(a.get("url") or "").strip()
            for a in attachments
        )

    @classmethod
    def _summarize_attachments(cls, attachments: Any) -> str:
        if not isinstance(attachments, list) or not attachments:
            return ""
        img_cnt = voice_cnt = video_cnt = 0
        files: list[str] = []
        for att in attachments:
            if not isinstance(att, dict):
                continue
            ct = str(att.get("content_type") or "").strip().lower()
            fn = str(att.get("filename") or "").strip()
            if ct.startswith("image/"):
                img_cnt += 1
            elif cls._is_voice_content_type(ct, fn):
                voice_cnt += 1
            elif ct.startswith("video/"):
                video_cnt += 1
            else:
                files.append(fn or ct or "文件")
        parts: list[str] = []
        if img_cnt == 1:
            parts.append("[图片]")
        elif img_cnt > 1:
            parts.append(f"[图片×{img_cnt}]")
        if voice_cnt == 1:
            parts.append("[语音]")
        elif voice_cnt > 1:
            parts.append(f"[语音×{voice_cnt}]")
        if video_cnt == 1:
            parts.append("[视频]")
        elif video_cnt > 1:
            parts.append(f"[视频×{video_cnt}]")
        for f in files:
            parts.append(f"[文件: {f}]")
        return " ".join(parts) if parts else f"[附件×{len(attachments)}]"

    def _schedule_group_image_preprocess(
        self, group_openid: str, msg_id: str, attachments: list[dict[str, Any]]
    ) -> None:
        """Download, cache, and caption inbound group images in the background for Judge."""
        if not msg_id or msg_id in self._pending_image_tasks:
            return
        image_atts = [
            a for a in attachments
            if str(a.get("content_type") or "").strip().lower().startswith("image/")
            and str(a.get("url") or "").strip()
        ]
        if not image_atts:
            return

        async def _runner() -> None:
            try:
                cached_images: list[dict[str, str]] = []
                for att in image_atts:
                    ct = str(att.get("content_type") or "image/jpeg").strip().lower()
                    url = str(att.get("url") or "").strip()
                    if url.startswith("//"):
                        url = f"https:{url}"
                    filename = str(att.get("filename") or "")
                    try:
                        cached_path = await self._download_and_cache(url, ct, filename)
                    except Exception as exc:
                        logger.debug("[%s] Group image cache failed (%s): %s", self._log_tag, msg_id, exc)
                        continue
                    if not cached_path or not os.path.isfile(cached_path):
                        continue
                    caption = await self.image_describer.describe(cached_path, ct or "image/jpeg")
                    cached_images.append({
                        "path": cached_path,
                        "media_type": ct or "image/jpeg",
                        "caption": caption or "",
                    })
                if cached_images:
                    self.group_window.update_entry_images(group_openid, msg_id, cached_images)
                    logger.info(
                        "[%s] Preprocessed %d group image(s) group=%s msg_id=%s captioned=%d",
                        self._log_tag,
                        len(cached_images),
                        group_openid,
                        msg_id,
                        sum(1 for im in cached_images if im.get("caption")),
                    )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("[%s] Group image preprocess failed for %s", self._log_tag, msg_id, exc_info=True)
            finally:
                self._pending_image_tasks.pop(msg_id, None)

        task = self._create_task(_runner())
        if task is not None:
            self._pending_image_tasks[msg_id] = task

    async def _await_pending_group_images(self, group_openid: str, *, timeout: float = 12.0) -> None:
        """Wait for any in-flight image caption tasks for *group_openid* before Judge reads the window."""
        entries = self.group_window.peek_recent(group_openid)
        tasks = [
            self._pending_image_tasks[e.msg_id]
            for e in entries
            if e.msg_id and e.msg_id in self._pending_image_tasks and not self._pending_image_tasks[e.msg_id].done()
        ]
        if not tasks:
            return
        try:
            await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=timeout)
        except asyncio.TimeoutError:
            logger.debug("[%s] Timed out waiting for %d image preprocess task(s) in group=%s", self._log_tag, len(tasks), group_openid)

    async def _handle_group_all_message(self, d, msg_id, content, author, timestamp) -> None:
        """Handle GROUP_MESSAGE_CREATE (full group stream): record in sliding window,
        dispatch immediately on @-mention, or schedule proactive Judge LLM."""
        group_openid = str(d.get("group_openid", ""))
        member = str(author.get("member_openid", ""))
        if not group_openid or not self._is_group_allowed(group_openid, member):
            if group_openid:
                now_ts = time.time()
                if now_ts - self._blocked_group_log_ts.get(group_openid, 0.0) >= 60.0:
                    self._blocked_group_log_ts[group_openid] = now_ts
                    logger.info(
                        "[%s] Group not in allowlist: group_openid=%s member=%s",
                        self._log_tag, group_openid, member,
                    )
            return
        if author.get("bot"):
            return

        self.reply_limiter.note_inbound(msg_id)
        self._chat_type_map[group_openid] = "group"
        self._learn_nicks_from_event(d, author)
        mentions = d.get("mentions") or []
        mentioned = self._is_direct_bot_mention(d, content, mentions)
        clean_text = self._strip_qq_noise(
            self._strip_bot_mentions(content, mentions) if mentioned else content.strip()
        )
        is_slash_cmd = mentioned and clean_text.startswith("/")
        display_text = clean_text if is_slash_cmd else self._format_mentions_in_text(clean_text, group_id=group_openid, mentions=mentions)
        window_atts = self._extract_window_attachments(d.get("attachments"))
        att_summary = self._summarize_attachments(window_atts)
        speaker_label = self.resolve_speaker_label(member, group_id=group_openid)

        if not is_slash_cmd:
            self.group_window.record_message(
                group_openid,
                member,
                display_text,
                msg_id=msg_id,
                role="user",
                attachments_summary=att_summary,
                sender_name=speaker_label,
                attachments=window_atts,
            )
            if not mentioned and self._has_image_attachments(window_atts):
                self._schedule_group_image_preprocess(group_openid, msg_id, window_atts)
            self._latest_group_event[group_openid] = {
                "d": d,
                "msg_id": msg_id,
                "content": display_text,
                "member": member,
                "timestamp": timestamp,
            }

        if mentioned:
            self.proactive_judge.cancel_debounce(group_openid)
            await self._route_direct_group_mention(
                d, msg_id, display_text, member, speaker_label, timestamp
            )
            return

        if (
            self.proactive_judge.effective_enabled(group_openid)
            and self.proactive_judge.effective_heat(group_openid) > 0
        ):
            delay = (
                self.proactive_judge.config.busy_debounce_seconds
                if group_openid in self._active_turns
                else None
            )
            self.proactive_judge.schedule_debounced(
                group_openid,
                lambda gid=group_openid: self._run_proactive_judge(gid),
                delay_seconds=delay,
            )

    async def _handle_group_message(self, d, msg_id, content, author, timestamp) -> None:
        group_openid = str(d.get("group_openid", ""))
        member = str(author.get("member_openid", ""))
        if not group_openid or not self._is_group_allowed(group_openid, member):
            if group_openid:
                now_ts = time.time()
                if now_ts - self._blocked_group_log_ts.get(group_openid, 0.0) >= 60.0:
                    self._blocked_group_log_ts[group_openid] = now_ts
                    logger.info(
                        "[%s] Group not in allowlist: group_openid=%s member=%s",
                        self._log_tag, group_openid, member,
                    )
            return
        self.reply_limiter.note_inbound(msg_id)
        self._chat_type_map[group_openid] = "group"
        self._learn_nicks_from_event(d, author)
        mentions = d.get("mentions") or []
        # QQ may deliver @全体成员 via GROUP_AT_MESSAGE_CREATE; unless the bot itself
        # is also explicitly mentioned, route it through Judge instead of direct reply.
        everyone_only = self._has_everyone_mention(d, content, mentions) and not self._has_explicit_bot_mention_in_content(content, mentions)
        if everyone_only:
            clean_text = self._strip_qq_noise(content.strip())
            display_text = self._format_mentions_in_text(clean_text, group_id=group_openid, mentions=mentions)
            window_atts = self._extract_window_attachments(d.get("attachments"))
            att_summary = self._summarize_attachments(window_atts)
            speaker_label = self.resolve_speaker_label(member, group_id=group_openid)
            self.group_window.record_message(
                group_openid,
                member,
                display_text,
                msg_id=msg_id,
                role="user",
                attachments_summary=att_summary,
                sender_name=speaker_label,
                attachments=window_atts,
            )
            if self._has_image_attachments(window_atts):
                self._schedule_group_image_preprocess(group_openid, msg_id, window_atts)
            self._latest_group_event[group_openid] = {
                "d": d,
                "msg_id": msg_id,
                "content": display_text,
                "member": member,
                "timestamp": timestamp,
            }
            logger.info(
                "[%s] Routing @everyone message to Judge instead of direct reply: group=%s msg_id=%s",
                self._log_tag, group_openid, msg_id,
            )
            if (
                self.proactive_judge.effective_enabled(group_openid)
                and self.proactive_judge.effective_heat(group_openid) > 0
            ):
                delay = (
                    self.proactive_judge.config.busy_debounce_seconds
                    if group_openid in self._active_turns
                    else None
                )
                self.proactive_judge.schedule_debounced(
                    group_openid,
                    lambda gid=group_openid: self._run_proactive_judge(gid),
                    delay_seconds=delay,
                )
            return

        clean_text = self._strip_qq_noise(
            self._strip_bot_mentions(content, mentions, fallback_strip_leading=True)
        )
        is_agy_prefixed, _ = self._strip_agy_prefix(clean_text)
        is_slash_cmd = clean_text.startswith("/") and not is_agy_prefixed
        display_text = clean_text if is_slash_cmd else self._format_mentions_in_text(clean_text, group_id=group_openid, mentions=mentions)
        window_atts = self._extract_window_attachments(d.get("attachments"))
        att_summary = self._summarize_attachments(window_atts)
        speaker_label = self.resolve_speaker_label(member, group_id=group_openid)
        if not is_slash_cmd:
            self.group_window.record_message(
                group_openid,
                member,
                display_text,
                msg_id=msg_id,
                role="user",
                attachments_summary=att_summary,
                sender_name=speaker_label,
                attachments=window_atts,
            )
        self.proactive_judge.cancel_debounce(group_openid)
        await self._route_direct_group_mention(
            d, msg_id, display_text, member, speaker_label, timestamp
        )

    @staticmethod
    def _is_control_command(text: str) -> bool:
        cmd = _extract_slash_command_name(text)
        return cmd in _CONTROL_COMMANDS if cmd else False

    async def _route_direct_group_mention(
        self,
        d: dict[str, Any],
        msg_id: str,
        display_text: str,
        member: str,
        speaker_label: str,
        timestamp: str,
    ) -> None:
        """Route a direct @-mention: control commands always bypass; busy groups consult Judge
        for followup (interrupt/redirect) vs new_topic (queue)."""
        group_openid = str(d.get("group_openid", ""))
        if self._is_control_command(display_text):
            cmd_name = _extract_slash_command_name(display_text)
            if cmd_name in ("stop", "new", "reset"):
                self.clear_recovery_for_group(
                    group_openid,
                    keep_queue=True,
                    user_stopped=True,
                    clear_agy_session=(cmd_name in ("new", "reset")),
                )
            await self._dispatch_group_to_main(
                d, msg_id, display_text, member, timestamp,
                is_proactive=False, is_control_cmd=True,
            )
            return

        active_turn = self._active_turns.get(group_openid)
        if active_turn is None:
            await self._dispatch_group_to_main(
                d, msg_id, display_text, member, timestamp, is_proactive=False
            )
            return

        await self._await_pending_group_images(group_openid)
        delivered, undelivered = self.group_window.get_judge_view(group_openid)
        current_entry = self.group_window.get_entry_by_msg_id(group_openid, msg_id)
        decision = await self.proactive_judge.evaluate_while_busy(
            group_openid,
            active_turn,
            delivered,
            undelivered,
            is_direct_mention=True,
            current_msg=current_entry or f"{speaker_label}: {display_text}",
        )
        logger.info(
            "[%s] Busy @-mention judge group=%s relation=%s conf=%.2f intent=%s degraded=%s reason=%s",
            self._log_tag, group_openid, decision.relation, decision.confidence,
            decision.intent, decision.degraded, decision.reason,
        )
        if decision.relation == "followup":
            # Anyone can interrupt when Judge determines it's a followup; monotonically add actor
            # so mixed-actor turns downgrade to least-privilege (never escalate).
            await self._cancel_inflight_agent_async(group_openid, clear_conversation=False)
            self.permissions.add_turn_actor(group_openid, member)
            await self._dispatch_group_to_main(
                d, msg_id, display_text, member, timestamp,
                is_proactive=False,
                selected_seqs=decision.relevant_seqs,
                turn_intent=decision.intent,
                turn_route=getattr(decision, "route", None),
                is_followup=True,
            )
            return

        await self._enqueue_group_turn(
            group_openid, d, msg_id, display_text, member, speaker_label, timestamp,
            intent=decision.intent,
            route=str(getattr(decision, "route", "") or ""),
        )

    async def _enqueue_group_turn(
        self,
        group_openid: str,
        d: dict[str, Any],
        msg_id: str,
        clean_text: str,
        member: str,
        speaker_label: str,
        timestamp: str,
        *,
        intent: str = "task",
        route: str = "",
    ) -> None:
        """Queue a different-topic @-mention without interrupting the active turn or consuming
        window entries yet. Merges consecutive @-mentions from the same sender."""
        q = self._queued_group_turns.setdefault(group_openid, deque())
        window_atts = self._extract_window_attachments(d.get("attachments"))
        if q and q[-1].member == member and not q[-1].is_recovery:
            prev = q[-1]
            prev.clean_text = f"{prev.clean_text}\n{clean_text}".strip() if prev.clean_text else clean_text
            prev.d = d
            prev.msg_id = msg_id
            prev.timestamp = timestamp
            if window_atts:
                prev.attachments.extend(window_atts)
            if intent == "task":
                prev.intent = "task"
            if msg_id:
                prev.merged_msg_ids.append(msg_id)
            self._save_recovery_state()
            logger.info(
                "[%s] Merged consecutive queued @-mention group=%s member=%s queue_len=%d",
                self._log_tag, group_openid, member[-6:], len(q),
            )
            return

        if len(q) >= self._MAX_QUEUE_PER_GROUP:
            dropped = q.popleft()
            logger.warning(
                "[%s] Queue full for group=%s (cap=%d); dropped oldest queued msg_id=%s",
                self._log_tag, group_openid, self._MAX_QUEUE_PER_GROUP, dropped.msg_id,
            )

        q.append(
            QueuedGroupTurn(
                group_id=group_openid,
                d=d,
                msg_id=msg_id,
                clean_text=clean_text,
                member=member,
                speaker_label=speaker_label,
                timestamp=timestamp,
                intent=intent,
                merged_msg_ids=[msg_id] if msg_id else [],
                attachments=window_atts,
                turn_actors=[member] if member else [],
                route=route,
            )
        )
        self._save_recovery_state()
        logger.info(
            "[%s] Queued different-topic @-mention group=%s member=%s msg_id=%s queue_len=%d",
            self._log_tag, group_openid, member[-6:], msg_id, len(q),
        )

        # Optional lightweight queue ack (ONLY for direct @-mentions; NEVER touches mark_idle!)
        ack_text = str(getattr(self.proactive_judge.config, "queue_ack_text", "") or "").strip()
        if ack_text:
            try:
                await self._send_group_text(group_openid, ack_text, reply_to=msg_id, force_quote=True)
            except Exception as exc:
                logger.debug("[%s] Failed to send queue ack for group=%s: %s", self._log_tag, group_openid, exc)

    async def _drain_next_queued_turn(self, group_openid: str) -> bool:
        """Pop and dispatch the next queued different-topic @-mention (or recovered turn)."""
        if self._shutting_down:
            return False
        q = self._queued_group_turns.get(group_openid)
        if not q:
            return False
        next_turn = q.popleft()
        if not q:
            self._queued_group_turns.pop(group_openid, None)
        logger.info(
            "[%s] Draining queued turn group=%s member=%s msg_id=%s recovery=%s remaining=%d",
            self._log_tag, group_openid, next_turn.member[-6:], next_turn.msg_id, next_turn.is_recovery, len(q),
        )
        await self._dispatch_group_to_main(
            next_turn.d,
            next_turn.msg_id,
            next_turn.clean_text,
            next_turn.member,
            next_turn.timestamp,
            is_proactive=next_turn.is_proactive,
            turn_intent=next_turn.intent,
            turn_route=next_turn.route or None,
            restored_actors=next_turn.turn_actors if next_turn.is_recovery else None,
            resume_attempts=next_turn.resume_attempts,
        )
        return True

    async def _run_proactive_judge(self, group_openid: str) -> None:
        await self._await_pending_group_images(group_openid)
        delivered, undelivered = self.group_window.get_judge_view(group_openid)

        # Busy path: ask Judge whether non-@ messages are a followup to the active turn
        active_turn = self._active_turns.get(group_openid)
        if active_turn is not None:
            if not undelivered:
                return
            if not (
                self.proactive_judge.effective_enabled(group_openid)
                and self.proactive_judge.effective_heat(group_openid) > 0
            ):
                return
            decision = await self.proactive_judge.evaluate_while_busy(
                group_openid,
                active_turn,
                delivered,
                undelivered,
                is_direct_mention=False,
            )
            logger.info(
                "[%s] Busy proactive judge group=%s relation=%s conf=%.2f intent=%s degraded=%s reason=%s",
                self._log_tag, group_openid, decision.relation, decision.confidence,
                decision.intent, decision.degraded, decision.reason,
            )
            if decision.relation == "followup":
                latest = self._latest_group_event.get(group_openid)
                if not latest:
                    return
                await self._cancel_inflight_agent_async(group_openid, clear_conversation=False)
                self.permissions.add_turn_actor(group_openid, latest["member"])
                await self._dispatch_group_to_main(
                    latest["d"],
                    latest["msg_id"],
                    latest["content"],
                    latest["member"],
                    latest["timestamp"],
                    is_proactive=True,
                    selected_seqs=decision.relevant_seqs,
                    turn_intent=decision.intent,
                    turn_route=getattr(decision, "route", None),
                    is_followup=True,
                )
            elif decision.relation == "new_topic" or decision.degraded:
                # Silent wait: do not interrupt, do not send ack, do not consume window;
                # re-evaluate once processing_finished fires.
                self.proactive_judge.mark_pending_recheck(group_openid)
            return

        # Idle path
        decision = await self.proactive_judge.evaluate(group_openid, delivered, undelivered)
        if decision.skipped_reason:
            logger.debug("[%s] Proactive judge skipped (%s) for group=%s", self._log_tag, decision.skipped_reason, group_openid)
            return
        logger.info(
            "[%s] Proactive judge group=%s to=%s score=%d threshold=%d intent=%s route=%s reply=%s relevant_seqs=%s reason=%s",
            self._log_tag, group_openid, decision.addressed_to, decision.score, decision.threshold,
            decision.intent, getattr(decision, "route", "quick_chat"), decision.should_reply, decision.relevant_seqs, decision.reason,
        )
        if not decision.should_reply:
            return
        latest = self._latest_group_event.get(group_openid)
        if not latest:
            return
        await self._dispatch_group_to_main(
            latest["d"],
            latest["msg_id"],
            latest["content"],
            latest["member"],
            latest["timestamp"],
            is_proactive=True,
            selected_seqs=decision.relevant_seqs,
            turn_intent=decision.intent,
            turn_route=getattr(decision, "route", None),
        )

    def _load_member_aliases(self) -> None:
        if not self._member_aliases_path.exists():
            return
        try:
            raw = json.loads(self._member_aliases_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            return
        if isinstance(raw, dict):
            for k, v in raw.items():
                ks, vs = str(k or "").strip().upper(), str(v or "").strip()
                if ks and vs:
                    self._runtime_member_aliases[ks] = vs

    def _save_member_aliases(self) -> None:
        try:
            self._member_aliases_path.parent.mkdir(parents=True, exist_ok=True)
            self._member_aliases_path.write_text(
                json.dumps(self._runtime_member_aliases, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except OSError:
            logger.warning("[%s] Failed to persist member aliases", self._log_tag, exc_info=True)

    def set_member_alias(self, member_key: str, alias: str) -> None:
        key = str(member_key or "").strip().upper()
        val = str(alias or "").strip()
        if not key or not val:
            return
        self._runtime_member_aliases[key] = val
        self._save_member_aliases()

    def delete_member_alias(self, member_key: str) -> bool:
        key = str(member_key or "").strip().upper()
        removed = self._runtime_member_aliases.pop(key, None) is not None
        if removed:
            self._save_member_aliases()
        return removed

    def list_member_aliases(self) -> dict[str, str]:
        merged = dict(self._config_member_aliases)
        merged.update(self._runtime_member_aliases)
        return merged

    def _learn_nicks_from_event(self, d: dict[str, Any], author: Any) -> None:
        """Auto-cache member_nickname / username from QQ group author & mentions."""
        if isinstance(author, dict):
            uid = str(author.get("member_openid") or author.get("id") or "").strip().upper()
            nick = str(
                author.get("member_nickname")
                or author.get("nick")
                or author.get("username")
                or ""
            ).strip()
            if uid and nick:
                self._auto_member_nicks[uid] = nick
        mentions = d.get("mentions")
        if isinstance(mentions, list):
            for m in mentions:
                if not isinstance(m, dict) or m.get("is_you") is True:
                    continue
                uid = str(m.get("member_openid") or m.get("id") or "").strip().upper()
                nick = str(
                    m.get("member_nickname")
                    or m.get("nick")
                    or m.get("username")
                    or ""
                ).strip()
                if uid and nick:
                    self._auto_member_nicks[uid] = nick

    @staticmethod
    def _is_everyone_mention_entry(m: Any) -> bool:
        """True if a ``mentions`` dict represents ``@全体成员`` / ``@everyone``."""
        if not isinstance(m, dict):
            return False
        if m.get("is_everyone") is True or m.get("mention_everyone") is True:
            return True
        for k in ("id", "member_openid", "user_openid", "bot_openid"):
            if str(m.get(k) or "").strip().lower() in ("all", "everyone"):
                return True
        for k in ("username", "nick", "member_nickname"):
            if str(m.get(k) or "").strip().lower() in ("全体成员", "everyone", "all"):
                return True
        return False

    @classmethod
    def _has_everyone_mention(cls, d: dict[str, Any], content: str, mentions: Any = None) -> bool:
        """True if this message contains ``@全体成员`` / ``<@all>`` / ``mention_everyone``."""
        if isinstance(d, dict) and (d.get("mention_everyone") is True or d.get("is_everyone") is True):
            return True
        if isinstance(mentions, list) and any(cls._is_everyone_mention_entry(m) for m in mentions):
            return True
        if content:
            if re.search(r"<@!?(?:all|everyone)>", content, re.IGNORECASE):
                return True
            if "@全体成员" in content:
                return True
        return False

    def _has_explicit_bot_mention_in_content(self, content: str, mentions: Any = None) -> bool:
        """True if *content* explicitly contains ``<@!BOT_ID>`` / ``<@BOT_ID>`` or ``@<bot_name>``."""
        if not content:
            return False
        bot_ids, bot_names = self._collect_bot_mention_identities(mentions)
        for m in re.finditer(r"<@!?([^>\s]+)>", content):
            if m.group(1).strip().lower() in bot_ids:
                return True
        for name in bot_names:
            if re.search(
                rf"(?:^|[\s\u2005\u00a0])@{re.escape(name)}(?=[\s\u2005\u00a0,，。！？!?：:]|$)",
                content,
                re.IGNORECASE,
            ):
                return True
        return False

    def _is_direct_bot_mention(self, d: dict[str, Any], content: str, mentions: Any = None) -> bool:
        """True only when the bot itself is directly @-mentioned (NOT bare ``@全体成员``)."""
        if self._has_everyone_mention(d, content, mentions):
            return self._has_explicit_bot_mention_in_content(content, mentions)
        if isinstance(mentions, list) and any(
            isinstance(m, dict) and m.get("is_you") is True and not self._is_everyone_mention_entry(m)
            for m in mentions
        ):
            return True
        return bool(self._app_id) and (f"<@!{self._app_id}>" in content or f"<@{self._app_id}>" in content)

    def _collect_bot_mention_identities(self, mentions: Any = None) -> tuple[set[str], list[str]]:
        """Collect known bot openid/app_id strings and display names for mention matching."""
        bot_ids: set[str] = set()
        if self._app_id:
            bot_ids.add(str(self._app_id).strip().lower())
        bot_names: list[str] = list(getattr(self.proactive_judge.config, "bot_names", None) or ["小诗"])
        if isinstance(mentions, list):
            for m in mentions:
                if not isinstance(m, dict) or m.get("is_you") is not True or self._is_everyone_mention_entry(m):
                    continue
                for k in ("id", "member_openid", "user_openid", "bot_openid"):
                    val = str(m.get(k) or "").strip()
                    if val and val.lower() not in ("all", "everyone"):
                        bot_ids.add(val.lower())
                for k in ("member_nickname", "nick", "username"):
                    nm = str(m.get(k) or "").strip()
                    if nm and nm not in bot_names:
                        bot_names.append(nm)
        bot_names = sorted({n for n in bot_names if n}, key=len, reverse=True)
        return bot_ids, bot_names

    def _strip_bot_mentions(
        self,
        content: str,
        mentions: Any = None,
        *,
        fallback_strip_leading: bool = False,
    ) -> str:
        """Strip ONLY leading mentions targeting this bot, preserving ``@other_member`` mentions."""
        text = (content or "").strip()
        if not text:
            return ""
        bot_ids, bot_names = self._collect_bot_mention_identities(mentions)
        original = text

        # Strip one or more leading bot mentions (<@!BOT_ID>, <@BOT_ID>, or @<bot_name>).
        while text:
            m_tag = re.match(r"^<@!?([^>\s]+)>[\s\u2005\u00a0]*", text)
            if m_tag and m_tag.group(1).strip().lower() in bot_ids:
                text = text[m_tag.end():].strip()
                continue
            matched_name = False
            for name in bot_names:
                m_name = re.match(
                    rf"^@{re.escape(name)}(?=[\s\u2005\u00a0,，。！？!?：:]|$)[\s\u2005\u00a0]*",
                    text,
                    re.IGNORECASE,
                )
                if m_name:
                    text = text[m_name.end():].strip()
                    matched_name = True
                    break
            if matched_name:
                continue
            break

        if fallback_strip_leading and text == original:
            other_ids = {
                str(m.get(k) or "").strip().lower()
                for m in (mentions if isinstance(mentions, list) else [])
                if isinstance(m, dict) and m.get("is_you") is not True
                for k in ("id", "member_openid", "user_openid")
                if m.get(k)
            }
            m_tag = re.match(r"^<@!?([^>\s]+)>[\s\u2005\u00a0]*", text)
            if m_tag and m_tag.group(1).strip().lower() not in other_ids:
                text = text[m_tag.end():].strip()
        return text

    def _format_mentions_in_text(
        self, text: str, *, group_id: Optional[str] = None, mentions: Any = None
    ) -> str:
        """Replace inline ``<@OPENID>`` mentions with ``@<nick>[id:<last6>]`` (or ``@小诗`` for bot)."""
        if not text or "<@" not in text:
            return text
        bot_ids, bot_names = self._collect_bot_mention_identities(mentions)
        primary_bot_name = (getattr(self.proactive_judge.config, "bot_names", None) or bot_names or ["小诗"])[0]
        def _repl(match: re.Match[str]) -> str:
            oid = match.group(1)
            if oid.lower() == "all":
                return "@全体成员"
            if oid.lower() in bot_ids:
                return f"@{primary_bot_name}"
            nick, _, suffix = self._resolve_speaker_parts(oid, group_id=group_id)
            return f"@{nick}[id:{suffix}]" if suffix else f"@{nick}"
        return re.sub(r"<@!?([A-Za-z0-9_-]{3,64})>", _repl, text)

    def _resolve_speaker_parts(
        self, member_openid: str, *, group_id: Optional[str] = None
    ) -> tuple[str, Optional[str], str]:
        """Return ``(nick, role, short_id)`` for a group member."""
        raw = str(member_openid or "").strip()
        if not raw:
            return "群友", None, ""
        upper = raw.upper()
        suffix = upper[-6:]
        aliases = self.list_member_aliases()
        nick = aliases.get(upper) or aliases.get(suffix) or self._auto_member_nicks.get(upper) or "群友"
        role: Optional[str] = None
        if self.permissions.is_super_admin(raw):
            role = "主人"
        elif group_id and self.permissions.is_admin(raw, group_id):
            role = "管理员"
        return nick, role, suffix

    def resolve_speaker_label(
        self, member_openid: str, *, group_id: Optional[str] = None
    ) -> str:
        """Format group member as ``<nick> [身份:<role>, id:<last6>]`` or ``<nick> [id:<last6>]``."""
        nick, role, suffix = self._resolve_speaker_parts(member_openid, group_id=group_id)
        if not suffix:
            return nick
        if role:
            return f"{nick} [身份:{role}, id:{suffix}]"
        return f"{nick} [id:{suffix}]"

    def _mark_quote_msg_id(self, msg_id: str) -> None:
        if not msg_id:
            return
        self._quote_msg_ids[msg_id] = None
        if len(self._quote_msg_ids) > 512:
            self._quote_msg_ids.pop(next(iter(self._quote_msg_ids)))

    def _mark_proactive_msg_id(self, msg_id: str) -> None:
        if not msg_id:
            return
        self._proactive_msg_ids[msg_id] = None
        if len(self._proactive_msg_ids) > 512:
            self._proactive_msg_ids.pop(next(iter(self._proactive_msg_ids)))

    async def _dispatch_group_to_main(
        self,
        d: dict[str, Any],
        msg_id: str,
        clean_text: str,
        member: str,
        timestamp: str,
        *,
        is_proactive: bool = False,
        selected_seqs: Optional[list[int]] = None,
        turn_intent: Optional[str] = None,
        turn_route: Optional[str] = None,
        is_followup: bool = False,
        is_control_cmd: bool = False,
        restored_actors: Optional[list[str]] = None,
        resume_attempts: int = 0,
    ) -> None:
        group_openid = str(d.get("group_openid", ""))
        speaker_label = self.resolve_speaker_label(member, group_id=group_openid)

        # Cancel any stale pending parallel intent task for this group
        prev_pending = self._pending_intent_tasks.pop(group_openid, None)
        if prev_pending and not prev_pending[1].done():
            prev_pending[1].cancel()

        if is_proactive:
            self._mark_proactive_msg_id(msg_id)

        forced_agy, agy_stripped = self._strip_agy_prefix(clean_text)
        if forced_agy:
            clean_text = agy_stripped or clean_text
            turn_route = "agy_task"
            turn_intent = "task"

        # Slash commands (e.g. "@小诗 /model ...") must reach Hermes gateway
        # verbatim starting with "/" so command routing triggers, and should
        # NOT consume unread sliding-window chat messages.
        is_slash_cmd = (not is_proactive) and (not forced_agy) and clean_text.startswith("/")
        direct_agy_enabled = bool(getattr(self.proactive_judge.config, "direct_agy_enabled", True))
        resolved_route: str = turn_route or "quick_chat"
        prior_context_text: str = ""
        extra_image_urls: list[str] = []
        extra_image_types: list[str] = []
        ingest_attachments = d.get("attachments")
        if is_slash_cmd:
            self._active_group_intent[group_openid] = "task"
            resolved_route = "hermes_native"
            final_text = clean_text
        else:
            await self._await_pending_group_images(group_openid)
            smart_filter = self.proactive_judge.effective_smart_context_filter(group_openid)
            resolved_intent: Optional[str] = turn_intent
            if smart_filter:
                undelivered_prior = self.group_window.peek_undelivered_prior(
                    group_openid, exclude_msg_id=msg_id
                )
                if not is_proactive:
                    if direct_agy_enabled and (turn_route is None or undelivered_prior):
                        delivered_view, _ = self.group_window.get_judge_view(group_openid)
                        route_dec = await self.proactive_judge.classify_for_dispatch(
                            group_openid,
                            delivered_view,
                            undelivered_prior,
                            speaker_label,
                            clean_text,
                        )
                        if resolved_intent is None:
                            resolved_intent = route_dec.intent
                        if turn_route is None:
                            resolved_route = route_dec.route
                        if undelivered_prior and selected_seqs is None:
                            selected_seqs = route_dec.relevant_seqs
                        elif not undelivered_prior:
                            selected_seqs = []
                    elif undelivered_prior:
                        delivered_view, _ = self.group_window.get_judge_view(group_openid)
                        resolved_intent, selected_seqs = await self.proactive_judge.classify_and_filter(
                            group_openid, delivered_view, undelivered_prior, speaker_label, clean_text
                        )
                    else:
                        selected_seqs = []
                        # Parallel zero-latency path: classify intent in background while main LLM runs!
                        self._pending_intent_tasks[group_openid] = (
                            msg_id,
                            asyncio.create_task(
                                self.proactive_judge.classify_intent(speaker_label, clean_text)
                            ),
                        )
                elif selected_seqs is None:
                    selected_seqs = self.proactive_judge._fallback_recent_seqs(undelivered_prior)
                prior_entries = self.group_window.consume_for_main(
                    group_openid, exclude_msg_id=msg_id, selected_seqs=selected_seqs
                )
                if undelivered_prior:
                    logger.info(
                        "[%s] Smart context filter (%s) group=%s intent=%s route=%s kept=%d/%d seqs=%s",
                        self._log_tag,
                        "proactive" if is_proactive else "@-mention",
                        group_openid,
                        resolved_intent or "pending",
                        resolved_route,
                        len(prior_entries),
                        len(undelivered_prior),
                        [e.seq for e in prior_entries],
                    )
            else:
                prior_entries = self.group_window.consume_for_main(group_openid, exclude_msg_id=msg_id)
                if not is_proactive:
                    if direct_agy_enabled and turn_route is None:
                        delivered_view, _ = self.group_window.get_judge_view(group_openid)
                        route_dec = await self.proactive_judge.classify_for_dispatch(
                            group_openid, delivered_view, [], speaker_label, clean_text
                        )
                        if resolved_intent is None:
                            resolved_intent = route_dec.intent
                        resolved_route = route_dec.route
                    else:
                        self._pending_intent_tasks[group_openid] = (
                            msg_id,
                            asyncio.create_task(
                                self.proactive_judge.classify_intent(speaker_label, clean_text)
                            ),
                        )

            if resolved_intent is not None:
                self._active_group_intent[group_openid] = resolved_intent
                if (not is_proactive) and resolved_intent == "task":
                    self._mark_quote_msg_id(msg_id)

            pass_images = self.proactive_judge.config.pass_images_to_main
            max_ctx_imgs = self.proactive_judge.config.max_context_images
            media_labels_by_seq: dict[int, list[str]] = {}
            if pass_images and prior_entries and max_ctx_imgs > 0:
                for entry in prior_entries:
                    if len(extra_image_urls) >= max_ctx_imgs:
                        break
                    entry_imgs: list[tuple[str, str]] = []
                    if entry.cached_images:
                        for im in entry.cached_images:
                            p = str(im.get("path") or "")
                            mt = str(im.get("media_type") or "image/jpeg")
                            if p and os.path.isfile(p):
                                entry_imgs.append((p, mt))
                    if not entry_imgs and self._has_image_attachments(entry.attachments):
                        att_res = await self._process_attachments(entry.attachments)
                        entry_imgs = list(zip(att_res["image_urls"], att_res["image_media_types"]))
                    if entry_imgs:
                        labels: list[str] = []
                        for p, mt in entry_imgs:
                            if len(extra_image_urls) >= max_ctx_imgs:
                                break
                            extra_image_urls.append(p)
                            extra_image_types.append(mt)
                            labels.append(f"[图片 #{len(extra_image_urls)}]")
                        if labels:
                            media_labels_by_seq[entry.seq] = labels

            current_body = clean_text
            current_entry = self.group_window.get_entry_by_msg_id(group_openid, msg_id)
            if current_entry and current_entry.cached_images:
                if pass_images:
                    cur_labels: list[str] = []
                    for im in current_entry.cached_images:
                        p = str(im.get("path") or "")
                        mt = str(im.get("media_type") or "image/jpeg")
                        if p and os.path.isfile(p):
                            extra_image_urls.append(p)
                            extra_image_types.append(mt)
                            cur_labels.append(f"[图片 #{len(extra_image_urls)}]")
                    if cur_labels:
                        current_body = f"{current_body} {' '.join(cur_labels)}".strip()
                        # Images already cached & attached via extra_image_urls; keep only non-image attachments.
                        if isinstance(ingest_attachments, list):
                            ingest_attachments = [
                                a for a in ingest_attachments
                                if not (
                                    isinstance(a, dict)
                                    and str(a.get("content_type") or "").strip().lower().startswith("image/")
                                )
                            ]
                else:
                    cap_parts = [
                        f"[图片: {im['caption']}]" if im.get("caption") else "[图片]"
                        for im in current_entry.cached_images
                    ]
                    current_body = f"{current_body} {' '.join(cap_parts)}".strip()
                    if isinstance(ingest_attachments, list):
                        ingest_attachments = [
                            a for a in ingest_attachments
                            if not (
                                isinstance(a, dict)
                                and str(a.get("content_type") or "").strip().lower().startswith("image/")
                            )
                        ]
            elif (not pass_images) and self._has_image_attachments(ingest_attachments):
                # Manual pass_images_to_main=False on a direct @-mention image: describe & drop raw image.
                att_res = await self._process_attachments(ingest_attachments)
                cap_parts: list[str] = []
                for p, mt in zip(att_res["image_urls"], att_res["image_media_types"]):
                    cap = await self.image_describer.describe(p, mt)
                    cap_parts.append(f"[图片: {cap}]" if cap else "[图片]")
                if cap_parts:
                    current_body = f"{current_body} {' '.join(cap_parts)}".strip()
                if isinstance(ingest_attachments, list):
                    ingest_attachments = [
                        a for a in ingest_attachments
                        if not (
                            isinstance(a, dict)
                            and str(a.get("content_type") or "").strip().lower().startswith("image/")
                        )
                    ]

            ts_str = self._parse_qq_timestamp(timestamp).astimezone().strftime("%H:%M")
            current_line = f"[{ts_str}] {speaker_label}: {current_body}" if current_body else f"[{ts_str}] {speaker_label}:"
            if prior_entries:
                prior_context_text = self.group_window.format_context_block(
                    prior_entries, media_labels_by_seq=media_labels_by_seq
                )
                final_text = f"{prior_context_text}\n---\n{current_line}"
            else:
                final_text = current_line

        if not is_control_cmd:
            window_atts = self._extract_window_attachments(d.get("attachments"))
            if is_followup:
                self.permissions.add_turn_actor(group_openid, member)
                if group_openid in self._active_turns and clean_text:
                    cur = self._active_turns[group_openid]
                    self._active_turns[group_openid] = ActiveTurnContext(
                        turn_id=cur.turn_id,
                        group_id=group_openid,
                        msg_id=msg_id or cur.msg_id,
                        speaker_id=cur.speaker_id or member,
                        speaker_label=cur.speaker_label,
                        trigger_text=f"{cur.trigger_text}\n[补充/{speaker_label}] {clean_text}".strip(),
                        intent=turn_intent or cur.intent,
                        is_proactive=cur.is_proactive,
                        started_at=cur.started_at,
                    )
                meta = self._active_turn_meta.setdefault(
                    group_openid,
                    {"timestamp": timestamp, "attachments": [], "reply_delivered": False, "resume_attempts": 0},
                )
                if window_atts:
                    meta["attachments"] = list(meta.get("attachments") or []) + window_atts
            else:
                if restored_actors:
                    self.permissions.restore_turn_actors(group_openid, restored_actors)
                else:
                    self.permissions.reset_turn_actors(group_openid, member)
                self._active_turns[group_openid] = ActiveTurnContext(
                    turn_id=uuid.uuid4().hex[:10],
                    group_id=group_openid,
                    msg_id=msg_id,
                    speaker_id=member,
                    speaker_label=speaker_label,
                    trigger_text=clean_text,
                    intent=turn_intent or self._active_group_intent.get(group_openid, "task"),
                    is_proactive=is_proactive,
                )
                self._active_turn_meta[group_openid] = {
                    "timestamp": timestamp,
                    "attachments": window_atts,
                    "reply_delivered": False,
                    "resume_attempts": int(resume_attempts),
                }
            self.proactive_judge.mark_busy(group_openid)
            self._save_recovery_state()

        # Route enforcement when direct_agy_enabled is active on non-command group messages
        if direct_agy_enabled and (not is_slash_cmd) and (not is_control_cmd):
            actors = self.permissions.get_turn_actors(group_openid)
            is_pure_admin = self.permissions.effective_actors_are_admin(group_openid, actors)

            if resolved_route == "hermes_native":
                if is_pure_admin:
                    self.set_turn_tool_mode(group_openid, "full")
                    logger.info("[%s] Dispatch route=hermes_native (full) group=%s", self._log_tag, group_openid)
                else:
                    resolved_route = "quick_chat"
                    self.set_turn_tool_mode(group_openid, "none")
                    logger.info(
                        "[%s] Downgraded route=hermes_native -> quick_chat (non-admin/mixed actors) group=%s",
                        self._log_tag, group_openid,
                    )
            elif resolved_route == "agy_task":
                # Resolve any remaining raw image attachments so AGY reads them directly
                # without triggering main-model vision_analyze.
                agy_image_paths = list(extra_image_urls)
                agy_image_types = list(extra_image_types)
                non_image_attachments = ingest_attachments
                if self._has_image_attachments(ingest_attachments):
                    att_res = await self._process_attachments(ingest_attachments)
                    att_urls = list(att_res.get("image_urls") or ())
                    att_types = list(att_res.get("image_media_types") or ())
                    for idx_img, p in enumerate(att_urls):
                        if p and p not in agy_image_paths:
                            agy_image_paths.append(p)
                            agy_image_types.append(
                                att_types[idx_img] if idx_img < len(att_types) else "image/jpeg"
                            )
                    if isinstance(ingest_attachments, list):
                        non_image_attachments = [
                            a for a in ingest_attachments
                            if not (
                                isinstance(a, dict)
                                and str(a.get("content_type") or "").strip().lower().startswith("image/")
                            )
                        ]
                agy_prompt_text = (
                    self._active_turns[group_openid].trigger_text
                    if is_followup and group_openid in self._active_turns
                    else clean_text
                )
                logger.info(
                    "[%s] Dispatch route=agy_task group=%s pure_admin=%s images=%d followup=%s",
                    self._log_tag, group_openid, is_pure_admin, len(agy_image_paths), is_followup,
                )
                coro = self._run_agy_and_polish(
                    d=d,
                    group_openid=group_openid,
                    msg_id=msg_id,
                    member=member,
                    speaker_label=speaker_label,
                    timestamp=timestamp,
                    agy_user_text=agy_prompt_text,
                    prior_context_text=prior_context_text,
                    final_text=final_text,
                    agy_image_paths=agy_image_paths,
                    agy_image_types=agy_image_types,
                    non_image_attachments=non_image_attachments,
                    is_pure_admin=is_pure_admin,
                    is_followup=is_followup,
                )
                task = self._create_task(coro)
                if task is not None:
                    self._agy_tasks[group_openid] = task
                else:
                    await coro
                return
            else:
                self.set_turn_tool_mode(group_openid, "none")
                logger.info("[%s] Dispatch route=quick_chat (tools=none) group=%s", self._log_tag, group_openid)
        else:
            self.set_turn_tool_mode(group_openid, "full")

        try:
            await self._ingest(
                d, msg_id, final_text, ingest_attachments, timestamp,
                chat_id=group_openid, qq_chat_type="group", user_id=member, chat_type="group",
                extra_image_urls=extra_image_urls, extra_image_media_types=extra_image_types,
                channel_prompt=None if is_slash_cmd else _QQ_GROUP_CHANNEL_PROMPT,
            )
        except Exception:
            if not is_control_cmd and not is_followup:
                self._active_turns.pop(group_openid, None)
                self._active_turn_meta.pop(group_openid, None)
                self.clear_turn_tool_mode(group_openid)
                self.proactive_judge.mark_idle(group_openid)
                self.permissions.clear_turn_actors(group_openid)
                self._save_recovery_state()
            raise

    async def _run_agy_and_polish(
        self,
        *,
        d: dict[str, Any],
        group_openid: str,
        msg_id: str,
        member: str,
        speaker_label: str,
        timestamp: str,
        agy_user_text: str,
        prior_context_text: str,
        final_text: str,
        agy_image_paths: list[str],
        agy_image_types: Optional[list[str]] = None,
        non_image_attachments: Any,
        is_pure_admin: bool,
        is_followup: bool,
    ) -> None:
        """Run ``AgyRunner`` asynchronously, then polish via main persona with ``tools=none``."""
        cfg = self.proactive_judge.config
        timeout_s = float(getattr(cfg, "direct_agy_timeout_seconds", 600.0))
        admin_use_host = bool(getattr(cfg, "direct_agy_admin_use_host", False))
        polish_with_main = bool(getattr(cfg, "direct_agy_polish_with_main", True))

        try:
            res: AgentRunResult = await self._agent_runner.run(
                group_openid,
                agy_user_text,
                speaker_label=speaker_label,
                prior_context=prior_context_text,
                image_paths=agy_image_paths,
                is_pure_admin=is_pure_admin,
                admin_use_host=admin_use_host,
                timeout_seconds=timeout_s,
                resume=True,
            )
        except asyncio.CancelledError:
            logger.info("[%s] External agent task cancelled for group=%s backend=%s", self._log_tag, group_openid, self._agent_runner.backend_name)
            return
        except Exception as exc:
            logger.warning("[%s] External agent task raised for group=%s backend=%s: %s", self._log_tag, group_openid, self._agent_runner.backend_name, exc, exc_info=True)
            res = AgentRunResult(ok=False, error=str(exc), backend=self._agent_runner.backend_name)
        finally:
            cur_task = asyncio.current_task()
            if self._agy_tasks.get(group_openid) is cur_task:
                self._agy_tasks.pop(group_openid, None)

        if self._shutting_down:
            return
        if res.cancelled:
            # Safety net: if no replacement AGY task took over and this cancelled turn is still
            # the group's active turn, release the busy lock so the group can never wedge permanently.
            active_turn = self._active_turns.get(group_openid)
            still_owner = (
                group_openid not in self._agy_tasks
                and active_turn is not None
                and active_turn.msg_id == msg_id
            )
            if still_owner:
                logger.info(
                    "[%s] Releasing busy state after orphaned AGY cancellation group=%s msg_id=%s",
                    self._log_tag, group_openid, msg_id,
                )
                self._active_turns.pop(group_openid, None)
                self._active_turn_meta.pop(group_openid, None)
                self.clear_turn_tool_mode(group_openid)
                self.proactive_judge.mark_idle(group_openid)
                self.permissions.clear_turn_actors(group_openid)
                self._save_recovery_state()
                await self._drain_next_queued_turn(group_openid)
            return

        if not polish_with_main:
            reply_body = res.text if res.ok and res.text else f"刚才查询没成功（{res.error or '未知原因'}），待会再试试吧。"
            try:
                await self._send_group_text(group_openid, reply_body, reply_to=msg_id)
            finally:
                await self.processing_finished(group_openid, msg_id, "success")
            return

        if res.ok and res.text:
            self.record_subagent_result(
                group_openid,
                goal=agy_user_text,
                status="completed",
                result=res.text,
                backend=self._agent_runner.backend_name,
            )
            fallback_img_urls: list[str] = []
            fallback_img_types: list[str] = []
        else:
            self.record_subagent_result(
                group_openid,
                goal=agy_user_text,
                status="failed",
                error=res.error or "暂未查到相关实时数据",
                backend=self._agent_runner.backend_name,
            )
            # If the external agent failed and the user attached image(s), pass them through
            # to the main model as a fallback so Xiaoshi can still inspect the image directly.
            fallback_img_urls = list(agy_image_paths)
            fallback_img_types = (
                list(agy_image_types)
                if agy_image_types and len(agy_image_types) == len(agy_image_paths)
                else ["image/jpeg"] * len(agy_image_paths)
            )
        self.set_turn_tool_mode(group_openid, "none")

        try:
            await self._ingest(
                d, msg_id, final_text, non_image_attachments, timestamp,
                chat_id=group_openid, qq_chat_type="group", user_id=member, chat_type="group",
                extra_image_urls=fallback_img_urls, extra_image_media_types=fallback_img_types,
                channel_prompt=_QQ_GROUP_CHANNEL_PROMPT,
            )
        except Exception:
            logger.warning("[%s] Failed to ingest AGY polish turn for group=%s", self._log_tag, group_openid, exc_info=True)
            self._active_turns.pop(group_openid, None)
            self._active_turn_meta.pop(group_openid, None)
            self.clear_turn_tool_mode(group_openid)
            self.proactive_judge.mark_idle(group_openid)
            self.permissions.clear_turn_actors(group_openid)
            self._save_recovery_state()
            await self._drain_next_queued_turn(group_openid)

    async def _handle_guild_message(self, d, msg_id, content, author, timestamp) -> None:
        channel_id = str(d.get("channel_id", ""))
        if not channel_id:
            return
        # group_policy ACL — guild channels are group-like; without it any guild
        # member could bypass the allowlist.
        guild_id = str(d.get("guild_id", ""))
        author_id = str(author.get("id", ""))
        if not self._is_group_allowed(guild_id or channel_id, author_id):
            logger.debug("[%s] Guild message blocked by ACL: channel=%s user=%s", self._log_tag, channel_id, author_id)
            return

        member = d.get("member") if isinstance(d.get("member"), dict) else {}
        nick = str(member.get("nick", "")) or str(author.get("username", ""))
        await self._ingest(
            d, msg_id, content, d.get("attachments"), timestamp,
            chat_id=channel_id, qq_chat_type="guild", user_id=author_id, user_name=nick or None, chat_type="group",
            is_bot=bool(author.get("bot")))

    async def _handle_dm_message(self, d, msg_id, content, author, timestamp) -> None:
        guild_id = str(d.get("guild_id", ""))
        if not guild_id:
            return
        # dm_policy ACL — without it any guild member could bypass the allowlist via DM.
        author_id = str(author.get("id", ""))
        if not self._is_dm_intake_allowed(author_id):
            logger.debug("[%s] Guild DM blocked by ACL: guild=%s user=%s", self._log_tag, guild_id, author_id)
            return
        await self._ingest(
            d, msg_id, content, d.get("attachments"), timestamp,
            chat_id=guild_id, qq_chat_type="dm", user_id=author_id, chat_type="dm",
            is_bot=bool(author.get("bot")))

    _INBOUND_HANDLERS = {
        "C2C_MESSAGE_CREATE": "_handle_c2c_message",
        "GROUP_AT_MESSAGE_CREATE": "_handle_group_message",
        "GROUP_MESSAGE_CREATE": "_handle_group_all_message",
        "GUILD_MESSAGE_CREATE": "_handle_guild_message",
        "GUILD_AT_MESSAGE_CREATE": "_handle_guild_message",
        "DIRECT_MESSAGE_CREATE": "_handle_dm_message"}

    # ── Shared inbound pipeline (all four message kinds) ──

    @staticmethod
    def _append_block(text: str, block: str) -> str:
        """Append *block* to *text* after a blank line (or return block alone if text is blank)."""
        return (text + "\n\n" + block).strip() if text.strip() else block

    async def _ingest(
        self, d: dict[str, Any], msg_id: str, content: str, attachments: Any, timestamp: str, *,
        chat_id: str, qq_chat_type: str, verbose: bool = False,
        extra_image_urls: Optional[list[str]] = None,
        extra_image_media_types: Optional[list[str]] = None,
        channel_prompt: Optional[str] = None,
        **source_kwargs: Any) -> None:
        """Shared inbound tail: fold attachment transcripts/file info and quoted context
        into the text, drop empty events, remember the QQ chat kind and dispatch."""
        att = await self._process_attachments(attachments)
        text = content
        voice_transcripts = att["voice_transcripts"]
        if voice_transcripts:
            text = self._append_block(text, "\n".join(voice_transcripts))
        if att["attachment_info"]:
            text = self._append_block(text, att["attachment_info"])
        image_urls = list(extra_image_urls or []) + list(att["image_urls"])
        image_media_types = list(extra_image_media_types or []) + list(att["image_media_types"])
        if verbose:
            logger.info("[%s] After processing: images=%d, voice=%d", self._log_tag, len(image_urls), len(voice_transcripts))

        quoted = await self._process_quoted_context(d)
        text = self._merge_quote_into(text, quoted["quote_block"])
        if quoted["image_urls"]:
            image_urls = image_urls + quoted["image_urls"]
            image_media_types = image_media_types + quoted["image_media_types"]
        if not text.strip() and not image_urls:
            return

        self._chat_type_map[chat_id] = qq_chat_type
        media_items = tuple(
            Attachment(path=p, mime_type=mt)
            for p, mt in zip(image_urls, image_media_types)
        )
        kind = self._detect_message_kind(image_urls, image_media_types)
        inbound = Inbound(
            chat_id=chat_id,
            user_id=str(source_kwargs.get("user_id") or ""),
            text=text,
            message_id=msg_id,
            chat_type=str(source_kwargs.get("chat_type") or "dm"),  # type: ignore[arg-type]
            user_name=source_kwargs.get("user_name"),
            is_bot=bool(source_kwargs.get("is_bot", False)),
            media=media_items,
            kind=kind,  # type: ignore[arg-type]
            channel_prompt=channel_prompt,
        )
        await self._dispatch_inbound(inbound)

    # ── Quoted-message handling ──

    async def _process_quoted_context(self, d: dict[str, Any]) -> dict[str, Any]:
        """Process the quoted message a user is replying to (``message_type == 103``;
        referenced content + attachments live in ``msg_elements``). Quoted attachments
        go through _process_attachments so quoted voice gets STT and quoted images are
        cached identically. Returns ``{"quote_block", "image_urls", "image_media_types"}``;
        quote_block is "" when nothing is quoted."""
        empty = {"quote_block": "", "image_urls": [], "image_media_types": []}
        try:
            is_quote = int(d.get("message_type", 0) or 0) == 103
        except (TypeError, ValueError):
            is_quote = False
        elements = d.get("msg_elements")
        if not is_quote or not isinstance(elements, list) or not elements:
            return empty

        elements = [e for e in elements if isinstance(e, dict)]
        quoted_text_parts = [t for t in (str(e.get("content", "")).strip() for e in elements) if t]
        all_attachments = [
            a for e in elements if isinstance(e.get("attachments"), list) for a in e["attachments"] if isinstance(a, dict)]
        att_result = await self._process_attachments(all_attachments)
        quoted_images = att_result.get("image_urls") or []

        lines: list[str] = [" ".join(quoted_text_parts)] if quoted_text_parts else []
        lines.extend(att_result.get("voice_transcripts") or [])
        if att_result.get("attachment_info"):
            lines.append(att_result["attachment_info"])
        if not lines and not quoted_images:
            return empty
        # Images-only quote still gets a marker so the LLM knows context was referenced.
        return {
            "quote_block": "[Quoted message]:\n" + "\n".join(lines) if lines else "[Quoted message]: (image)",
            "image_urls": quoted_images,
            "image_media_types": att_result.get("image_media_types") or []}

    @staticmethod
    def _merge_quote_into(text: str, quote_block: str) -> str:
        """Prepend ``quote_block`` to *text*, separated by a blank line."""
        if not quote_block:
            return text
        return f"{quote_block}\n\n{text}".strip() if text.strip() else quote_block

    # ── Attachment processing ──

    @staticmethod
    def _detect_message_kind(media_urls: list, media_types: list) -> str:
        if not media_urls:
            return "text"
        if not media_types:
            return "photo"
        first_type = media_types[0].lower()
        if "audio" in first_type or "voice" in first_type or "silk" in first_type:
            return "voice"
        if "video" in first_type:
            return "video"
        if "image" in first_type or "photo" in first_type:
            return "photo"
        logger.debug("Unknown media content_type '%s', defaulting to text", first_type)
        return "text"

    async def _process_attachments(self, attachments: Any) -> dict[str, Any]:
        """Process inbound attachments uniformly. Returns ``{"image_urls",
        "image_media_types", "voice_transcripts", "attachment_info"}`` (cached image
        paths + MIME types, "[Voice] ..." transcripts, text description of other files)."""
        image_urls: list[str] = []
        image_media_types: list[str] = []
        voice_transcripts: list[str] = []
        other_attachments: list[str] = []

        for att in attachments if isinstance(attachments, list) else ():
            if not isinstance(att, dict):
                continue
            ct = str(att.get("content_type", "")).strip().lower()
            url = str(att.get("url", "")).strip()
            filename = str(att.get("filename", ""))
            if not url:
                continue
            if url.startswith("//"):
                url = f"https:{url}"
            logger.debug(
                "[%s] Processing attachment: content_type=%s, url=%s, filename=%s",
                self._log_tag, ct, url[:80], filename)

            if self._is_voice_content_type(ct, filename):
                asr_refer, wav_url = (self._opt_str(att.get(k)) for k in ("asr_refer_text", "voice_wav_url"))
                transcript = await self._stt_voice_attachment(
                    url, ct, filename, asr_refer_text=asr_refer, voice_wav_url=wav_url)
                if transcript:
                    voice_transcripts.append(f"[Voice] {transcript}")
                    logger.debug("[%s] Voice transcript: %s", self._log_tag, transcript)
                else:
                    logger.warning("[%s] Voice STT failed (url_len=%d)", self._log_tag, len(url))
                    logger.debug("[%s] Voice STT failed for %s", self._log_tag, url[:60])
                    voice_transcripts.append("[Voice] [语音识别失败]")
                continue

            is_image = ct.startswith("image/")
            try:
                cached_path = await self._download_and_cache(url, ct, filename)
            except Exception as exc:
                logger.debug("[%s] Failed to cache %s: %s", self._log_tag, "image" if is_image else "attachment", exc)
                continue
            if not cached_path:
                continue
            if not is_image:
                label = "video" if ct.startswith("video/") else "file"
                other_attachments.append(f"[{label}: {filename or ct} ({cached_path})]")
            elif os.path.isfile(cached_path):
                image_urls.append(cached_path)
                image_media_types.append(ct or "image/jpeg")
            else:
                logger.warning("[%s] Cached image path does not exist: %s", self._log_tag, cached_path)

        return {
            "image_urls": image_urls,
            "image_media_types": image_media_types,
            "voice_transcripts": voice_transcripts,
            "attachment_info": "\n".join(other_attachments)}

    @staticmethod
    def _opt_str(value: Any) -> Optional[str]:
        return (value.strip() if isinstance(value, str) else "") or None

    async def _download_and_cache(self, url: str, content_type: str, original_name: str = "") -> Optional[str]:
        """Download a URL and cache it locally (``original_name`` falls back to the URL basename)."""
        from tools.url_safety import is_safe_url

        if not is_safe_url(url):
            raise ValueError(f"Blocked unsafe URL: {url[:80]}")
        if not self._http_client:
            return None
        try:
            resp = await self._http_client.get(url, timeout=30.0, headers=self._qq_media_headers())
            resp.raise_for_status()
            data = resp.content
        except Exception as exc:
            logger.debug("[%s] Download failed for %s: %s", self._log_tag, url[:80], exc)
            return None

        if content_type.startswith("image/"):
            # Historical qqbot mapping: trust mimetypes' guess (never the shared table), fall back to .jpg.
            ext = mimetypes.guess_extension(content_type.split(";")[0].strip().lower()) or ".jpg"
            return await cache_image_from_bytes_async(data, ext)
        if content_type == "voice" or content_type.startswith("audio/"):
            # QQ voice is usually .amr/.silk — convert to .wav for STT engines.
            return await self._convert_audio_to_wav(data, url)
        filename = original_name or Path(urlparse(url).path).name or "qq_attachment"
        return await cache_document_from_bytes_async(data, filename)

    @staticmethod
    def _is_voice_content_type(content_type: str, filename: str) -> bool:
        ct = content_type.strip().lower()
        if ct == "voice" or ct.startswith("audio/"):
            return True
        # content_type="file" is an explicit upload: never route .wav/.mp3 files into STT.
        if ct == "file":
            return False
        return filename.strip().lower().endswith(_VOICE_EXTENSIONS)

    def _qq_media_headers(self) -> dict[str, str]:
        """Authorization header for QQ multimedia CDN downloads (required, else non-200)."""
        return {"Authorization": f"QQBot {self._access_token}"} if self._access_token else {}

    async def _stt_voice_attachment(
        self, url: str, content_type: str, filename: str, *, asr_refer_text: Optional[str] = None,
        voice_wav_url: Optional[str] = None) -> Optional[str]:
        """Transcribe a voice attachment. Priority: QQ's free ``asr_refer_text`` →
        STT on ``voice_wav_url`` (pre-converted WAV, no SILK decode) → STT on the
        original URL (SILK→WAV). Returns the transcript or None."""
        if asr_refer_text:
            logger.debug("[%s] STT: using QQ asr_refer_text: %r", self._log_tag, asr_refer_text[:100])
            return asr_refer_text

        is_pre_wav = bool(voice_wav_url)
        download_url = url
        if is_pre_wav:
            download_url = f"https:{voice_wav_url}" if voice_wav_url.startswith("//") else voice_wav_url
            logger.debug("[%s] STT: using voice_wav_url (pre-converted WAV)", self._log_tag)

        from tools.url_safety import is_safe_url
        if not is_safe_url(download_url):
            logger.warning("[QQ] STT blocked unsafe URL: %s", download_url[:80])
            return None

        try:
            if not self._http_client:
                logger.warning("[%s] STT: no HTTP client", self._log_tag)
                return None
            download_headers = self._qq_media_headers()  # QQ CDN requires Authorization
            logger.debug(
                "[%s] STT: downloading voice from %s (pre_wav=%s, headers=%s)",
                self._log_tag, download_url[:80], is_pre_wav, bool(download_headers))
            resp = await self._http_client.get(
                download_url, timeout=30.0, headers=download_headers, follow_redirects=True)
            resp.raise_for_status()
            audio_data = resp.content
            logger.debug(
                "[%s] STT: downloaded %d bytes, content_type=%s",
                self._log_tag, len(audio_data), resp.headers.get("content-type", "unknown"))
            if len(audio_data) < 10:
                logger.warning("[%s] STT: downloaded data too small (%d bytes), skipping", self._log_tag, len(audio_data))
                return None

            if is_pre_wav:
                wav_path = self._write_temp(audio_data, ".wav")
                logger.debug("[%s] STT: using pre-converted WAV directly (%d bytes)", self._log_tag, len(audio_data))
            else:
                logger.debug("[%s] STT: converting to wav, filename=%r", self._log_tag, filename)
                wav_path = await self._convert_audio_to_wav_file(audio_data, filename)
                if not wav_path or not Path(wav_path).exists():
                    logger.warning("[%s] STT: ffmpeg conversion produced no output", self._log_tag)
                    return None

            logger.debug("[%s] STT: calling ASR on %s", self._log_tag, wav_path)
            try:
                transcript = await self._call_stt(wav_path)
            finally:
                self._unlink_quiet(wav_path)
            if transcript:
                logger.debug("[%s] STT success: %r", self._log_tag, transcript[:100])
            else:
                logger.warning("[%s] STT: ASR returned empty transcript", self._log_tag)
            return transcript
        except (OSError, httpx.HTTPStatusError, httpx.TransportError) as exc:
            # httpx puts the full download URL (signed query included) in the exception text.
            status = getattr(getattr(exc, "response", None), "status_code", None)
            logger.warning("[%s] STT failed for voice attachment: %s (status=%s)", self._log_tag, type(exc).__name__, status)
            logger.debug("[%s] STT failure detail: %s", self._log_tag, exc)
            return None

    @staticmethod
    def _write_temp(data: bytes, suffix: str) -> str:
        """Write *data* to a persistent NamedTemporaryFile and return its path."""
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            return tmp.name

    @staticmethod
    def _unlink_quiet(path: str) -> None:
        with contextlib.suppress(OSError):
            os.unlink(path)

    @staticmethod
    def _wav_ok(wav_path: str) -> bool:
        """True when *wav_path* exists and holds more than a bare 44-byte header."""
        return Path(wav_path).exists() and Path(wav_path).stat().st_size > 44

    @classmethod
    def _temp_pair(cls, audio_data: bytes, ext: str) -> tuple[str, str]:
        """Write *audio_data* to a temp ``<x>{ext}`` and return ``(src_path, sibling .wav path)``."""
        src_path = cls._write_temp(audio_data, ext)
        return src_path, src_path.rsplit(".", 1)[0] + ".wav"

    async def _convert_audio_to_wav_file(self, audio_data: bytes, filename: str) -> Optional[str]:
        """Convert audio bytes to a temp .wav: pilk (SILK, which ffmpeg can't decode)
        → ffmpeg → raw-PCM last resort. Returns the wav path or None."""
        ext = Path(filename).suffix.lower() or self._guess_ext_from_data(audio_data)
        logger.info(
            "[%s] STT: audio_data size=%d, ext=%r, first_20_bytes=%r",
            self._log_tag, len(audio_data), ext, audio_data[:20])
        src_path, wav_path = self._temp_pair(audio_data, ext)
        result = (
            await self._convert_silk_to_wav(src_path, wav_path)
            or await self._convert_ffmpeg_to_wav(src_path, wav_path)
            or await self._convert_raw_to_wav(audio_data, wav_path))
        self._unlink_quiet(src_path)
        return result

    _MAGIC_EXTS = (
        (b"#!SILK", ".silk"), (b"\x02!", ".silk"), (b"RIFF", ".wav"), (b"fLaC", ".flac"),
        (b"\xff\xfb", ".mp3"), (b"\xff\xf3", ".mp3"), (b"\xff\xf2", ".mp3"),
        (b"\x30\x26\xb2\x75", ".ogg"), (b"\x4f\x67\x67\x53", ".ogg"))

    @classmethod
    def _guess_ext_from_data(cls, data: bytes) -> str:
        """Guess file extension from magic bytes (unknown → .amr, QQ's most common)."""
        return next((ext for magic, ext in cls._MAGIC_EXTS if data.startswith(magic)), ".amr")

    @classmethod
    def _looks_like_silk(cls, data: bytes) -> bool:
        return cls._guess_ext_from_data(data) == ".silk"

    async def _convert_silk_to_wav(self, src_path: str, wav_path: str) -> Optional[str]:
        """Convert to WAV with pilk: as-is first, then copied to .silk (pilk checks the extension)."""
        try:
            import pilk
        except ImportError:
            logger.warning("[%s] pilk not installed — cannot decode SILK audio. Run: "
                           f"{install_hint('silk')}", self._log_tag)
            return None

        silk_path = src_path.rsplit(".", 1)[0] + ".silk"
        try:
            for path, label, how in ((src_path, "", "direct"), (silk_path, " (as .silk)", ".silk")):
                try:
                    if path == silk_path:
                        import shutil

                        shutil.copy2(src_path, silk_path)
                    pilk.silk_to_wav(path, wav_path, rate=16000)
                    if self._wav_ok(wav_path):
                        logger.debug(
                            "[%s] pilk converted %s%s to wav (%d bytes)",
                            self._log_tag, Path(src_path).name, label, Path(wav_path).stat().st_size)
                        return wav_path
                except Exception as exc:
                    logger.debug("[%s] pilk %s conversion failed: %s", self._log_tag, how, exc)
        finally:
            self._unlink_quiet(silk_path)
        return None

    async def _convert_raw_to_wav(self, audio_data: bytes, wav_path: str) -> Optional[str]:
        """Last resort: wrap bytes as raw PCM 16-bit mono 16kHz WAV (garbage if not
        PCM, but the ASR engine returns empty instead of crashing)."""
        try:
            import wave

            with wave.open(wav_path, "w") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(audio_data)
            return wav_path
        except Exception as exc:
            logger.debug("[%s] raw PCM fallback failed: %s", self._log_tag, exc)
            return None

    async def _convert_ffmpeg_to_wav(self, src_path: str, wav_path: str) -> Optional[str]:
        try:
            proc = await asyncio.create_subprocess_exec(
                "ffmpeg", "-y", "-i", src_path, "-ar", "16000", "-ac", "1", wav_path,
                stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
            await asyncio.wait_for(proc.wait(), timeout=30)
            if proc.returncode != 0:
                stderr = await proc.stderr.read() if proc.stderr else b""
                logger.warning(
                    "[%s] ffmpeg failed for %s: %s",
                    self._log_tag, Path(src_path).name, stderr[:200].decode(errors="replace"))
                return None
        except (TimeoutError, FileNotFoundError) as exc:
            logger.warning("[%s] ffmpeg conversion error: %s", self._log_tag, exc)
            return None

        if not self._wav_ok(wav_path):
            logger.warning("[%s] ffmpeg produced no/small output for %s", self._log_tag, Path(src_path).name)
            return None
        logger.debug(
            "[%s] ffmpeg converted %s to wav (%d bytes)",
            self._log_tag, Path(src_path).name, Path(wav_path).stat().st_size)
        return wav_path

    def _resolve_stt_config(self) -> Optional[dict[str, Any]]:
        """Resolve STT backend: ``extra["stt"]`` config first, then ``QQ_STT_*`` env
        vars; None when unconfigured (QQ's built-in ASR still works). ``timeout`` (seconds,
        default 60) follows the shared STT client default so a self-hosted model's cold start
        is not cut off at 30s (#112939)."""
        stt_cfg = _thaw_extra((getattr(self, "_extra", None) or getattr(self.config, "extra", None) or {}).get("stt"))
        if isinstance(stt_cfg, Mapping) and stt_cfg.get("enabled") is not False:
            base_url = stt_cfg.get("baseUrl") or stt_cfg.get("base_url", "")
            api_key = stt_cfg.get("apiKey") or stt_cfg.get("api_key", "")
            model = stt_cfg.get("model", "")
            timeout = _config_number(stt_cfg, "timeout", DEFAULT_STT_TIMEOUT)
            if base_url and api_key:
                return {"base_url": base_url.rstrip("/"), "api_key": api_key, "model": model or "whisper-1",
                        "timeout": timeout}
            if api_key:  # provider-only config
                provider = stt_cfg.get("provider", "zai")
                base_url = _STT_PROVIDER_BASE_URLS.get(provider, "")
                if base_url:
                    default_model = "glm-asr" if provider in {"zai", "glm"} else "whisper-1"
                    return {"base_url": base_url, "api_key": api_key, "model": model or default_model,
                            "timeout": timeout}

        qq_stt_key = _resolve_qq_secret("QQ_STT_API_KEY", "")
        if qq_stt_key:
            base_url = _resolve_qq_secret("QQ_STT_BASE_URL", _STT_PROVIDER_BASE_URLS["zai"])
            model = _resolve_qq_secret("QQ_STT_MODEL", "glm-asr")
            return {"base_url": base_url.rstrip("/"), "api_key": qq_stt_key, "model": model,
                    "timeout": DEFAULT_STT_TIMEOUT}
        return None

    async def _call_stt(self, wav_path: str) -> Optional[str]:
        """Transcribe a wav via an OpenAI-compatible STT API; None if unconfigured/failed."""
        stt_cfg = self._resolve_stt_config()
        if not stt_cfg:
            logger.warning("[%s] STT not configured (no stt config or QQ_STT_API_KEY)", self._log_tag)
            return None

        base_url, api_key, model = stt_cfg["base_url"], stt_cfg["api_key"], stt_cfg["model"]
        try:
            with open(wav_path, "rb") as f:  # noqa: ASYNC230 -- file handle is streamed to the upload; a local open() is non-blocking in practice
                resp = await self._http_client.post(
                    f"{base_url}/audio/transcriptions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    files={"file": (Path(wav_path).name, f, "audio/wav")},
                    data={"model": model},
                    timeout=stt_cfg["timeout"])
            resp.raise_for_status()
            result = resp.json()
            # Zhipu/GLM: {"choices": [{"message": {"content": ...}}]}; OpenAI/Whisper: {"text": ...}
            choices = result.get("choices", [])
            content = choices[0].get("message", {}).get("content", "") if choices else ""
            return content.strip() or result.get("text", "").strip() or None
        except (OSError, httpx.HTTPStatusError) as exc:
            logger.warning("[%s] STT API call failed (model=%s, base=%s): %s", self._log_tag, model, base_url[:50], exc)
            return None

    async def _convert_audio_to_wav(self, audio_data: bytes, source_url: str) -> Optional[str]:
        """Convert audio bytes to .wav (pilk for SILK, else ffmpeg) and cache the result;
        on conversion failure the original bytes are cached as ``qq_voice<ext>``."""
        ext = Path(urlparse(source_url).path).suffix.lower()
        if ext not in _AUDIO_URL_EXTENSIONS:
            ext = self._guess_ext_from_data(audio_data)
        src_path, wav_path = self._temp_pair(audio_data, ext)
        is_silk = ext == ".silk" or self._looks_like_silk(audio_data)
        convert = self._convert_silk_to_wav if is_silk else self._convert_ffmpeg_to_wav
        try:
            if not await convert(src_path, wav_path):
                logger.warning("[%s] audio conversion failed for %s (format=%s)", self._log_tag, source_url[:60], ext)
                return await cache_document_from_bytes_async(audio_data, f"qq_voice{ext}")
        except Exception:
            return await cache_document_from_bytes_async(audio_data, f"qq_voice{ext}")
        finally:
            self._unlink_quiet(src_path)

        try:
            wav_data = Path(wav_path).read_bytes()
            os.unlink(wav_path)
            return await cache_document_from_bytes_async(wav_data, "qq_voice.wav")
        except Exception as exc:
            logger.debug("[%s] Failed to read converted wav: %s", self._log_tag, exc)
            return None

    # ── Outbound messaging — REST API ──

    def _require_http_client(self) -> httpx.AsyncClient:
        if not self._http_client:
            raise RuntimeError("HTTP client not initialized — not connected?")
        return self._http_client

    async def _api_request(
        self, method: str, path: str, body: Optional[dict[str, Any]] = None, timeout: float = DEFAULT_API_TIMEOUT,
    ) -> dict[str, Any]:
        client = self._require_http_client()
        headers = await self._auth_headers()
        try:
            resp = await client.request(method, f"{API_BASE}{path}", headers=headers, json=body, timeout=timeout)
            data = resp.json() if resp.content else {}  # DELETE (message recall) succeeds with an empty body
            if resp.status_code >= 400:
                qq_code = data.get("code")
                code_info = f" (QQ code {qq_code})" if qq_code is not None else ""
                raise RuntimeError(
                    f"QQ Bot API error [{resp.status_code}] {path}{code_info}: {data.get('message', data)}")
            return data
        except httpx.TimeoutException as exc:
            raise RuntimeError(f"QQ Bot API timeout [{path}]: {exc}") from exc

    async def _auth_headers(self) -> dict[str, str]:
        """JSON REST headers with a fresh bot token."""
        token = await self._ensure_token()
        return {"Authorization": f"QQBot {token}", "Content-Type": "application/json", "User-Agent": build_user_agent()}

    async def _upload_media(
        self, target_type: str, target_id: str, file_type: int, url: Optional[str] = None,
        file_data: Optional[str] = None, srv_send_msg: bool = False, file_name: Optional[str] = None,
    ) -> dict[str, Any]:
        path = self._rest_path(target_type, target_id, "files")
        body: dict[str, Any] = {"file_type": file_type, "srv_send_msg": srv_send_msg}
        if url:
            body["url"] = url
        elif file_data:
            body["file_data"] = file_data
        if file_type == MEDIA_TYPE_FILE and file_name:
            body["file_name"] = file_name
        for attempt in range(3):  # retry transient upload failures
            try:
                return await self._api_request("POST", path, body, timeout=FILE_UPLOAD_TIMEOUT)
            except RuntimeError as exc:
                if attempt == 2 or any(kw in str(exc) for kw in ("400", "401", "Invalid", "timeout", "Timeout")):
                    raise
                await asyncio.sleep(1.5 * (attempt + 1))

    _RECONNECT_WAIT_SECONDS = 15.0  # max wait for reconnection before giving up on send
    _RECONNECT_POLL_INTERVAL = 0.5  # is_connected poll interval while waiting

    async def _wait_for_reconnection(self) -> bool:
        """Poll is_connected for up to _RECONNECT_WAIT_SECONDS — covers the race where
        send() lands between a disconnect and _listen_loop's reconnect."""
        logger.info(
            "[%s] Not connected — waiting for reconnection (up to %.0fs)", self._log_tag, self._RECONNECT_WAIT_SECONDS
        )
        waited = 0.0
        while waited < self._RECONNECT_WAIT_SECONDS:
            await asyncio.sleep(self._RECONNECT_POLL_INTERVAL)
            waited += self._RECONNECT_POLL_INTERVAL
            if self.is_connected:
                logger.info("[%s] Reconnected after %.1fs", self._log_tag, waited)
                return True
        logger.warning("[%s] Still not connected after %.0fs", self._log_tag, self._RECONNECT_WAIT_SECONDS)
        return False

    @property
    def _NOT_CONNECTED(self) -> Receipt:
        return Receipt(success=False, error="Not connected")

    async def _ensure_connected(self) -> bool:
        """True when connected now or after waiting for the listener to reconnect."""
        return self.is_connected or await self._wait_for_reconnection()

    async def _resolve_pending_group_intent(self, group_id: str) -> str:
        """Await any in-flight parallel ``classify_intent`` task (usually already done)."""
        pending = self._pending_intent_tasks.pop(group_id, None)
        if pending is not None:
            pending_msg_id, task = pending
            intent = "task"
            try:
                intent = await asyncio.wait_for(task, timeout=2.0)
            except Exception:
                if not task.done():
                    task.cancel()
                intent = "task"
            self._active_group_intent[group_id] = intent
            if intent == "task" and pending_msg_id:
                self._mark_quote_msg_id(pending_msg_id)
            logger.info(
                "[%s] Parallel intent resolved group=%s intent=%s quote=%s",
                self._log_tag, group_id, intent, intent == "task",
            )
            return intent
        return self._active_group_intent.get(group_id, "task")

    @staticmethod
    def _is_progress_status_text(content: str) -> bool:
        """True for intermediate Hermes progress pings like ``⏳ Working — 3 min...``."""
        s = (content or "").lstrip()
        return s.startswith("⏳")

    @staticmethod
    def _is_shutdown_notice_text(content: str) -> bool:
        """True for Hermes gateway shutdown/interruption notices (must never mark reply_delivered)."""
        low = (content or "").strip().lower()
        if not low:
            return False
        return any(
            marker in low
            for marker in (
                "gateway shutting down",
                "hermes is shutting down",
                "operation interrupted:",
                "this turn was interrupted and will not be run again",
            )
        )

    def _on_group_reply_delivered(self, group_id: str, content: str, *, interim: bool = False) -> None:
        """Record bot reply into the group sliding window and mark ``reply_delivered=True``
        for idempotent restart recovery.

        IMPORTANT: Never calls ``mark_idle`` here! Turn-end unlocking and queued-turn
        draining are driven exclusively by ``processing_finished`` (ProcessingTransport).
        """
        if interim or self._is_progress_status_text(content):
            self.proactive_judge.mark_busy(group_id)
            return
        if self._is_shutdown_notice_text(content):
            return
        self.group_window.record_message(
            group_id, self._app_id or "bot", content, role="bot"
        )
        meta = self._active_turn_meta.get(group_id)
        if meta is not None and not meta.get("reply_delivered"):
            meta["reply_delivered"] = True
            self._save_recovery_state()

    @staticmethod
    def truncate_message(content: str, max_length: int) -> list[str]:
        if not content:
            return []
        if len(content) <= max_length:
            return [content]
        chunks: list[str] = []
        remaining = content
        while len(remaining) > max_length:
            cut = remaining.rfind("\n", 0, max_length)
            if cut <= 0:
                cut = max_length
            chunks.append(remaining[:cut])
            remaining = remaining[cut:].lstrip("\n")
        if remaining:
            chunks.append(remaining)
        return chunks

    async def send(self, message: Outbound) -> Receipt:
        """PlatformAdapter.send: dispatch text, Media, ApprovalCard, or ClarifyCard."""
        chat_id = message.chat_id
        payload = message.payload
        reply_to = message.reply_to
        text = message.text or ""

        if isinstance(payload, ApprovalCard):
            choices = {choice for _, choice, _ in payload.actions}
            keyboard = build_approval_keyboard(
                payload.session_key,
                allow_permanent="always" in choices,
                allow_once="once" in choices,
                request_id=payload.request_id,
            )
            return await self.send_with_keyboard(
                chat_id, text, keyboard, reply_to=reply_to or self._last_msg_id.get(chat_id)
            )

        if isinstance(payload, ClarifyCard):
            return await self._send_text_message(
                chat_id, text, reply_to=reply_to, interim=message.interim, plain_text=message.plain_text
            )

        if isinstance(payload, Media):
            kind_map = {
                "image": (MEDIA_TYPE_IMAGE, "image"),
                "image_url": (MEDIA_TYPE_IMAGE, "image"),
                "animation_url": (MEDIA_TYPE_IMAGE, "image"),
                "voice": (MEDIA_TYPE_VOICE, "voice"),
                "video": (MEDIA_TYPE_VIDEO, "video"),
                "document": (MEDIA_TYPE_FILE, "file"),
            }
            file_type, kind_label = kind_map.get(payload.kind, (MEDIA_TYPE_FILE, "file"))
            caption = text or None
            result = await self._send_media(
                chat_id, payload.source, file_type, kind_label, caption, reply_to, file_name=payload.filename
            )
            if not result.success and payload.kind in ("image_url", "animation_url") and self._is_url(payload.source):
                fallback = f"{caption}\n{payload.source}" if caption else payload.source
                sent = await self._send_text_message(chat_id, fallback, reply_to=reply_to, interim=message.interim)
                return Receipt(
                    success=sent.success,
                    message_id=sent.message_id,
                    error=sent.error,
                    link_fallback=True,
                )
            return result

        return await self._send_text_message(
            chat_id, text, reply_to=reply_to, interim=message.interim, plain_text=message.plain_text
        )

    async def _send_text_message(
        self,
        chat_id: str,
        content: str,
        *,
        reply_to: Optional[str] = None,
        interim: bool = False,
        plain_text: bool = False,
    ) -> Receipt:
        """Send text/markdown: format, optionally split casual chat bubbles with typing
        cadence, or chunk via truncate_message()."""
        if not await self._ensure_connected():
            return self._NOT_CONNECTED
        if not content or not content.strip():
            return Receipt(success=True)

        is_group = self._guess_chat_type(chat_id) == "group"
        formatted = strip_markdown(content) if plain_text else self.format_message(content)

        if is_group and not interim and not self._is_progress_status_text(content):
            intent = await self._resolve_pending_group_intent(chat_id)
            if (
                self.humanize_cfg.enabled
                and self.humanize_cfg.split_chat_messages
                and intent == "chat"
            ):
                bubbles = split_chat_reply(
                    formatted,
                    max_parts=self.humanize_cfg.max_split_parts,
                    max_total_chars=self.humanize_cfg.max_split_total_chars,
                )
                if len(bubbles) > 1:
                    delivered_ids: list[str] = []
                    last_res = Receipt(success=True)
                    for idx, bubble in enumerate(bubbles):
                        if idx > 0:
                            delay = compute_typing_delay(
                                bubble,
                                min_s=self.humanize_cfg.typing_delay_min,
                                max_s=self.humanize_cfg.typing_delay_max,
                            )
                            if delay > 0:
                                await asyncio.sleep(delay)
                        last_res = await self._send_chunk(chat_id, bubble, reply_to)
                        if not last_res.success:
                            return Receipt(
                                success=False,
                                error=last_res.error,
                                delivered_ids=tuple(delivered_ids),
                            )
                        if last_res.message_id:
                            delivered_ids.append(last_res.message_id)
                    self._on_group_reply_delivered(chat_id, content, interim=False)
                    return Receipt(
                        success=True,
                        message_id=delivered_ids[-1] if delivered_ids else last_res.message_id,
                        delivered_ids=tuple(delivered_ids),
                    )

        chunks = self.truncate_message(formatted, self.MAX_MESSAGE_LENGTH)
        next_reply_to = reply_to
        delivered_ids = []

        async def _send_one(chunk: str) -> Receipt:
            nonlocal next_reply_to
            res = await self._send_chunk(chat_id, chunk, next_reply_to)
            next_reply_to = None
            if res.success and res.message_id:
                delivered_ids.append(res.message_id)
            return res

        result = await send_chunks(chunks, _send_one)
        receipt = extract_receipt_from_send_result(result)
        if is_group and receipt.success:
            self._on_group_reply_delivered(chat_id, content, interim=interim)
        if delivered_ids and not receipt.delivered_ids:
            return Receipt(
                success=receipt.success,
                message_id=receipt.message_id or delivered_ids[-1],
                error=receipt.error,
                delivered_ids=tuple(delivered_ids),
                permanent=receipt.permanent,
            )
        return receipt

    async def send_proactive_group(
        self, group_id: str, text: str, *, image_url: Optional[str] = None
    ) -> Receipt:
        """Proactively send a message (no ``msg_id``) to an allowlisted QQ group."""
        if not self._is_group_allowed(group_id, ""):
            return Receipt(success=False, error=f"Group {group_id} is not allowlisted", permanent=True)
        if not self.reply_limiter.allow_proactive_send(group_id):
            return Receipt(success=False, error=f"Proactive QPM limit reached for group {group_id}")
        if not await self._ensure_connected():
            return self._NOT_CONNECTED
        self._chat_type_map[group_id] = "group"
        res = await self._send_text_message(group_id, text, reply_to=None, interim=True)
        if res.success and image_url:
            await self._send_media(group_id, image_url, MEDIA_TYPE_IMAGE, "image", None, None)
        return res

    _PERMANENT_SEND_ERRORS = ("invalid", "forbidden", "not found")

    async def _send_chunk(self, chat_id: str, content: str, reply_to: Optional[str] = None) -> Receipt:
        last_exc: Optional[Exception] = None
        sender = self._text_sender(self._guess_chat_type(chat_id))
        if sender is None:
            return Receipt(success=False, error=f"Unknown chat type for {chat_id}", permanent=True)
        for attempt in range(3):
            try:
                return await sender(chat_id, content, reply_to)
            except Exception as exc:
                last_exc = exc
                if any(k in str(exc).lower() for k in self._PERMANENT_SEND_ERRORS + ("bad request",)):
                    break  # permanent — don't retry
                if attempt < 2:
                    delay = 1.0 * (2 ** attempt)
                    logger.warning("[%s] send retry %d/3 after %.1fs: %s", self._log_tag, attempt + 1, delay, exc)
                    await asyncio.sleep(delay)

        error_msg = (str(last_exc) or type(last_exc).__name__) if last_exc else "Unknown error"
        logger.error("[%s] Send failed: %s", self._log_tag, error_msg)
        permanent = any(k in error_msg.lower() for k in self._PERMANENT_SEND_ERRORS)
        return Receipt(success=False, error=error_msg, permanent=permanent)

    @staticmethod
    def _rest_path(chat_type: str, target_id: str, endpoint: str) -> str:
        kind = "users" if chat_type == "c2c" else "groups"
        return f"/v2/{kind}/{target_id}/{endpoint}"

    @classmethod
    def _messages_path(cls, chat_type: str, target_id: str) -> str:
        return cls._rest_path(chat_type, target_id, "messages")

    async def _post_message(self, path: str, body: dict[str, Any]) -> Receipt:
        data = await self._api_request("POST", path, body)
        return Receipt(success=True, message_id=str(data.get("id", uuid.uuid4().hex[:12])))

    async def _send_text_to(
        self, chat_type: str, target_id: str, content: str, reply_to: Optional[str] = None,
        keyboard: Optional[InlineKeyboard] = None, *, force_quote: bool = False) -> Receipt:
        if reply_to and reply_to in self._proactive_msg_ids:
            effective_reply_to, fallback_reason = None, ""
        else:
            effective_reply_to, fallback_reason = self.reply_limiter.resolve_reply_to(reply_to)
            if fallback_reason:
                logger.info("[%s] %s — sending proactively to %s:%s", self._log_tag, fallback_reason, chat_type, target_id)
        quote_ref = (
            effective_reply_to
            if (effective_reply_to and (force_quote or effective_reply_to in self._quote_msg_ids))
            else None
        )
        body = self._build_text_body(content, effective_reply_to, quote_ref=quote_ref)
        if effective_reply_to:
            body["msg_id"] = effective_reply_to
        if keyboard is not None:
            body["keyboard"] = keyboard.to_dict()
        return await self._post_message(self._messages_path(chat_type, target_id), body)

    async def _send_c2c_text(
        self, openid, content, reply_to=None, keyboard=None, *, force_quote: bool = False
    ) -> Receipt:
        return await self._send_text_to("c2c", openid, content, reply_to, keyboard, force_quote=force_quote)

    async def _send_group_text(
        self, group_openid, content, reply_to=None, keyboard=None, *, force_quote: bool = False
    ) -> Receipt:
        return await self._send_text_to("group", group_openid, content, reply_to, keyboard, force_quote=force_quote)

    _TEXT_SENDERS = {"c2c": "_send_c2c_text", "group": "_send_group_text", "guild": "_send_guild_text"}

    def _text_sender(self, chat_type: str, *, keyboard_ok: bool = False):
        if keyboard_ok and chat_type == "guild":
            return None
        name = self._TEXT_SENDERS.get(chat_type)
        return getattr(self, name) if name else None

    async def _send_guild_text(self, channel_id: str, content: str, reply_to: Optional[str] = None) -> Receipt:
        body: dict[str, Any] = {"content": content[: self.MAX_MESSAGE_LENGTH]}
        if reply_to:
            body["msg_id"] = reply_to
        return await self._post_message(f"/channels/{channel_id}/messages", body)

    # ── Message recall (DeleteTransport) ──

    async def delete(self, chat_id: str, message_id: str) -> bool:
        """DeleteTransport.delete: recall a message within QQ's ~2 min window."""
        return await self.delete_message(chat_id, message_id)

    async def delete_message(self, chat_id: str, message_id: str) -> bool:
        """Recall a message via ``DELETE /v2/{users|groups}/{chat_id}/messages/{message_id}``
        (HTTP 200, empty body). QQ only recalls messages younger than ~2 minutes
        (error 40064004); guild channels have no recall API — return False and
        callers leave the message."""
        chat_type = self._guess_chat_type(chat_id)
        if chat_type not in ("c2c", "group"):
            return False
        path = f"{self._messages_path(chat_type, chat_id)}/{message_id}"
        try:
            await self._api_request("DELETE", path)
            return True
        except Exception as exc:
            logger.warning(
                "[%s] delete_message failed for %s (message %s): %s",
                self._log_tag, chat_id, message_id, exc)
            return False

    # ── Inline-keyboard outbound helpers (approval / update-prompt flows) ──

    async def send_with_keyboard(
        self, chat_id: str, content: str, keyboard: InlineKeyboard, reply_to: Optional[str] = None,
    ) -> Receipt:
        """Send ONE text message with an inline keyboard (no chunking — splitting
        would orphan the buttons; keep bodies short). Guild chats are unsupported."""
        if not await self._ensure_connected():
            return self._NOT_CONNECTED
        chat_type = self._guess_chat_type(chat_id)
        sender = self._text_sender(chat_type, keyboard_ok=True)
        if sender is None:
            return Receipt(
                success=False, error=f"Inline keyboards not supported for chat_type {chat_type!r}", permanent=True)
        truncated = self.format_message(content)[: self.MAX_MESSAGE_LENGTH]
        try:
            return await sender(chat_id, truncated, reply_to, keyboard=keyboard)
        except Exception as exc:
            logger.error("[%s] send_with_keyboard failed: %s", self._log_tag, exc)
            return Receipt(success=False, error=str(exc) or type(exc).__name__)

    async def send_approval_request(
        self, chat_id: str, req: ApprovalRequest, reply_to: Optional[str] = None) -> Receipt:
        """Send a 3-button approval request (allow-once / allow-always / deny);
        clicks come back as INTERACTION_CREATE decoded by parse_approval_button_data."""
        from .keyboards import build_approval_text
        keyboard = build_approval_keyboard(
            req.session_key, allow_permanent=getattr(req, "allow_permanent", True), request_id=req.request_id)
        return await self.send_with_keyboard(chat_id, build_approval_text(req), keyboard, reply_to=reply_to)

    async def send_update_prompt(
        self, chat_id: str, prompt: str, default: str = "", session_key: str = "",
        metadata: Optional[dict[str, Any]] = None) -> Receipt:
        del session_key, metadata
        default_hint = f" (default: {default})" if default else ""
        content = f"☤ **Update Needs Your Input**\n\n{prompt}{default_hint}"
        return await self.send_with_keyboard(
            chat_id, content, build_update_prompt_keyboard(), reply_to=self._last_msg_id.get(chat_id)
        )

    def _build_text_body(
        self, content: str, reply_to: Optional[str] = None, *, quote_ref: Optional[str] = None,
    ) -> dict[str, Any]:
        msg_seq = self._next_msg_seq(reply_to or "default")
        text = content[: self.MAX_MESSAGE_LENGTH]
        if self._markdown_support:
            return {"markdown": {"content": text}, "msg_type": MSG_TYPE_MARKDOWN, "msg_seq": msg_seq}
        body: dict[str, Any] = {"content": text, "msg_type": MSG_TYPE_TEXT, "msg_seq": msg_seq}
        if quote_ref:
            body["message_reference"] = {"message_id": quote_ref}
        return body

    # ── Native media sending ──

    async def send_image(
        self, chat_id: str, image_url: str, caption: Optional[str] = None, reply_to: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None) -> Receipt:
        """Send an image natively via QQ Bot API upload; URL sources fall back to text."""
        del metadata
        result = await self._send_media(chat_id, image_url, MEDIA_TYPE_IMAGE, "image", caption, reply_to)
        if result.success or not self._is_url(image_url):
            return result
        logger.warning("[%s] Image send failed, falling back to text: %s", self._log_tag, result.error)
        fallback = f"{caption}\n{image_url}" if caption else image_url
        sent = await self._send_text_message(chat_id=chat_id, content=fallback, reply_to=reply_to)
        return Receipt(success=sent.success, message_id=sent.message_id, error=sent.error, link_fallback=True)

    async def send_image_file(self, chat_id, image_path, caption=None, reply_to=None, **kwargs) -> Receipt:
        return await self._send_media(chat_id, image_path, MEDIA_TYPE_IMAGE, "image", caption, reply_to)

    async def send_voice(self, chat_id, audio_path, caption=None, reply_to=None, **kwargs) -> Receipt:
        return await self._send_media(chat_id, audio_path, MEDIA_TYPE_VOICE, "voice", caption, reply_to)

    async def send_video(self, chat_id, video_path, caption=None, reply_to=None, **kwargs) -> Receipt:
        return await self._send_media(chat_id, video_path, MEDIA_TYPE_VIDEO, "video", caption, reply_to)

    async def send_document(
        self, chat_id, file_path, caption=None, file_name=None, reply_to=None, **kwargs
    ) -> Receipt:
        return await self._send_media(
            chat_id, file_path, MEDIA_TYPE_FILE, "file", caption, reply_to, file_name=file_name)

    async def _send_media(
        self, chat_id: str, media_source: str, file_type: int, kind: str, caption: Optional[str] = None,
        reply_to: Optional[str] = None, file_name: Optional[str] = None) -> Receipt:
        """Upload media and send as a native message."""
        if not await self._ensure_connected():
            return self._NOT_CONNECTED
        chat_type = self._guess_chat_type(chat_id)
        if chat_type == "guild":
            return Receipt(success=False, error="Guild media send not supported via this path", permanent=True)

        try:
            if self._is_url(media_source):
                resolved_name = file_name or Path(urlparse(media_source).path).name or "media"
                upload = await self._upload_media(
                    chat_type, chat_id, file_type, url=media_source, srv_send_msg=False,
                    file_name=resolved_name if file_type == MEDIA_TYPE_FILE else None)
            else:
                upload = await self._upload_local_file(chat_type, chat_id, media_source, file_type, file_name)

            file_info = upload.get("file_info") or (upload.get("data", {}) or {}).get("file_info")
            if not file_info:
                return Receipt(success=False, error=f"Upload returned no file_info: {upload}")
            body: dict[str, Any] = {
                "msg_type": MSG_TYPE_MEDIA, "media": {"file_info": file_info}, "msg_seq": self._next_msg_seq(chat_id)}
            if caption:
                body["content"] = caption[: self.MAX_MESSAGE_LENGTH]
            if reply_to and reply_to not in self._proactive_msg_ids:
                body["msg_id"] = reply_to
            return await self._post_message(self._messages_path(chat_type, chat_id), body)
        except UploadDailyLimitExceededError as exc:
            logger.warning("[%s] Daily upload limit exceeded for %s (%s)", self._log_tag, exc.file_name, exc.file_size_human)
            return Receipt(
                success=False, permanent=True,
                error=f"QQ daily upload limit exceeded for {exc.file_name!r} ({exc.file_size_human}). Retry tomorrow.")
        except UploadFileTooLargeError as exc:
            logger.warning(
                "[%s] File too large: %s (%s, platform limit %s)",
                self._log_tag, exc.file_name, exc.file_size_human, exc.limit_human)
            return Receipt(
                success=False, permanent=True,
                error=f"{exc.file_name!r} ({exc.file_size_human}) exceeds the QQ per-file upload limit ({exc.limit_human}).")
        except Exception as exc:
            logger.error("[%s] Media send failed: %s", self._log_tag, exc)
            return Receipt(success=False, error=str(exc) or type(exc).__name__)

    async def _upload_local_file(
        self, chat_type: str, chat_id: str, media_source: str, file_type: int, file_name: Optional[str],
    ) -> dict[str, Any]:
        """Chunked-upload a local file; returns the complete response whose ``file_info`` goes
        into the RichMedia body. Raises UploadDailyLimitExceededError / UploadFileTooLargeError
        from the uploader, ValueError for placeholder paths like ``<path>``, FileNotFoundError."""
        client = self._require_http_client()
        local_path = Path(media_source).expanduser()
        if not local_path.is_absolute():
            local_path = (Path.cwd() / local_path).resolve()
        if not local_path.exists() or not local_path.is_file():
            if media_source.startswith("<") or len(media_source) < 3:
                raise ValueError(f"Invalid media source (looks like a placeholder): {media_source!r}")
            raise FileNotFoundError(f"Media file not found: {local_path}")

        uploader = ChunkedUploader(api_request=self._api_request, http_put=client.put, log_tag=self._log_tag)
        return await uploader.upload(
            chat_type=chat_type, target_id=chat_id, file_path=str(local_path), file_type=file_type,
            file_name=file_name or local_path.name)

    # ── Typing indicator (TypingTransport) ──

    async def typing(self, chat_id: str, active: bool, *, thread_id: Optional[str] = None) -> None:
        del thread_id
        if active:
            await self.send_typing(chat_id)

    async def send_typing(self, chat_id: str, metadata=None) -> None:
        """C2C-only input notify, debounced to ~50s (API shows a 60s indicator);
        needs the last inbound msg_id from ``_last_msg_id``."""
        msg_id = self._last_msg_id.get(chat_id)
        now = time.time()
        if (
            not self.is_connected or self._guess_chat_type(chat_id) != "c2c" or not msg_id
            or now - self._typing_sent_at.get(chat_id, 0.0) < self._TYPING_DEBOUNCE_SECONDS
        ):
            return
        try:
            body = {
                "msg_type": MSG_TYPE_INPUT_NOTIFY,
                "msg_id": msg_id,
                "input_notify": {"input_type": 1, "input_second": self._TYPING_INPUT_SECONDS},
                "msg_seq": self._next_msg_seq(chat_id)}
            await self._api_request("POST", f"/v2/users/{chat_id}/messages", body)
            self._typing_sent_at[chat_id] = now
        except Exception as exc:
            logger.debug("[%s] send_typing failed: %s", self._log_tag, exc)

    # ── Format / chat info / helpers ──

    def format_message(self, content: str) -> str:
        """Pass markdown through when supported, else strip it (as BlueBubbles/SMS do)."""
        return content if self._markdown_support else strip_markdown(content)

    async def get_chat_info(self, chat_id: str) -> ChatInfo:
        chat_type = self._guess_chat_type(chat_id)
        return ChatInfo(name=chat_id, kind="group" if chat_type in {"group", "guild"} else "dm")

    @staticmethod
    def _is_url(source: str) -> bool:
        return urlparse(str(source)).scheme in {"http", "https"}

    def _guess_chat_type(self, chat_id: str) -> str:
        """Determine chat type from stored inbound metadata, fallback to 'c2c'."""
        return self._chat_type_map.get(chat_id, "c2c")

    @staticmethod
    def _strip_at_mention(content: str) -> str:
        text = content.strip()
        text = re.sub(r"^(?:<@!?[^>\s]+>|@\S+)[\s\u2005\u00a0]*", "", text)
        return text.strip()

    @staticmethod
    def _strip_qq_noise(content: str) -> str:
        """Remove raw QQ sticker/face XML tags like ``<faceType=6,faceId="0",ext="...">``."""
        if not content or "<faceType=" not in content:
            return content
        return _QQ_FACE_TAG_RE.sub("", content).strip()

    def _entry_matches(self, entries: list[str], target: str) -> bool:
        normalized_target = str(target).strip().lower()
        return any(str(e).strip().lower() in ("*", normalized_target) for e in entries)

    def _parse_qq_timestamp(self, raw: str) -> datetime:
        """Parse a QQ timestamp — ISO 8601 string (current) or integer ms (legacy)."""
        if raw:
            with contextlib.suppress(ValueError, TypeError):
                return datetime.fromisoformat(raw)
            with contextlib.suppress(ValueError, TypeError):
                return datetime.fromtimestamp(int(raw) / 1000, tz=UTC)
        return datetime.now(tz=UTC)


# Backward-compatible class alias for internal callers/tests
QQAdapter = QQTransport
