"""Unified abstract interface and registry for external CLI/sandbox agent backends.

Allows ``qq-chat-bot`` to dispatch heavy/research/tool tasks to pluggable external
agent backends (``agy``, and future ``dsh`` / ``codex`` / ``claude``) through a
single backend-agnostic contract while keeping per-``(group_id, tier)`` warm
sessions strictly isolated by both privilege tier and backend name.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class AgentRunResult:
    """Unified structured outcome returned by any ``ExternalAgentRunner`` backend."""

    ok: bool
    text: str = ""
    conversation_id: str = ""
    cancelled: bool = False
    error: str = ""
    backend: str = ""
    num_turns: int = 0
    input_tokens: int = 0
    cache_read_tokens: int = 0
    timed_out: bool = False


@dataclass
class WarmSessionRecord:
    """Rolling warm-session metadata scoped to ``(group_id, tier, backend)``."""

    conversation_id: str
    last_used_at: float
    num_turns: int = 0
    last_input_tokens: int = 0
    backend: str = ""


class ExternalAgentRunner(ABC):
    """Abstract base class for pluggable external agent execution backends."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Short lowercase identifier for this backend (e.g. ``'agy'``, ``'codex'``)."""

    @staticmethod
    def select_tier(*, is_pure_admin: bool, admin_use_host: bool = False) -> str:
        """Strictly partition execution & warm-session caches by privilege tier."""
        return "host" if (is_pure_admin and admin_use_host) else "sandbox"

    @abstractmethod
    def build_prompt(
        self,
        user_text: str,
        *,
        speaker_label: str = "",
        prior_context: str = "",
        image_paths: Sequence[str] = (),
    ) -> str:
        """Assemble the prompt sent to the external agent backend."""

    @abstractmethod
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
        """Execute a task asynchronously and return an ``AgentRunResult``."""

    @abstractmethod
    async def cancel(self, group_id: str) -> bool:
        """Cancel any in-flight execution for *group_id*."""

    @abstractmethod
    def clear_conversation(self, group_id: str, *, tier: Optional[str] = None) -> None:
        """Clear warm session(s) for *group_id* (all tiers when ``tier=None``)."""

    @abstractmethod
    def get_conversation_id(
        self,
        group_id: str,
        *,
        is_pure_admin: bool = False,
        admin_use_host: bool = False,
        now: Optional[float] = None,
    ) -> Optional[str]:
        """Return the active reusable conversation ID for *group_id* and privilege tier, if any."""


AgentRunnerFactory = Callable[..., ExternalAgentRunner]

_AGENT_RUNNER_REGISTRY: dict[str, AgentRunnerFactory] = {}


def register_agent_runner(name: str, factory: AgentRunnerFactory) -> None:
    """Register an ``ExternalAgentRunner`` factory under lowercase *name*."""
    key = str(name or "").strip().lower()
    if not key:
        raise ValueError("Agent runner backend name must be non-empty")
    if not callable(factory):
        raise TypeError(f"Agent runner factory for {key!r} must be callable")
    _AGENT_RUNNER_REGISTRY[key] = factory


def unregister_agent_runner(name: str) -> None:
    """Remove a registered backend factory (primarily for tests)."""
    key = str(name or "").strip().lower()
    _AGENT_RUNNER_REGISTRY.pop(key, None)


def list_agent_runners() -> list[str]:
    """Return sorted list of currently registered external agent backend names."""
    return sorted(_AGENT_RUNNER_REGISTRY.keys())


def create_agent_runner(backend: str = "agy", **kwargs: Any) -> ExternalAgentRunner:
    """Instantiate a registered ``ExternalAgentRunner`` by *backend* name."""
    key = str(backend or "agy").strip().lower()
    if key == "agy" and key not in _AGENT_RUNNER_REGISTRY:
        # Lazy-import built-in AGY backend so default creation always succeeds
        from . import agy_runner as _agy_runner  # noqa: F401
    factory = _AGENT_RUNNER_REGISTRY.get(key)
    if factory is None:
        available = ", ".join(sorted(_AGENT_RUNNER_REGISTRY.keys())) or "(none)"
        raise ValueError(
            f"Unknown external agent backend {backend!r}; available backends: {available}"
        )
    return factory(**kwargs)
