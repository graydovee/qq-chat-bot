"""QQ Chat Bot plugin for Hermes Agent (hermes_sdk v1.1.0+ native).

Exports module-level ``plugin`` (``hermes_sdk.Plugin``) declaring:
- QQ Bot gateway transport (``Platform(name="qqbot", ...)`` backed by ``QQTransport``)
- Agent tools, slash commands, and turn/tool/subagent lifecycle hooks (via ``tools_plugin``)
- Profile-scoped setup/teardown lifecycle (``@plugin.setup``)
"""

import logging
from typing import Any, Mapping, Optional

from .adapter import (
    PLATFORM_NAME,
    QQTransport,
    check_qq_requirements,
    extract_receipt_from_send_result,
)
from .constants import MAX_MESSAGE_LENGTH
from .tools import tools_plugin, transports

try:
    from hermes_sdk import CliContext, Plugin, Services, SetupContext
    from hermes_sdk.platform import (
        Outbound,
        Platform,
        PlatformDashboard,
        PlatformSettings,
        PlatformTraits,
        Receipt,
        SendPolicy,
    )

    HERMES_SDK_AVAILABLE = True
except ImportError:  # Local Windows dev/test environment without hermes_sdk installed
    HERMES_SDK_AVAILABLE = False
    CliContext = Any  # type: ignore[assignment,misc]
    Services = Any  # type: ignore[assignment,misc]
    SetupContext = Any  # type: ignore[assignment,misc]
    Outbound = Any  # type: ignore[assignment,misc]
    PlatformSettings = Any  # type: ignore[assignment,misc]
    Receipt = Any  # type: ignore[assignment,misc]

    class Plugin:  # type: ignore[no-redef]
        def include(self, group: Any) -> None:
            pass

        def platform(self, plat: Any) -> None:
            pass

        def setup(self, fn: Any) -> Any:
            return fn


logger = logging.getLogger(__name__)

_PLATFORM_HINT = (
    "You are on QQ, a popular Chinese messaging platform. QQ supports markdown formatting "
    "and emoji. You can send media files natively: include MEDIA:/absolute/path/to/file in "
    "your response. Images are sent as native photos, and other files arrive as downloadable documents."
)


def _secret(services: Any, name: str, default: str = "") -> str:
    if services is not None:
        secrets = getattr(services, "secrets", None)
        if secrets is not None:
            getter = getattr(secrets, "get", None)
            if callable(getter):
                val = getter(name)
                if val is not None and str(val).strip():
                    return str(val).strip()
    import os

    return (os.getenv(name) or default).strip()


def _qq_configured(services: Services, settings: PlatformSettings) -> bool:
    extra = getattr(settings, "extra", None) or {}
    if str(extra.get("app_id") or "").strip() and str(extra.get("client_secret") or "").strip():
        return True
    return bool(_secret(services, "QQ_APP_ID") and _secret(services, "QQ_CLIENT_SECRET"))


def _qq_config_connected(services: Services, settings: PlatformSettings) -> bool:
    del services
    extra = getattr(settings, "extra", None) or {}
    return bool(str(extra.get("app_id") or "").strip() and str(extra.get("client_secret") or "").strip())


def _qq_credential(services: Services, settings: PlatformSettings) -> Optional[str]:
    extra = getattr(settings, "extra", None) or {}
    app_id = str(extra.get("app_id") or _secret(services, "QQ_APP_ID")).strip()
    return app_id or None


def _qq_seed(services: Services) -> Mapping[str, object]:
    app_id = _secret(services, "QQ_APP_ID")
    client_secret = _secret(services, "QQ_CLIENT_SECRET")
    if not (app_id and client_secret):
        return {}
    seed: dict[str, object] = {"app_id": app_id, "client_secret": client_secret}
    for key, env_name in (
        ("allow_from", "QQ_ALLOWED_USERS"),
        ("group_allow_from", "QQ_GROUP_ALLOWED_USERS"),
    ):
        val = _secret(services, env_name)
        if val:
            seed[key] = val
    return seed


def _qq_create(services: Services, settings: PlatformSettings) -> QQTransport:
    return QQTransport(settings, services=services)


async def _qq_standalone_send(
    services: Services, message: Outbound, settings: PlatformSettings
) -> Receipt:
    """Out-of-process REST sender for cron/CLI delivery without a live WS connection."""
    from .send import send_qqbot

    media_files = None
    force_document = False
    payload = getattr(message, "payload", None)
    if payload is not None and hasattr(payload, "source") and hasattr(payload, "kind"):
        media_files = [str(payload.source)]
        force_document = getattr(payload, "kind", "") == "document"

    result = await send_qqbot(
        settings,
        message.chat_id,
        message.text or "",
        media_files=media_files,
        caption=message.text if media_files else None,
        thread_id=getattr(message, "thread_id", None),
        force_document=force_document,
    )
    return extract_receipt_from_send_result(result)


def _qq_setup(cli_ctx: CliContext) -> None:
    """Interactive QQ Bot setup via ``hermes gateway setup``."""
    del cli_ctx
    from hermes_cli.cli_output import print_info, print_success, print_warning
    from hermes_cli.config import save_env_value
    from hermes_cli.gateway_setup_wizard import (
        confirm_reconfigure,
        offer_home_channel,
        print_setup_header,
        prompt_csv,
        save_env_values,
    )
    from hermes_cli.setup import prompt, prompt_choice, prompt_yes_no

    print_setup_header("🐧 QQ Bot")
    if not confirm_reconfigure("QQ Bot", "QQ_APP_ID", "QQ_CLIENT_SECRET"):
        return

    print()
    method_choices = [
        "Scan QR code to add bot automatically (recommended)",
        "Enter existing App ID and App Secret manually",
    ]
    credentials = None
    if prompt_choice("  How would you like to set up QQ Bot?", method_choices, 0) == 0:
        try:
            from .onboard import qr_register

            credentials = qr_register()
        except KeyboardInterrupt:
            print()
            print_warning("  QQ Bot setup cancelled.")
            return
        if not credentials:
            print_info("  QR setup did not complete. Continuing with manual input.")

    if not credentials:
        print()
        print_info("  Go to https://q.qq.com to register a QQ Bot application.")
        print_info("  Note your App ID and App Secret from the application page.")
        print()
        app_id = prompt("  App ID", password=False)
        if not app_id:
            print_warning("  Skipped — QQ Bot won't work without an App ID.")
            return
        app_secret = prompt("  App Secret", password=True)
        if not app_secret:
            print_warning("  Skipped — QQ Bot won't work without an App Secret.")
            return
        credentials = {"app_id": app_id.strip(), "client_secret": app_secret.strip(), "user_openid": ""}

    save_env_value("QQ_APP_ID", credentials["app_id"])
    save_env_value("QQ_CLIENT_SECRET", credentials["client_secret"])
    user_openid = credentials.get("user_openid", "")

    print()
    access_choices = [
        "Use DM pairing approval (recommended)",
        "Allow all direct messages",
        "Only allow listed user OpenIDs",
    ]
    access_idx = prompt_choice("  How should direct messages be authorized?", access_choices, 0)
    if access_idx == 0:
        save_env_value("QQ_ALLOW_ALL_USERS", "false")
        allowed = ""
        if user_openid:
            print()
            if prompt_yes_no(f"  Add yourself ({user_openid}) to the allow list?", True):
                allowed = user_openid
                print_success(f"  Allow list set to {user_openid}")
        save_env_value("QQ_ALLOWED_USERS", allowed)
        print_success("  DM pairing enabled.")
    elif access_idx == 1:
        save_env_values(QQ_ALLOW_ALL_USERS="true", QQ_ALLOWED_USERS="")
        print_warning("  Open DM access enabled for QQ Bot.")
    else:
        allowlist = prompt_csv("  Allowed user OpenIDs (comma-separated)", user_openid or "")
        save_env_values(QQ_ALLOW_ALL_USERS="false", QQ_ALLOWED_USERS=allowlist)
        print_success("  Allowlist saved.")

    print()
    if user_openid:
        offer_home_channel("QQBOT_HOME_CHANNEL", user_openid, "your QQ user ID")
    else:
        home_channel = prompt("  Home channel OpenID (for cron/notifications, or empty)", password=False)
        if home_channel:
            save_env_value("QQBOT_HOME_CHANNEL", home_channel.strip())
            print_success(f"  Home channel set to {home_channel.strip()}")

    print()
    print_success("🐧 QQ Bot configured!")


plugin = Plugin()
plugin.include(tools_plugin)


@plugin.setup
def _setup_plugin(ctx: SetupContext):
    profiles = getattr(ctx.services, "profiles", None)
    profile_name = str(getattr(profiles, "current", None) or "default")

    def _cleanup() -> None:
        transports.unregister(profile=profile_name)

    return _cleanup


if HERMES_SDK_AVAILABLE:
    plugin.platform(
        Platform(
            name=PLATFORM_NAME,
            label="QQ Bot",
            available=check_qq_requirements,
            create=_qq_create,
            cards=True,
            access_policy=True,
            access_policy_case_insensitive=True,
            access_policy_wildcard=True,
            configured=_qq_configured,
            seed=_qq_seed,
            home_channel_env="QQBOT_HOME_CHANNEL",
            allowed_users_env="QQ_ALLOWED_USERS",
            allow_all_env="QQ_ALLOW_ALL_USERS",
            group_allowed_chats_env="QQ_GROUP_ALLOWED_USERS",
            allowlist_suppresses_pairing=True,
            credential=_qq_credential,
            standalone_send=_qq_standalone_send,
            send_policy=SendPolicy(media=True, captionable=True, text_direct=True),
            config_connected=_qq_config_connected,
            required_env=("QQ_APP_ID", "QQ_CLIENT_SECRET"),
            env_enable_credentials=("QQ_APP_ID", "QQ_CLIENT_SECRET"),
            install_hint="QQBot: aiohttp/httpx missing or QQ_APP_ID/QQ_CLIENT_SECRET not configured",
            dashboard=PlatformDashboard(
                label="QQ Bot",
                description="Connect Hermes to a QQ Bot from the QQ Open Platform.",
                docs_url="https://q.qq.com",
                env_vars=("QQ_APP_ID", "QQ_CLIENT_SECRET", "QQ_ALLOWED_USERS"),
            ),
            setup=_qq_setup,
            traits=PlatformTraits(
                max_message_length=MAX_MESSAGE_LENGTH,
                splits_long_messages=True,
                supports_message_editing=False,
                platform_hint=_PLATFORM_HINT,
                emoji="🐧",
            ),
        )
    )


__all__ = ["plugin"]
