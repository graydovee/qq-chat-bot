"""hermes_sdk packaging contracts for qq-chat-bot (Hermes v1.1.0+)."""

import importlib
import pytest


def _plugin_mod():
    return importlib.import_module("qqbot_plugin")


def test_sdk_plugin_declarations():
    pytest.importorskip("hermes_sdk")
    mod = _plugin_mod()
    plugin = mod.plugin
    assert [p.name for p in plugin.platforms] == ["qqbot"]
    plat = plugin.platforms[0]
    assert plat.label == "QQ Bot"
    assert plat.traits.emoji == "🐧"
    assert plat.allowed_users_env == "QQ_ALLOWED_USERS"
    assert plat.allow_all_env == "QQ_ALLOW_ALL_USERS"
    assert plat.group_allowed_chats_env == "QQ_GROUP_ALLOWED_USERS"
    assert plat.home_channel_env == "QQBOT_HOME_CHANNEL"
    assert plat.allowlist_suppresses_pairing is True
    assert plat.access_policy is True
    assert plat.cards is True
    assert plat.required_env == ("QQ_APP_ID", "QQ_CLIENT_SECRET")
    assert plat.env_enable_credentials == ("QQ_APP_ID", "QQ_CLIENT_SECRET")
    assert plat.send_policy is not None and plat.send_policy.media is True
    assert {t.name for t in plugin.tools} == {
        "qq_send_group_message",
        "qq_get_group_window",
        "qq_get_subagent_result",
        "qq_list_groups",
    }
    # Transport registration/unregistration is owned exclusively by QQTransport.connect/disconnect;
    # @plugin.setup must NOT register a teardown that clears live transports on force rediscovery.
    assert plugin.initializer is None


def test_platform_hint_keeps_core_bytes():
    mod = _plugin_mod()
    assert mod._PLATFORM_HINT == (
        "You are on QQ, a popular Chinese messaging platform. QQ supports markdown formatting "
        "and emoji. You can send media files natively: include MEDIA:/absolute/path/to/file in "
        "your response. Images are sent as native photos, and other files arrive as downloadable documents."
    )


def test_env_seed_populates_credentials_and_allowlists(monkeypatch):
    mod = _plugin_mod()
    assert mod._qq_seed(None) == {}
    monkeypatch.setenv("QQ_APP_ID", "app")
    assert mod._qq_seed(None) == {}
    monkeypatch.setenv("QQ_CLIENT_SECRET", "secret")
    assert mod._qq_seed(None) == {"app_id": "app", "client_secret": "secret"}
    monkeypatch.setenv("QQ_ALLOWED_USERS", " u1,u2 ")
    monkeypatch.setenv("QQ_GROUP_ALLOWED_USERS", " g1 ")
    seed = mod._qq_seed(None)
    assert seed["allow_from"] == "u1,u2"
    assert seed["group_allow_from"] == "g1"
