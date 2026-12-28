"""QQ Bot hermes_sdk plugin tests: credentials, standalone send, and privacy log hygiene."""

import logging
from unittest.mock import AsyncMock

import httpx
import pytest


def _clear_qq(monkeypatch):
    for key in (
        "QQ_APP_ID", "QQ_CLIENT_SECRET", "QQ_ALLOWED_USERS", "QQ_GROUP_ALLOWED_USERS",
        "QQ_ALLOW_ALL_USERS", "QQBOT_HOME_CHANNEL", "QQBOT_HOME_CHANNEL_NAME",
        "QQBOT_HOME_CHANNEL_THREAD_ID", "QQ_HOME_CHANNEL", "QQ_HOME_CHANNEL_NAME",
        "QQ_HOME_CHANNEL_THREAD_ID", "QQ_MARKDOWN_SUPPORT", "QQ_PORTAL_HOST",
    ):
        monkeypatch.delenv(key, raising=False)


def test_configured_needs_both_credentials(monkeypatch):
    _clear_qq(monkeypatch)
    import qqbot_plugin
    from qqbot_plugin.adapter import PlatformSettings

    assert qqbot_plugin._qq_configured(None, PlatformSettings(enabled=True, extra={"app_id": "a"})) is False
    assert qqbot_plugin._qq_configured(None, PlatformSettings(enabled=True, extra={"app_id": "a", "client_secret": "s"})) is True
    monkeypatch.setenv("QQ_APP_ID", "a")
    monkeypatch.setenv("QQ_CLIENT_SECRET", "s")
    assert qqbot_plugin._qq_configured(None, PlatformSettings(enabled=True, extra={})) is True


@pytest.mark.asyncio
async def test_standalone_sender_reports_missing_credentials(monkeypatch):
    _clear_qq(monkeypatch)
    pytest.importorskip("gateway")
    import qqbot_plugin
    from qqbot_plugin.adapter import Outbound, PlatformSettings

    receipt = await qqbot_plugin._qq_standalone_send(
        None, Outbound(chat_id="chat-1", text="hi"), PlatformSettings(enabled=True, extra={})
    )
    assert receipt.success is False
    assert "QQ_APP_ID" in (receipt.error or "")


@pytest.mark.asyncio
async def test_qq_c2c_attachment_metadata_stays_out_of_info(caplog, monkeypatch):
    from qqbot_plugin.adapter import PlatformSettings, QQTransport

    adapter = QQTransport(PlatformSettings(enabled=True, extra={}))
    ingest = AsyncMock()
    monkeypatch.setattr(adapter, "_ingest", ingest)
    attachment = {
        "content_type": "application/pdf",
        "url": "https://files.example.test/attachment?signature=private-sentinel",
        "filename": "Private medical report for Alice.pdf",
    }
    caplog.set_level(logging.DEBUG, logger="qqbot_plugin.adapter")
    await adapter._handle_c2c_message(
        {"attachments": [attachment]}, "msg-1", "hello", {"user_openid": "qq-user-1"}, "2026-11-12T18:00:00Z",
    )
    ingest.assert_awaited_once()
    messages = [
        r.getMessage() for r in caplog.records
        if r.name == "qqbot_plugin.adapter" and r.levelno >= logging.INFO
    ]
    assert any("attachment[0]" in line for line in messages), messages
    assert all(
        attachment["filename"] not in line and "private-sentinel" not in line
        for line in messages
    ), messages


@pytest.mark.asyncio
async def test_qq_voice_stt_failure_keeps_the_attachment_url_out_of_info(caplog, monkeypatch):
    from qqbot_plugin.adapter import PlatformSettings, QQTransport

    adapter = QQTransport(PlatformSettings(enabled=True, extra={}))
    monkeypatch.setattr(adapter, "_stt_voice_attachment", AsyncMock(return_value=None))
    url = "https://files.example.test/v?sig=private-sentinel"
    caplog.set_level(logging.DEBUG, logger="qqbot_plugin.adapter")
    result = await adapter._process_attachments([{"content_type": "voice", "url": url, "filename": "a.silk"}])
    assert result["voice_transcripts"]
    info = [
        r.getMessage() for r in caplog.records
        if r.name == "qqbot_plugin.adapter" and r.levelno >= logging.INFO
    ]
    assert any("Voice STT failed" in line for line in info), info
    assert all("private-sentinel" not in line and "files.example.test" not in line for line in info), info


@pytest.mark.asyncio
async def test_qq_voice_download_http_error_keeps_the_url_out_of_warning(caplog, monkeypatch):
    pytest.importorskip("tools.url_safety")
    from qqbot_plugin.adapter import PlatformSettings, QQTransport

    adapter = QQTransport(PlatformSettings(enabled=True, extra={}))
    adapter._http_client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(403, request=request))
    )
    monkeypatch.setattr("tools.url_safety.is_safe_url", lambda _url: True)
    caplog.set_level(logging.DEBUG, logger="qqbot_plugin.adapter")
    assert await adapter._stt_voice_attachment("https://files.example.test/v?sig=private-sentinel", "voice", "a.silk") is None
    info = [
        r.getMessage() for r in caplog.records
        if r.name == "qqbot_plugin.adapter" and r.levelno >= logging.INFO
    ]
    assert any("status=403" in line for line in info), info
    assert all("private-sentinel" not in line and "files.example.test" not in line for line in info), info
