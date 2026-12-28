"""Test bootstrap: import the plugin directory as the package ``qqbot_plugin``.

Works both under a full Hermes v1.1.0+ environment (``hermes_sdk`` + ``gateway``) and in
standalone local test runs where ``gateway`` is not installed.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

PACKAGE = "qqbot_plugin"
_ROOT = Path(__file__).resolve().parents[1]

sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _ROOT]


def _load_plugin_package():
    if PACKAGE in sys.modules:
        return sys.modules[PACKAGE]
    spec = importlib.util.spec_from_file_location(
        PACKAGE, _ROOT / "__init__.py", submodule_search_locations=[str(_ROOT)]
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE] = module
    spec.loader.exec_module(module)
    return module


_load_plugin_package()


class _RepoRootIsNotATestPackage:
    """Prevent pytest from collecting the plugin root ``__init__.py`` as a standalone test module."""

    @pytest.hookimpl(tryfirst=True)
    def pytest_collect_directory(self, path, parent):
        if Path(path).resolve() == _ROOT:
            return pytest.Dir.from_parent(parent, path=path)
        return None


def pytest_configure(config):
    config.addinivalue_line("markers", "plugin_registry: requires full Hermes gateway runtime")
    if not config.pluginmanager.has_plugin("qqbot-repo-root"):
        config.pluginmanager.register(_RepoRootIsNotATestPackage(), "qqbot-repo-root")


_QQ_ENV_PREFIXES = ("QQ_", "QQBOT_")


@pytest.fixture(autouse=True)
def _isolated_hermes_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name in [n for n in os.environ if n.startswith(_QQ_ENV_PREFIXES)]:
        monkeypatch.delenv(name, raising=False)
    yield home
