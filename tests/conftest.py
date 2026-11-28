"""Shared by every test: nothing a test runs may use the network, or see the settings of whoever runs it."""

import socket

import pytest


class NetworkAccessError(BaseException):
    """
    Raised when a test tries to use the network. It is not an Exception, so the broad "except Exception" handlers
    in the tool cannot hide it.
    """


@pytest.fixture(autouse=True)
def refuse_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise NetworkAccessError("A test tried to use the network.")

    for name in ("connect", "connect_ex", "sendto"):
        monkeypatch.setattr(socket.socket, name, refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


@pytest.fixture(autouse=True)
def isolate_home(monkeypatch, tmp_path_factory):
    """
    The kickstart token can come from AGY_KICKSTART_TOKEN and ~/.kickstart_token, so each test starts with neither:
    an empty home folder and no token in the environment. A test that needs one sets it itself.
    """
    monkeypatch.delenv("AGY_KICKSTART_TOKEN", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))
