"""Shared by every test: nothing a test runs may use the network."""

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
