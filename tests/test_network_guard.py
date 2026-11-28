"""
Every test runs with the network refused, so a change that starts contacting a server fails the suite instead of
reaching the server. The refusal must also survive the broad "except Exception" handlers the tool uses.
"""

import socket

import pytest
from hypothesis import given, strategies as st

from conftest import NetworkAccessError

HOSTS = ["127.0.0.1", "::1", "localhost", "example.com", "", " ", "\x00", "256.256.256.256"]


@pytest.mark.parametrize("host", HOSTS)
def test_name_lookups_are_refused(host):
    with pytest.raises(NetworkAccessError):
        socket.getaddrinfo(host, 80)


@pytest.mark.parametrize("host", HOSTS)
def test_connections_by_name_are_refused(host):
    with pytest.raises(NetworkAccessError):
        socket.create_connection((host, 80), timeout=1)


@pytest.mark.parametrize("call", ["connect", "connect_ex"])
def test_direct_connections_are_refused(call):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        with pytest.raises(NetworkAccessError):
            getattr(sock, call)(("127.0.0.1", 9))


def test_datagrams_are_refused():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        with pytest.raises(NetworkAccessError):
            sock.sendto(b"payload", ("127.0.0.1", 9))


def test_a_refused_connection_cannot_be_hidden_by_a_broad_handler():
    def code_that_hides_its_errors():
        try:
            socket.create_connection(("127.0.0.1", 9), timeout=1)
        except Exception:
            return "hidden"
        return "connected"

    with pytest.raises(NetworkAccessError):
        code_that_hides_its_errors()


@given(st.integers(min_value=0, max_value=65535))
def test_no_port_is_reachable(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        with pytest.raises(NetworkAccessError):
            sock.connect(("127.0.0.1", port))
