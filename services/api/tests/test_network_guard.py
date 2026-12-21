import socket

import pytest

from tests import conftest


@pytest.mark.parametrize("method", ["connect", "connect_ex"])
def test_offline_socket_guard_blocks_public_address_before_connect(monkeypatch, method):
    calls = []
    monkeypatch.setattr(socket.socket, method, lambda _sock, address: calls.append(address))
    conftest.install_network_guard(monkeypatch)
    with socket.socket() as sock:
        with pytest.raises(AssertionError, match="mock the repo boundary"):
            getattr(sock, method)(("8.8.8.8", 443))
        assert calls == []
        getattr(sock, method)(("127.0.0.1", 443))
    assert calls == [("127.0.0.1", 443)]


def test_offline_socket_guard_blocks_external_dns(monkeypatch):
    calls = []
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args: calls.append(args))
    conftest.install_network_guard(monkeypatch)
    with pytest.raises(AssertionError, match="mock the repo boundary"):
        socket.getaddrinfo("example.com", 443)
    assert calls == []


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="requires Unix sockets")
def test_offline_socket_guard_permits_unix_ipc(monkeypatch):
    calls = []
    monkeypatch.setattr(socket.socket, "connect", lambda _sock, address: calls.append(address))
    conftest.install_network_guard(monkeypatch)
    with socket.socket(socket.AF_UNIX) as sock:
        sock.connect("local-test.sock")
    assert calls == ["local-test.sock"]
