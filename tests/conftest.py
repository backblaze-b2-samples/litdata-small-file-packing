import ipaddress
import os
import socket
from threading import Event

import pytest
from fake_s3 import FakeS3


def _live_b2(request):
    return request.node.get_closest_marker("live") is not None and os.getenv("RUN_LIVE_B2_TESTS") == "1"


@pytest.fixture(autouse=True)
def isolate_b2(monkeypatch, tmp_path, request):
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    if _live_b2(request):
        return
    for name in tuple(os.environ):
        if name.startswith("B2_"):
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)


@pytest.fixture(autouse=True)
def deny_external_network(monkeypatch, request):
    if not _live_b2(request):
        install_network_guard(monkeypatch)


def install_network_guard(monkeypatch):
    message = "External network access is forbidden in offline tests"

    def is_loopback(host):
        if host in (None, "", "localhost", b"localhost"):
            return True
        try:
            return ipaddress.ip_address(host).is_loopback
        except ValueError:
            return False

    def guard_connect(connect):
        def blocked_connect(sock, address, *args, **kwargs):
            if sock.family != socket.AF_UNIX and not is_loopback(address[0]):
                raise AssertionError(message)
            return connect(sock, address, *args, **kwargs)

        return blocked_connect

    real_lookup = socket.getaddrinfo

    def blocked_lookup(host, *args, **kwargs):
        if not is_loopback(host):
            raise AssertionError(message)
        return real_lookup(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guard_connect(socket.socket.connect))
    monkeypatch.setattr(socket.socket, "connect_ex", guard_connect(socket.socket.connect_ex))
    monkeypatch.setattr(socket, "getaddrinfo", blocked_lookup)


@pytest.fixture
def configured(monkeypatch):
    for name, value in {
        "B2_APPLICATION_KEY_ID": "fixture-id",
        "B2_APPLICATION_KEY": "fixture-secret",
        "B2_BUCKET_NAME": "fixture-bucket",
        "B2_REGION": "fixture-region",
        "B2_SAMPLE_ROOT": "sample/fixture/",
    }.items():
        monkeypatch.setenv(name, value)


@pytest.fixture
def upload_backoff(monkeypatch):
    from b2_dataset_chunks import storage

    delays = []

    class RecordingEvent(Event):
        def wait(self, timeout=None):
            delays.append(timeout)
            return self.is_set()

    monkeypatch.setattr(storage, "Event", RecordingEvent)
    return delays


@pytest.fixture
def s3(monkeypatch, configured):
    from b2_dataset_chunks import storage

    fake = FakeS3()
    monkeypatch.setattr(storage, "make_s3_client", lambda config: fake)
    return fake
