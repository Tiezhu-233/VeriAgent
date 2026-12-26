import socket

import pytest


@pytest.fixture(autouse=True)
def prevent_network(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("Offline test attempted a network connection")

    connect = socket.socket.connect

    def local_only(sock, address):
        # Windows asyncio implements socketpair over the loopback adapter.
        if isinstance(address, tuple) and address[0] in ("127.0.0.1", "::1"):
            return connect(sock, address)
        deny()

    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket.socket, "connect", local_only)
    monkeypatch.setattr(socket, "getaddrinfo", deny)
