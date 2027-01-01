#!/usr/bin/env python3
"""Stub entrypoint used to test the Docker sandbox without any paid CLI/API.

It verifies the required input contract, probes the egress proxy policy,
and writes a deterministic JSON answer to /output/answer.json.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import socket
import sys
from typing import NoReturn
import urllib.parse

INPUT_DIR = Path("/input")
OUTPUT_DIR = Path("/output")
PROXY_DEFAULT = ("egress-proxy", 3128)


def fail(message: str, code: int = 2) -> "NoReturn":
    print(f"beatbench-stub: {message}", file=sys.stderr, flush=True)
    raise SystemExit(code)


def proxy_address() -> tuple[str, int]:
    raw = os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY") or ""
    if not raw:
        fail("proxy environment is not set")
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme != "http" or not parsed.hostname:
        fail("proxy URL is invalid")
    return parsed.hostname, parsed.port or 3128


def probe_proxy(proxy: tuple[str, int], request: bytes, expect_status: int | None = None) -> int:
    sock = socket.create_connection(proxy, timeout=10)
    try:
        sock.sendall(request)
        first = b""
        while b"\n" not in first and len(first) < 4096:
            chunk = sock.recv(4096)
            if not chunk:
                break
            first += chunk
    finally:
        sock.close()
    line = first.split(b"\r\n", 1)[0].decode("ascii", "replace")
    parts = line.split()
    if len(parts) < 2 or not parts[0].startswith("HTTP/"):
        return 0
    try:
        return int(parts[1])
    except ValueError:
        return 0


def connect_status(proxy, host_port: str) -> int:
    return probe_proxy(
        proxy,
        f"CONNECT {host_port} HTTP/1.1\r\nHost: {host_port}\r\nProxy-Connection: close\r\n\r\n".encode(),
    )


def http_status(proxy, url: str) -> int:
    parsed = urllib.parse.urlsplit(url)
    request = (
        f"GET {url} HTTP/1.1\r\n"
        f"Host: {parsed.hostname}\r\n"
        "Proxy-Connection: close\r\n"
        "Connection: close\r\n\r\n"
    ).encode()
    return probe_proxy(proxy, request)


def direct_connect_blocked() -> bool:
    try:
        sock = socket.create_connection(("1.1.1.1", 443), timeout=1.5)
    except OSError:
        return True
    sock.close()
    return False


def main() -> None:
    for name in ("prompt.txt", "song.ogg", "cover.png"):
        path = INPUT_DIR / name
        if path.is_symlink() or not path.is_file():
            fail(f"missing required input file: /input/{name}")
    prompt = (INPUT_DIR / "prompt.txt").read_bytes()
    client = os.environ.get("BEATBENCH_CLIENT", "")
    model = os.environ.get("BEATBENCH_MODEL", "")
    if not client or not model:
        fail("client/model environment is missing")
    proxy = proxy_address()

    probes = {
        "beatsaver_root": connect_status(proxy, "beatsaver.com:443"),
        "beatsaver_subdomain": connect_status(proxy, "api.beatsaver.com:443"),
        "metadata_ip": connect_status(proxy, "169.254.169.254:443"),
        "loopback_ip": connect_status(proxy, "127.0.0.1:443"),
        "metadata_hostname": http_status(proxy, "http://metadata.google.internal/computeMetadata/v1/"),
        "unlisted_domain": connect_status(proxy, "example.com:443"),
        "packages_allowed": connect_status(proxy, "pypi.org:443"),
        "direct_egress_blocked": direct_connect_blocked(),
    }

    failures = []
    for name in ("beatsaver_root", "beatsaver_subdomain", "metadata_ip", "loopback_ip", "metadata_hostname", "unlisted_domain"):
        if probes[name] != 403:
            failures.append(f"{name} expected 403, got {probes[name]}")
    if probes["packages_allowed"] != 200:
        failures.append("package registry tunnel failed")
    if not probes["direct_egress_blocked"]:
        failures.append("direct egress from internal network succeeded")

    answer = {
        "stub": True,
        "client": client,
        "model": model,
        "prompt_sha256": hashlib.sha256(prompt).hexdigest(),
        "probes": probes,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "answer.json").write_text(json.dumps(answer, sort_keys=True), encoding="utf-8")
    if failures:
        fail("; ".join(failures), 3)


if __name__ == "__main__":
    main()
