#!/usr/bin/env python3
"""Small HTTP/HTTPS egress proxy with an explicit host/IP policy.

The proxy is meant to live on a Docker internal network with a second
network that has outbound access.  It allows only domains from an allowlist,
always denies BeatSaver (including subdomains), non-global IP literals and
local/metadata hostnames.  Hostnames are resolved once, every resolved address
must be globally routable, and the upstream connection is made to the already
validated address (preventing DNS-rebinding TOCTOU races).
"""
from __future__ import annotations

import ipaddress
import json
import os
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import select
import socket
import sys
import urllib.parse

DEFAULT_ALLOW_FILE = Path(__file__).with_name("egress-allowlist.txt")
DEFAULT_BLOCK_FILE = Path(__file__).with_name("egress-blocklist.txt")

# Always enforced even when the blocklist file is missing or customized.
DEFAULT_DENY = ("beatsaver.com",)
BLOCKED_HOST_SUFFIXES = (
    "localhost",
    "localdomain",
    "local",
    "internal",
    "home.arpa",
    "lan",
    "intranet",
)
BLOCKED_HOST_NAMES = {
    "localhost",
    "metadata",
    "metadata.google.internal",
    "metadata.goog",
    "instance-data",
    "host.docker.internal",
    "gateway.docker.internal",
    "docker.for.win.localhost",
    "docker.for.mac.host.internal",
    "docker.for.mac.localhost",
}
ALLOWED_PORTS = {80, 443}
ALLOWED_CONNECT_PORTS = {443}


def normalize_host(host: str) -> str:
    if not isinstance(host, str):
        raise ValueError("host must be a string")
    value = host.strip().strip("[]").rstrip(".").lower()
    if not value:
        raise ValueError("empty host")
    if any(ord(ch) > 127 for ch in value):
        try:
            value = value.encode("idna").decode("ascii").lower().rstrip(".")
        except UnicodeError as exc:
            raise ValueError("invalid internationalized host") from exc
    if any(ch.isspace() or ch in "/\\" for ch in value):
        raise ValueError("invalid host")
    return value


def host_matches(host: str, patterns) -> bool:
    for raw in patterns:
        if not raw:
            continue
        pattern = raw.strip().lower().rstrip(".")
        if not pattern or pattern.startswith("#"):
            continue
        if pattern.startswith("*."):
            pattern = pattern[2:]
        elif pattern.startswith("."):
            pattern = pattern[1:]
        if host == pattern or host.endswith("." + pattern):
            return True
    return False


def _ip_literal(host: str):
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        return None


def is_global_ip(ip) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


def _read_pattern_file(path: Path | None) -> list[str]:
    if path is None or not path.is_file():
        return []
    patterns: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        value = line.split("#", 1)[0].strip()
        if value:
            patterns.append(value)
    return patterns


def _split_env_patterns(name: str) -> list[str]:
    value = os.environ.get(name, "")
    if not value:
        return []
    parts: list[str] = []
    for chunk in value.split(","):
        parts.extend(chunk.split())
    return [part for part in (p.strip() for p in parts) if part]


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str = ""
    addresses: tuple[str, ...] = ()


class Policy:
    def __init__(self, allow=(), deny=(), allow_all: bool = False):
        self.allow = tuple(allow)
        self.deny = tuple(dict.fromkeys([*DEFAULT_DENY, *deny]))
        self.allow_all = bool(allow_all)

    @classmethod
    def from_env(cls) -> "Policy":
        allow_file = Path(os.environ["EGRESS_ALLOW_FILE"]) if os.environ.get("EGRESS_ALLOW_FILE") else DEFAULT_ALLOW_FILE
        block_file = Path(os.environ["EGRESS_BLOCK_FILE"]) if os.environ.get("EGRESS_BLOCK_FILE") else DEFAULT_BLOCK_FILE
        allow = [*_read_pattern_file(allow_file), *_split_env_patterns("EGRESS_ALLOW_HOSTS")]
        deny = [*_read_pattern_file(block_file), *_split_env_patterns("EGRESS_BLOCK_HOSTS")]
        return cls(allow=allow, deny=deny, allow_all=os.environ.get("EGRESS_ALLOW_ALL") == "1")

    def static_check(self, host: str) -> tuple[str | None, str]:
        """Return (normalized_host, reason).  reason is empty when allowed."""
        try:
            normalized = normalize_host(host)
        except ValueError:
            return None, "invalid-host"
        ip = _ip_literal(normalized)
        if ip is not None:
            if not is_global_ip(ip):
                return normalized, "local-ip"
            if not self.allow_all and not host_matches(normalized, self.allow):
                return normalized, "ip-not-allowlisted"
            return normalized, ""
        if host_matches(normalized, self.deny):
            return normalized, "blocked-domain"
        if normalized in BLOCKED_HOST_NAMES:
            return normalized, "local-host"
        if any(normalized == suffix or normalized.endswith("." + suffix) for suffix in BLOCKED_HOST_SUFFIXES):
            return normalized, "local-host"
        if "." not in normalized:
            return normalized, "local-host"
        if not self.allow_all and not host_matches(normalized, self.allow):
            return normalized, "not-allowlisted"
        return normalized, ""

    def check(self, host: str, port: int, resolver=None, connect_only: bool = False) -> Decision:
        allowed_ports = ALLOWED_CONNECT_PORTS if connect_only else ALLOWED_PORTS
        if port not in allowed_ports:
            return Decision(False, "port-not-allowed")
        normalized, reason = self.static_check(host)
        if reason:
            return Decision(False, reason)
        ip = _ip_literal(normalized)
        if ip is not None:
            return Decision(True, "", (str(ip),))
        if resolver is None:
            resolver = socket.getaddrinfo
        try:
            infos = resolver(normalized, port, 0, socket.SOCK_STREAM)
        except OSError:
            return Decision(False, "dns-failed")
        addresses: list[str] = []
        for info in infos:
            try:
                address = info[4][0].split("%", 1)[0]
                resolved = ipaddress.ip_address(address)
            except (IndexError, ValueError):
                return Decision(False, "invalid-address")
            if not is_global_ip(resolved):
                return Decision(False, "local-ip")
            if address not in addresses:
                addresses.append(address)
        if not addresses:
            return Decision(False, "dns-failed")
        return Decision(True, "", tuple(addresses))


def split_authority(authority: str, default_port: int) -> tuple[str, int]:
    value = authority.strip()
    if not value:
        raise ValueError("empty authority")
    if value.startswith("["):
        end = value.find("]")
        if end < 0:
            raise ValueError("invalid IPv6 authority")
        host = value[1:end]
        rest = value[end + 1 :]
        if not rest:
            return host, default_port
        if not rest.startswith(":"):
            raise ValueError("invalid authority")
        port_text = rest[1:]
    elif value.count(":") == 1:
        host, port_text = value.rsplit(":", 1)
    elif value.count(":") > 1:
        return value, default_port
    else:
        return value, default_port
    if not host or not port_text:
        raise ValueError("invalid authority")
    port = int(port_text)
    if not 0 < port < 65536:
        raise ValueError("invalid port")
    return host, port


def _connect_any(addresses, port: int, timeout: float = 10.0) -> socket.socket | None:
    for address in addresses:
        family = socket.AF_INET6 if ":" in address else socket.AF_INET
        sock = socket.socket(family, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        try:
            sock.connect((address, port))
            return sock
        except OSError:
            sock.close()
    return None


def _relay(left: socket.socket, right: socket.socket, idle_timeout: float = 60.0) -> None:
    sockets = [left, right]
    try:
        while True:
            readable, _, _ = select.select(sockets, [], [], idle_timeout)
            if not readable:
                return
            for sock in readable:
                data = sock.recv(65536)
                other = right if sock is left else left
                if not data:
                    try:
                        other.shutdown(socket.SHUT_WR)
                    except OSError:
                        pass
                    sockets.remove(sock)
                    if not sockets:
                        return
                    continue
                other.sendall(data)
    except OSError:
        return


class ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "BeatBenchEgressProxy/1.0"
    policy: Policy = Policy()

    def log_message(self, fmt, *args):  # noqa: N802 - BaseHTTPRequestHandler API
        # Never log request paths, headers, or credentials.
        return

    def _log(self, verdict: str, host: str, port: int, reason: str) -> None:
        print(f"{verdict} {host}:{port} {reason}".rstrip(), file=sys.stderr, flush=True)

    def _send_error_json(self, status: int, reason: str) -> None:
        body = json.dumps({"error": reason}).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
            self.wfile.flush()
        self.close_connection = True

    def _deny(self, host: str, port: int, reason: str) -> None:
        self._log("DENY", host or "?", port or 0, reason)
        status = 502 if reason in ("dns-failed", "connect-failed", "invalid-address") else 403
        self._send_error_json(status, reason)

    def do_CONNECT(self):  # noqa: N802
        try:
            host, port = split_authority(self.path, 443)
        except ValueError:
            self._deny("?", 0, "invalid-authority")
            return
        decision = self.policy.check(host, port, connect_only=True)
        if not decision.allowed:
            self._deny(host, port, decision.reason)
            return
        upstream = _connect_any(decision.addresses, port)
        if upstream is None:
            self._deny(host, port, "connect-failed")
            return
        self._log("ALLOW", host, port, "connect")
        try:
            self.wfile.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            self.wfile.flush()
            _relay(self.connection, upstream)
        except OSError:
            pass
        finally:
            upstream.close()
            self.close_connection = True

    def _proxy_http(self):
        if not self.path.lower().startswith("http://"):
            self._deny("?", 0, "absolute-http-uri-required")
            return
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.scheme.lower() != "http":
            self._deny(parsed.hostname or "?", parsed.port or 0, "scheme-not-allowed")
            return
        try:
            host = parsed.hostname or ""
            port = parsed.port or 80
        except ValueError:
            self._deny("?", 0, "invalid-authority")
            return
        decision = self.policy.check(host, port)
        if not decision.allowed:
            self._deny(host, port, decision.reason)
            return
        transfer_encoding = self.headers.get("Transfer-Encoding", "").lower().strip()
        if transfer_encoding and transfer_encoding != "identity":
            self._deny(host, port, "transfer-encoding-not-supported")
            return
        content_length = 0
        if self.headers.get("Content-Length"):
            try:
                content_length = int(self.headers["Content-Length"])
            except ValueError:
                self._deny(host, port, "invalid-content-length")
                return
            if content_length < 0 or content_length > 32 * 1024 * 1024:
                self._deny(host, port, "request-body-too-large")
                return
        upstream = _connect_any(decision.addresses, port)
        if upstream is None:
            self._deny(host, port, "connect-failed")
            return
        self._log("ALLOW", host, port, self.command.lower())
        try:
            target = urllib.parse.urlunsplit(("", "", parsed.path or "/", parsed.query, ""))
            headers = []
            for key, value in self.headers.items():
                lower = key.lower()
                if lower in {
                    "proxy-connection",
                    "proxy-authorization",
                    "connection",
                    "keep-alive",
                    "transfer-encoding",
                }:
                    continue
                headers.append(f"{key}: {value}")
            headers.append("Connection: close")
            head = f"{self.command} {target} HTTP/1.1\r\n" + "\r\n".join(headers) + "\r\n\r\n"
            upstream.sendall(head.encode("latin-1", "replace"))
            remaining = content_length
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, 65536))
                if not chunk:
                    break
                upstream.sendall(chunk)
                remaining -= len(chunk)
            while True:
                chunk = upstream.recv(65536)
                if not chunk:
                    break
                self.connection.sendall(chunk)
        except OSError:
            pass
        finally:
            upstream.close()
            self.close_connection = True

    do_GET = _proxy_http
    do_HEAD = _proxy_http
    do_POST = _proxy_http
    do_PUT = _proxy_http
    do_OPTIONS = _proxy_http
    do_DELETE = _proxy_http


class ProxyServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, handler=ProxyHandler, policy: Policy | None = None):
        super().__init__(address, handler)
        handler.policy = policy or Policy.from_env()


def main() -> None:
    host = os.environ.get("PROXY_HOST", "0.0.0.0")
    port = int(os.environ.get("PROXY_PORT", "3128"))
    policy = Policy.from_env()
    server = ProxyServer((host, port), ProxyHandler, policy)
    print(
        f"egress-proxy listening on {host}:{port} "
        f"(allow={len(policy.allow)} deny={len(policy.deny)} allow_all={int(policy.allow_all)})",
        file=sys.stderr,
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
