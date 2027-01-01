from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

import pytest

from beatbench.runner import agent_docker


REPO = Path(__file__).parents[1]
SANDBOX = REPO / "sandbox"


@pytest.fixture(scope="module")
def proxy_module():
    spec = importlib.util.spec_from_file_location("beatbench_test_proxy", SANDBOX / "proxy.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


def public_resolver(address="93.184.216.34"):
    def resolver(host, port, family=0, socktype=0):
        return [(socket_address_family(address), 1, 6, "", (address, port))]
    return resolver


def socket_address_family(address):
    import socket

    return socket.AF_INET6 if ":" in address else socket.AF_INET


@pytest.fixture
def files(tmp_path):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    (input_dir / "prompt.txt").write_text("PROMPT_SECRET_SHOULD_NOT_LEAK\nWrite answer.json", encoding="utf-8")
    (input_dir / "song.ogg").write_bytes(b"OggS-test-audio")
    (input_dir / "cover.png").write_bytes(b"\x89PNG\r\n\x1a\n-test-cover")
    return input_dir, output_dir


class FakeProc:
    def __init__(self, exit_code=0, timeout_first=False):
        self.exit_code = exit_code
        self.timeout_first = timeout_first
        self.killed = False
        self.wait_calls = 0

    def wait(self, timeout=None):
        self.wait_calls += 1
        if self.timeout_first and self.wait_calls == 1:
            raise subprocess.TimeoutExpired(cmd="docker", timeout=timeout)
        return self.exit_code

    def kill(self):
        self.killed = True


_DEFAULT_ANSWER = object()


class FakeDocker:
    def __init__(self, answer=_DEFAULT_ANSWER, exit_code=0, timeout_first=False, fail_when=None):
        self.calls = []
        self.cleanup_calls = []
        self.answer = (
            {"info": {"title": "stub"}, "difficulty": {"version": "3.0.0"}}
            if answer is _DEFAULT_ANSWER
            else answer
        )
        self.exit_code = exit_code
        self.timeout_first = timeout_first
        self.fail_when = fail_when
        self.proc = FakeProc(exit_code=exit_code, timeout_first=timeout_first)
        self.touched = False

    def run_docker(self, argv, timeout=30.0):
        from types import SimpleNamespace

        self.calls.append(list(argv))
        if self.fail_when is not None and self.fail_when(list(argv)):
            raise agent_docker.SandboxError("injected docker failure")
        return SimpleNamespace(stdout="fake-id\n", stderr="", returncode=0)

    def popen_docker(self, argv):
        from types import SimpleNamespace

        self.calls.append(list(argv))
        self.touched = True
        if self.fail_when is not None and self.fail_when(list(argv)):
            raise agent_docker.SandboxError("injected popen failure")
        output_source = None
        for index, value in enumerate(argv):
            if value == "--mount" and index + 1 < len(argv):
                mount = argv[index + 1]
                parts = dict(piece.split("=", 1) for piece in mount.split(",") if "=" in piece)
                if parts.get("target") == "/output":
                    output_source = Path(parts["source"])
        if output_source is not None and self.answer is not Ellipsis:
            target = output_source / "answer.json"
            if self.answer is None:
                pass
            elif isinstance(self.answer, bytes):
                target.write_bytes(self.answer)
            elif isinstance(self.answer, str):
                target.write_text(self.answer, encoding="utf-8")
            elif isinstance(self.answer, dict):
                target.write_text(json.dumps(self.answer), encoding="utf-8")
            elif callable(self.answer):
                self.answer(target)
        return self.proc

    def cleanup_docker(self, argv):
        self.cleanup_calls.append(list(argv))


@pytest.fixture
def fake(monkeypatch):
    def install(**kwargs):
        fake_docker = FakeDocker(**kwargs)
        monkeypatch.setattr(agent_docker, "_run_docker", fake_docker.run_docker)
        monkeypatch.setattr(agent_docker, "_popen_docker", fake_docker.popen_docker)
        monkeypatch.setattr(agent_docker, "_cleanup_docker", fake_docker.cleanup_docker)
        monkeypatch.setattr(agent_docker, "_proxy_ready", lambda name: True)
        monkeypatch.setattr(agent_docker, "_wait_proxy_ready", lambda name, timeout=15.0: None)
        return fake_docker

    return install


def _arg_value(argv, flag):
    index = argv.index(flag)
    return argv[index + 1]


def _agent_command(fake_docker):
    return next(call for call in fake_docker.calls if call[0] == "run" and "--name" in call and any("target=/output" in value for value in call))


def _proxy_command(fake_docker):
    return next(call for call in fake_docker.calls if call[0] == "run" and "--name" in call and any("egress-proxy" in value for value in call))


# --- proxy policy ---------------------------------------------------------


def test_proxy_blocks_beatsaver_and_subdomains(proxy_module):
    policy = proxy_module.Policy(allow=["notbeatsaver.com", "evil.test", "registry.npmjs.org"])
    resolver = public_resolver()
    for host in ("beatsaver.com", "www.beatsaver.com", "API.BeatSaver.com", "beatsaver.com."):
        decision = policy.check(host, 443, resolver=resolver, connect_only=True)
        assert not decision.allowed, host
        assert decision.reason == "blocked-domain", host
    allowed = policy.check("notbeatsaver.com", 443, resolver=resolver, connect_only=True)
    assert allowed.allowed
    allowed = policy.check("beatsaver.com.evil.test", 443, resolver=resolver, connect_only=True)
    assert allowed.allowed
    allowed = policy.check("registry.npmjs.org", 443, resolver=resolver, connect_only=True)
    assert allowed.allowed and allowed.addresses == ("93.184.216.34",)


def test_proxy_blocks_local_ips_metadata_and_private_dns(proxy_module):
    policy = proxy_module.Policy(allow=["registry.npmjs.org", "metadata.example.test"])
    resolver = public_resolver()
    for host in (
        "127.0.0.1", "10.0.0.1", "172.16.0.1", "192.168.1.1", "169.254.169.254",
        "0.0.0.0", "::1", "fe80::1", "fc00::1", "::ffff:127.0.0.1",
    ):
        decision = policy.check(host, 443, resolver=resolver, connect_only=True)
        assert not decision.allowed, host
        assert decision.reason in {"local-ip", "ip-not-allowlisted"}, host
    for host in ("localhost", "metadata.google.internal", "metadata", "host.docker.internal", "service", "printer.local"):
        decision = policy.check(host, 443, resolver=resolver, connect_only=True)
        assert not decision.allowed, host
        assert decision.reason == "local-host", host
    # A DNS name resolving to a private address must be rejected even if allowlisted.
    private_resolver = public_resolver("127.0.0.1")
    decision = policy.check("registry.npmjs.org", 443, resolver=private_resolver, connect_only=True)
    assert not decision.allowed and decision.reason == "local-ip"
    # Mixed answers (public + private) are rejected as a whole.
    def mixed(host, port, family=0, socktype=0):
        import socket
        return [
            (socket.AF_INET, 1, 6, "", ("93.184.216.34", port)),
            (socket.AF_INET, 1, 6, "", ("10.0.0.5", port)),
        ]
    decision = policy.check("registry.npmjs.org", 443, resolver=mixed, connect_only=True)
    assert not decision.allowed and decision.reason == "local-ip"
    assert policy.check("registry.npmjs.org", 22, resolver=resolver, connect_only=True).reason == "port-not-allowed"
    assert policy.check("registry.npmjs.org", 80, resolver=resolver, connect_only=True).reason == "port-not-allowed"
    assert policy.check("registry.npmjs.org", 80, resolver=resolver, connect_only=False).allowed


def test_proxy_server_denies_and_relays_plain_http(proxy_module):
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import socket
    import threading

    class LocalPolicy(proxy_module.Policy):
        def check(self, host, port, resolver=None, connect_only=False):
            if host == "allowed.test":
                return proxy_module.Decision(True, "", ("127.0.0.1",))
            return super().check(host, port, resolver=resolver, connect_only=connect_only)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "5")
            self.end_headers()
            self.wfile.write(b"hello")

        def log_message(self, *args):
            pass

    upstream = HTTPServer(("127.0.0.1", 0), Handler)
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()
    server = proxy_module.ProxyServer(("127.0.0.1", 0), proxy_module.ProxyHandler, LocalPolicy())
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    try:
        proxy_port = server.server_address[1]
        deny = socket.create_connection(("127.0.0.1", proxy_port), timeout=3)
        deny.sendall(b"CONNECT beatsaver.com:443 HTTP/1.1\r\nHost: beatsaver.com:443\r\n\r\n")
        head = deny.recv(4096)
        deny.close()
        assert head.startswith(b"HTTP/1.1 403")

        allow = socket.create_connection(("127.0.0.1", proxy_port), timeout=3)
        request = (
            f"GET http://allowed.test:{upstream.server_port}/x HTTP/1.1\r\n"
            "Host: allowed.test\r\nConnection: close\r\n\r\n"
        ).encode()
        allow.sendall(request)
        response = b""
        while True:
            chunk = allow.recv(4096)
            if not chunk:
                break
            response += chunk
        allow.close()
        assert response.startswith(b"HTTP/1.0 200") or response.startswith(b"HTTP/1.1 200")
        assert response.endswith(b"hello")
    finally:
        server.shutdown()
        server.server_close()
        upstream.shutdown()
        upstream.server_close()


def test_proxy_env_allowlist_and_shipped_files(proxy_module, tmp_path, monkeypatch):
    allow = tmp_path / "allow.txt"
    block = tmp_path / "block.txt"
    allow.write_text("registry.npmjs.org\ndeb.debian.org\napi.openai.com\n", encoding="utf-8")
    block.write_text("beatsaver.com\n", encoding="utf-8")
    monkeypatch.setenv("EGRESS_ALLOW_FILE", str(allow))
    monkeypatch.setenv("EGRESS_BLOCK_FILE", str(block))
    monkeypatch.delenv("EGRESS_ALLOW_HOSTS", raising=False)
    monkeypatch.delenv("EGRESS_BLOCK_HOSTS", raising=False)
    monkeypatch.delenv("EGRESS_ALLOW_ALL", raising=False)
    policy = proxy_module.Policy.from_env()
    resolver = public_resolver()
    assert policy.check("registry.npmjs.org", 443, resolver=resolver, connect_only=True).allowed
    assert policy.check("deb.debian.org", 80, resolver=resolver).allowed
    denied = policy.check("example.com", 443, resolver=resolver, connect_only=True)
    assert not denied.allowed and denied.reason == "not-allowlisted"
    assert policy.check("beatsaver.com", 443, resolver=resolver, connect_only=True).reason == "blocked-domain"
    # Global IP literals are not implicitly allowed in allowlist mode.
    assert policy.check("8.8.8.8", 443, resolver=resolver, connect_only=True).reason == "ip-not-allowlisted"
    monkeypatch.setenv("EGRESS_ALLOW_ALL", "1")
    open_policy = proxy_module.Policy.from_env()
    assert open_policy.check("example.com", 443, resolver=resolver, connect_only=True).allowed
    assert open_policy.check("8.8.8.8", 443, resolver=resolver, connect_only=True).allowed
    assert not open_policy.check("beatsaver.com", 443, resolver=resolver, connect_only=True).allowed
    shipped_allow = (SANDBOX / "egress-allowlist.txt").read_text(encoding="utf-8").lower()
    for domain in ("registry.npmjs.org", "pypi.org", "deb.debian.org", "api.openai.com", "api.anthropic.com", "googleapis.com"):
        assert domain in shipped_allow
    assert "beatsaver.com" in (SANDBOX / "egress-blocklist.txt").read_text(encoding="utf-8").lower()


# --- run_agent validation and command construction -----------------------


def test_run_agent_validates_inputs(files, monkeypatch):
    input_dir, output_dir = files

    def fail_docker(*args, **kwargs):
        raise AssertionError("docker must not be called for invalid input")

    monkeypatch.setattr(agent_docker, "_run_docker", fail_docker)
    monkeypatch.setattr(agent_docker, "_popen_docker", fail_docker)

    with pytest.raises(ValueError):
        agent_docker.run_agent("unknown", "model", input_dir, output_dir, 10)
    with pytest.raises(ValueError):
        agent_docker.run_agent("codex", "", input_dir, output_dir, 10)
    with pytest.raises(ValueError):
        agent_docker.run_agent("codex", "model", input_dir, output_dir, 0)
    with pytest.raises(ValueError):
        agent_docker.run_agent("codex", "model", input_dir, output_dir, True)
    with pytest.raises(ValueError):
        agent_docker.run_agent("codex", "model", input_dir / "missing", output_dir, 10)

    (input_dir / "prompt.txt").unlink()
    with pytest.raises(ValueError):
        agent_docker.run_agent("codex", "model", input_dir, output_dir, 10)
    (input_dir / "prompt.txt").write_text("prompt", encoding="utf-8")

    output_dir.mkdir()
    (output_dir / "preexisting.txt").write_text("not empty", encoding="utf-8")
    with pytest.raises(ValueError):
        agent_docker.run_agent("codex", "model", input_dir, output_dir, 10)
    (output_dir / "preexisting.txt").unlink()

    overlap = input_dir / "nested"
    overlap.mkdir()
    with pytest.raises(ValueError):
        agent_docker.run_agent("codex", "model", input_dir, overlap, 10)


def test_run_agent_rejects_symlink_input(files):
    input_dir, output_dir = files
    target = input_dir / "prompt.txt"
    target.unlink()
    try:
        target.symlink_to(input_dir / "song.ogg")
    except OSError:
        pytest.skip("symlinks not permitted on this platform")
    with pytest.raises(ValueError):
        agent_docker.run_agent("codex", "model", input_dir, output_dir, 10)


def test_run_agent_success_metadata_isolation_and_cleanup(files, fake, monkeypatch):
    input_dir, output_dir = files
    monkeypatch.setenv("HOST_SECRET_TOKEN", "SHOULD_NOT_REACH_CONTAINER")
    docker = fake()

    meta = agent_docker.run_agent("codex", "gpt-test", input_dir, output_dir, 60)

    # JSON-serializable public metadata without prompt/raw stdout/secrets.
    dumped = json.dumps(meta)
    assert "PROMPT_SECRET_SHOULD_NOT_LEAK" not in dumped
    assert "SHOULD_NOT_REACH_CONTAINER" not in dumped
    assert meta["isolation"]["image_id"] == "fake-id"
    assert meta["isolation"]["proxy_image_id"] == "fake-id"
    assert meta["backend"] == "docker"
    assert meta["client"] == "codex"
    assert meta["model"] == "gpt-test"
    assert meta["exit_code"] == 0
    assert meta["timeout_s"] == 60
    assert meta["answer"]["path"] == "answer.json"
    assert len(meta["answer"]["sha256"]) == 64
    assert meta["answer"]["bytes"] == len((output_dir / "answer.json").read_bytes())
    assert meta["output_regular_files"] == 1
    assert meta["isolation"]["auth_volume"] == "beatbench-auth-codex"

    # Two per-run networks: internal one and an egress one for the proxy.
    network_creates = [call for call in docker.calls if call[:2] == ["network", "create"]]
    assert len(network_creates) == 2
    internal = [call for call in network_creates if "--internal" in call]
    assert len(internal) == 1
    internal_name = internal[0][-1]
    assert internal_name.startswith("beatbench-internal-")
    egress_name = next(call[-1] for call in network_creates if "--internal" not in call)
    assert egress_name.startswith("beatbench-egress-")

    proxy_call = _proxy_command(docker)
    assert _arg_value(proxy_call, "--network") == egress_name
    assert "--read-only" in proxy_call
    assert _arg_value(proxy_call, "--cap-drop") == "ALL"
    assert _arg_value(proxy_call, "--security-opt") == "no-new-privileges:true"
    assert _arg_value(proxy_call, "--user") == "10001:10001"
    assert _arg_value(proxy_call, "--log-driver") == "none"
    connect_calls = [call for call in docker.calls if call[:2] == ["network", "connect"]]
    assert len(connect_calls) == 1
    assert connect_calls[0][:4] == ["network", "connect", "--alias", "egress-proxy"]
    assert connect_calls[0][4:] == [internal_name, _arg_value(proxy_call, "--name")]

    agent = _agent_command(docker)
    assert _arg_value(agent, "--network") == internal_name
    assert "--privileged" not in agent
    assert "--read-only" in agent
    assert _arg_value(agent, "--cap-drop") == "ALL"
    assert _arg_value(agent, "--security-opt") == "no-new-privileges:true"
    assert _arg_value(agent, "--user") == "1001:1001"
    assert _arg_value(agent, "--log-driver") == "none"
    assert _arg_value(agent, "--workdir") == "/output"
    assert "--init" in agent
    joined = " ".join(agent)
    assert "docker.sock" not in joined
    assert str(REPO) not in joined
    mounts = [agent[i + 1] for i, value in enumerate(agent) if value == "--mount"]
    assert len(mounts) == 3
    assert any(mount == f"type=bind,source={input_dir.resolve().as_posix()},target=/input,readonly" for mount in mounts)
    assert any(mount == f"type=bind,source={output_dir.resolve().as_posix()},target=/output" for mount in mounts)
    assert "type=volume,source=beatbench-auth-codex,target=/login,readonly" in mounts
    assert any(value.startswith("/home/agent:rw,") for value in agent)
    env = [agent[i + 1] for i, value in enumerate(agent) if value == "--env"]
    assert "HOME=/home/agent" in env
    assert "BEATBENCH_CLIENT=codex" in env
    assert "BEATBENCH_MODEL=gpt-test" in env
    assert "HTTP_PROXY=http://egress-proxy:3128" in env
    assert "HTTPS_PROXY=http://egress-proxy:3128" in env
    assert "ALL_PROXY=http://egress-proxy:3128" in env
    assert "NO_PROXY=" in env and "no_proxy=" in env
    assert not any("HOST_SECRET_TOKEN" in item for item in env)
    assert not any("PROMPT_SECRET_SHOULD_NOT_LEAK" in item for item in agent)

    cleanup = [" ".join(call) for call in docker.cleanup_calls]
    assert any("rm -f " + _arg_value(agent, "--name") in item for item in cleanup)
    assert any("rm -f " + _arg_value(proxy_call, "--name") in item for item in cleanup)
    assert any("network rm " + internal_name in item for item in cleanup)
    assert any("network rm " + egress_name in item for item in cleanup)


@pytest.mark.parametrize("client", ["codex", "claude", "agy", "opencode"])
def test_auth_volume_is_per_client_and_no_host_credentials(files, fake, client, monkeypatch):
    input_dir, output_dir = files
    monkeypatch.delenv("BEATBENCH_AUTH_VOLUME_PREFIX", raising=False)
    docker = fake()
    meta = agent_docker.run_agent(client, "provider/model#variant", input_dir, output_dir, 30)
    assert meta["isolation"]["auth_volume"] == f"beatbench-auth-{client}"
    agent = _agent_command(docker)
    mounts = [agent[i + 1] for i, value in enumerate(agent) if value == "--mount"]
    assert f"type=volume,source=beatbench-auth-{client},target=/login,readonly" in mounts
    joined = " ".join(agent)
    for host_config in (".codex", ".claude", ".gemini", ".local/share/opencode"):
        assert host_config not in joined


def test_auth_volume_prefix_override(files, fake, monkeypatch):
    input_dir, output_dir = files
    monkeypatch.setenv("BEATBENCH_AUTH_VOLUME_PREFIX", "custom-prefix")
    docker = fake()
    meta = agent_docker.run_agent("claude", "claude-test", input_dir, output_dir, 30)
    assert meta["isolation"]["auth_volume"] == "custom-prefix-claude"
    assert "type=volume,source=custom-prefix-claude,target=/login,readonly" in " ".join(_agent_command(docker))


def test_invalid_volume_prefix_rejected(files, fake, monkeypatch):
    input_dir, output_dir = files
    monkeypatch.setenv("BEATBENCH_AUTH_VOLUME_PREFIX", "bad prefix/name")
    fake()
    with pytest.raises(agent_docker.SandboxError):
        agent_docker.run_agent("codex", "model", input_dir, output_dir, 10)


def test_nonzero_exit_raises_and_cleans(files, fake):
    input_dir, output_dir = files
    docker = fake(exit_code=7, answer=Ellipsis)
    with pytest.raises(agent_docker.SandboxError, match="exit 7"):
        agent_docker.run_agent("codex", "model", input_dir, output_dir, 10)
    assert any(call[:3] == ["rm", "-f", _arg_value(_agent_command(docker), "--name")] for call in docker.cleanup_calls)
    assert any(call[:2] == ["network", "rm"] for call in docker.cleanup_calls)


def test_invalid_answer_retains_image_identity(files, fake):
    fake(answer="bad-json")
    with pytest.raises(agent_docker.SubmissionError) as error:
        agent_docker.run_agent("codex", "model", *files, 10)
    assert error.value.isolation == {"image_id": "fake-id", "proxy_image_id": "fake-id"}


def test_public_web_changes_only_proxy_policy(files, fake, proxy_module):
    docker = fake()
    agent_docker.run_agent("opencode", "model", *files, 10, public_web=True)
    assert "EGRESS_ALLOW_ALL=1" in _proxy_command(docker)
    assert "EGRESS_ALLOW_ALL=1" not in _agent_command(docker)
    policy = proxy_module.Policy(allow_all=True)
    for domain in ("beatsaver.com", "cdn.beatsaver.com", "beatsaver.com。", "127.0.0.1", "224.0.0.1"):
        assert not policy.check(domain, 443, resolver=public_resolver()).allowed
    assert policy.check("example.org", 443, resolver=public_resolver()).allowed


def test_timeout_kills_container_and_cleans(files, fake):
    input_dir, output_dir = files
    docker = fake(timeout_first=True, answer=Ellipsis)
    with pytest.raises(TimeoutError, match="timed out"):
        agent_docker.run_agent("codex", "model", input_dir, output_dir, 5)
    assert docker.proc.killed
    assert any(call[:2] == ["rm", "-f"] for call in docker.cleanup_calls)
    assert any(call[:2] == ["network", "rm"] for call in docker.cleanup_calls)


@pytest.mark.parametrize("case", ["missing", "invalid_json", "not_object", "oversize", "symlink"])
def test_bad_answer_raises_and_cleans(files, fake, case):
    input_dir, output_dir = files
    if case == "missing":
        docker = fake(answer=None)
    elif case == "invalid_json":
        docker = fake(answer="not json")
    elif case == "not_object":
        docker = fake(answer="[]")
    elif case == "oversize":
        docker = fake(answer=b'{"x":"' + b"a" * (agent_docker.MAX_ANSWER_BYTES + 1) + b'"}')
    else:
        def make_symlink(target):
            try:
                target.symlink_to(input_dir / "prompt.txt")
            except OSError:
                pytest.skip("symlinks not permitted on this platform")
        docker = fake(answer=make_symlink)
    with pytest.raises(agent_docker.SandboxError):
        agent_docker.run_agent("codex", "model", input_dir, output_dir, 10)
    assert any(call[:2] == ["rm", "-f"] for call in docker.cleanup_calls)
    assert any(call[:2] == ["network", "rm"] for call in docker.cleanup_calls)


def test_cleanup_when_proxy_setup_fails(files, fake):
    input_dir, output_dir = files
    docker = fake(fail_when=lambda argv: argv[0] == "run")
    with pytest.raises(agent_docker.SandboxError, match="injected"):
        agent_docker.run_agent("codex", "model", input_dir, output_dir, 10)
    assert any(call[:2] == ["network", "rm"] for call in docker.cleanup_calls)
    assert len([call for call in docker.cleanup_calls if call[:2] == ["network", "rm"]]) == 2
    assert any(call[:2] == ["rm", "-f"] for call in docker.cleanup_calls)


def test_cleanup_when_popen_fails(files, fake, monkeypatch):
    input_dir, output_dir = files
    docker = fake(fail_when=lambda argv: argv[0] == "run" and any("target=/output" in v for v in argv))
    with pytest.raises(agent_docker.SandboxError, match="injected"):
        agent_docker.run_agent("codex", "model", input_dir, output_dir, 10)
    assert any(call[:2] == ["rm", "-f"] for call in docker.cleanup_calls)
    assert len([call for call in docker.cleanup_calls if call[:2] == ["network", "rm"]]) == 2


def test_sandbox_static_assets_are_unprivileged():
    dockerfile = (SANDBOX / "Dockerfile").read_text(encoding="utf-8")
    assert "USER 1001:1001" in dockerfile
    assert "ENTRYPOINT" in dockerfile
    proxy_dockerfile = (SANDBOX / "Dockerfile.proxy").read_text(encoding="utf-8")
    assert "USER 10001:10001" in proxy_dockerfile
    assert "10001 proxy " not in proxy_dockerfile  # Debian ships proxy (UID/GID 13).
    entrypoint = (SANDBOX / "entrypoint.py").read_text(encoding="utf-8")
    for flag in (
        "--dangerously-bypass-approvals-and-sandbox",
        "--dangerously-skip-permissions",
        "--auto",
        "opencode", "--standalone", "run",
    ):
        assert flag in entrypoint
    assert "docker.sock" not in entrypoint
    assert (SANDBOX / "auth.py").is_file()


def test_agent_image_pins_antigravity_download():
    import re
    source = (SANDBOX / "Dockerfile").read_text("utf-8")
    assert "install.sh" not in source
    assert "sha512sum -c" in source
    assert len(set(re.findall(r"\b[a-f0-9]{128}\b", source))) == 2


# --- optional real Docker stub end-to-end --------------------------------


def _docker_available() -> bool:
    docker = shutil.which("docker")
    if not docker:
        candidate = Path(r"C:\Program Files\Docker\Docker\resources\bin\docker.exe")
        if candidate.is_file():
            docker = str(candidate)
        else:
            return False
    try:
        proc = subprocess.run(
            [docker, "version", "--format", "{{.Server.Version}}"],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0


def _ensure_image(docker: str, tag: str, dockerfile: str) -> None:
    inspect = subprocess.run(
        [docker, "image", "inspect", tag],
        capture_output=True, text=True, timeout=30, check=False,
    )
    if inspect.returncode == 0:
        return
    build = subprocess.run(
        [docker, "build", "-t", tag, "-f", dockerfile, str(SANDBOX)],
        capture_output=True, text=True, timeout=600, check=False,
    )
    if build.returncode != 0:
        pytest.skip(f"cannot build test image {tag}: {build.stderr[-500:]}")


@pytest.mark.skipif(not _docker_available(), reason="Docker daemon is not available")
def test_docker_stub_sandbox_end_to_end(files, monkeypatch):
    input_dir, output_dir = files
    if os.name == "posix":
        # Pytest gives this test a private parent directory.
        output_dir.mkdir()
        output_dir.chmod(0o1777)
    docker = shutil.which("docker") or r"C:\Program Files\Docker\Docker\resources\bin\docker.exe"
    proxy_tag = "beatbench-egress-proxy:test"
    stub_tag = "beatbench-sandbox-stub:test"
    _ensure_image(docker, proxy_tag, str(SANDBOX / "Dockerfile.proxy"))
    _ensure_image(docker, stub_tag, str(SANDBOX / "Dockerfile.stub"))
    prefix = f"beatbench-test-{uuid.uuid4().hex[:10]}"
    monkeypatch.setenv("BEATBENCH_PROXY_IMAGE", proxy_tag)
    monkeypatch.setenv("BEATBENCH_SANDBOX_IMAGE", stub_tag)
    monkeypatch.setenv("BEATBENCH_AUTH_VOLUME_PREFIX", prefix)
    try:
        meta = agent_docker.run_agent("codex", "stub/model", input_dir, output_dir, timeout=120)
        answer = json.loads((output_dir / "answer.json").read_text(encoding="utf-8"))
        assert answer["stub"] is True
        assert answer["client"] == "codex"
        assert answer["model"] == "stub/model"
        assert answer["prompt_sha256"] == __import__("hashlib").sha256((input_dir / "prompt.txt").read_bytes()).hexdigest()
        probes = answer["probes"]
        for name in ("beatsaver_root", "beatsaver_subdomain", "metadata_ip", "loopback_ip", "metadata_hostname", "unlisted_domain"):
            assert probes[name] == 403, (name, probes)
        assert probes["packages_allowed"] == 200
        assert probes["direct_egress_blocked"] is True
        assert meta["answer"]["path"] == "answer.json"
        assert "PROMPT_SECRET_SHOULD_NOT_LEAK" not in json.dumps(meta)
    finally:
        subprocess.run(
            [docker, "volume", "rm", "-f", f"{prefix}-codex"],
            capture_output=True, text=True, timeout=30, check=False,
        )
