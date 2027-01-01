"""Isolated Docker runner for native-agent and OpenCode benchmark tracks.

Public API::

    run_agent(client, model, input_dir, output_dir, timeout) -> dict

The container gets only the isolated ``input_dir`` read-only at ``/input``, an
empty ``output_dir`` read-write at ``/output``, and a per-client named Docker
volume for manually performed CLI authentication read-only at ``/login``. It is
never privileged, receives no Docker socket, no host credential paths and no
project checkout.  Network access goes only through a separate egress proxy on
a Docker internal network.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import time
import uuid

CLIENTS = ("codex", "claude", "agy", "opencode")
REQUIRED_INPUTS = ("prompt.txt", "song.ogg", "cover.png")
DEFAULT_IMAGE = "beatbench-agent-sandbox:latest"
DEFAULT_PROXY_IMAGE = "beatbench-egress-proxy:latest"
DEFAULT_AUTH_PREFIX = "beatbench-auth"
PROXY_ALIAS = "egress-proxy"
PROXY_PORT = 3128
AGENT_USER = "1001:1001"
MAX_ANSWER_BYTES = 8 * 1024 * 1024
_VOLUME_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class SandboxError(RuntimeError):
    """Docker sandbox setup, execution, or output-contract failure."""


class SubmissionError(SandboxError):
    """The client exited successfully but did not submit a usable file."""


def _docker_exe() -> str:
    configured = os.environ.get("BEATBENCH_DOCKER_EXE")
    if configured:
        return configured
    found = shutil.which("docker")
    if found:
        return found
    if os.name == "nt":
        candidate = Path(r"C:\Program Files\Docker\Docker\resources\bin\docker.exe")
        if candidate.is_file():
            return str(candidate)
    raise SandboxError("Docker CLI not found; install Docker or set BEATBENCH_DOCKER_EXE")


def _run_docker(argv: list[str], timeout: float = 30.0) -> subprocess.CompletedProcess:
    command = [_docker_exe(), *argv]
    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SandboxError(f"docker {argv[0]} failed to start/finish: {type(exc).__name__}") from exc
    if proc.returncode != 0:
        lines = [line.strip() for line in (proc.stderr or "").splitlines() if line.strip()]
        detail = f": {lines[-1][:300]}" if lines else ""
        raise SandboxError(f"docker {argv[0]} failed (exit {proc.returncode}){detail}")
    return proc


def _popen_docker(argv: list[str]) -> subprocess.Popen:
    """Start a foreground ``docker run`` with all container streams discarded."""
    command = [_docker_exe(), *argv]
    try:
        return subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError as exc:
        raise SandboxError(f"docker {argv[0]} failed to start: {type(exc).__name__}") from exc


def _cleanup_docker(argv: list[str]) -> None:
    try:
        subprocess.run(
            [_docker_exe(), *argv],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        pass


def _proxy_ready(proxy_name: str) -> bool:
    probe = (
        "import socket; "
        f"s=socket.create_connection(('127.0.0.1',{PROXY_PORT}),0.5); s.close()"
    )
    try:
        proc = subprocess.run(
            [_docker_exe(), "exec", proxy_name, "python", "-c", probe],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0


def _wait_proxy_ready(proxy_name: str, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _proxy_ready(proxy_name):
            return
        time.sleep(0.1)
    raise SandboxError("egress proxy did not become ready")


def _validate_model(model: str) -> str:
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    if any(ch in model for ch in ("\r", "\n", "\x00")):
        raise ValueError("model contains invalid control characters")
    return model


def _validate_paths(input_dir: Path, output_dir: Path) -> tuple[Path, Path]:
    raw_input = Path(input_dir)
    raw_output = Path(output_dir)
    if raw_input.is_symlink():
        raise ValueError("input_dir must not be a symlink")
    if raw_output.is_symlink():
        raise ValueError("output_dir must not be a symlink")
    if not raw_input.is_dir():
        raise ValueError("input_dir must be an existing directory")
    input_path = raw_input.resolve()
    output_path = raw_output.resolve()
    if input_path == output_path or input_path in output_path.parents or output_path in input_path.parents:
        raise ValueError("input_dir and output_dir must be separate, non-overlapping directories")
    for name in REQUIRED_INPUTS:
        path = input_path / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"input_dir must contain regular file {name}")
    for child in input_path.iterdir():
        if child.is_symlink():
            raise ValueError("input_dir must not contain symlinks")
    if output_path.exists():
        if not output_path.is_dir():
            raise ValueError("output_dir must be a directory")
        if any(output_path.iterdir()):
            raise ValueError("output_dir must be empty")
    else:
        output_path.mkdir(parents=True)
    return input_path, output_path


def _validated_config(client: str, model: str, timeout: int) -> tuple[str, str, str, str]:
    if client not in CLIENTS:
        raise ValueError(f"client must be one of: {', '.join(CLIENTS)}")
    model = _validate_model(model)
    if not isinstance(timeout, int) or isinstance(timeout, bool) or timeout <= 0:
        raise ValueError("timeout must be a positive integer number of seconds")
    image = os.environ.get("BEATBENCH_SANDBOX_IMAGE", DEFAULT_IMAGE)
    proxy_image = os.environ.get("BEATBENCH_PROXY_IMAGE", DEFAULT_PROXY_IMAGE)
    prefix = os.environ.get("BEATBENCH_AUTH_VOLUME_PREFIX", DEFAULT_AUTH_PREFIX)
    for label, value in (("BEATBENCH_SANDBOX_IMAGE", image), ("BEATBENCH_PROXY_IMAGE", proxy_image)):
        if not value or any(ch.isspace() for ch in value) or "\x00" in value:
            raise SandboxError(f"{label} is invalid")
    auth_volume = f"{prefix}-{client}"
    if not _VOLUME_NAME.match(auth_volume):
        raise SandboxError("BEATBENCH_AUTH_VOLUME_PREFIX produces an invalid Docker volume name")
    return model, image, proxy_image, auth_volume


def _proxy_command(
    proxy_name: str,
    egress_network: str,
    proxy_image: str,
    run_id: str,
    public_web: bool = False,
) -> list[str]:
    return [
        "run", "-d", "--rm",
        "--name", proxy_name,
        "--label", "beatbench.sandbox=1",
        "--label", f"beatbench.run={run_id}",
        "--label", "beatbench.role=egress-proxy",
        "--network", egress_network,
        "--read-only",
        "--tmpfs", "/tmp:rw,nosuid,nodev,size=64m,mode=1777",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges:true",
        "--user", "10001:10001",
        "--pids-limit", "128",
        "--memory", "128m",
        "--cpus", "0.5",
        "--log-driver", "none",
        "--env", f"PROXY_PORT={PROXY_PORT}",
        "--env", f"EGRESS_ALLOW_ALL={int(public_web)}",
        proxy_image,
    ]


def _agent_command(
    agent_name: str,
    internal_network: str,
    input_path: Path,
    output_path: Path,
    auth_volume: str,
    image: str,
    client: str,
    model: str,
    run_id: str,
) -> list[str]:
    proxy_url = f"http://{PROXY_ALIAS}:{PROXY_PORT}"
    env = {
        "HOME": "/home/agent",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "TERM": "dumb",
        "NO_COLOR": "1",
        "XDG_CONFIG_HOME": "/home/agent/.config",
        "XDG_DATA_HOME": "/home/agent/.local/share",
        "XDG_CACHE_HOME": "/home/agent/.cache",
        "XDG_STATE_HOME": "/home/agent/.local/state",
        "HTTP_PROXY": proxy_url,
        "HTTPS_PROXY": proxy_url,
        "ALL_PROXY": proxy_url,
        "http_proxy": proxy_url,
        "https_proxy": proxy_url,
        "all_proxy": proxy_url,
        "NO_PROXY": "",
        "no_proxy": "",
        "BEATBENCH_CLIENT": client,
        "BEATBENCH_MODEL": model,
        "BEATBENCH_PROMPT": "/input/prompt.txt",
    }
    command = [
        "run", "--rm",
        "--name", agent_name,
        "--label", "beatbench.sandbox=1",
        "--label", f"beatbench.run={run_id}",
        "--label", "beatbench.role=agent",
        "--label", f"beatbench.client={client}",
        "--network", internal_network,
        "--read-only",
        "--tmpfs", "/tmp:rw,nosuid,nodev,size=512m,mode=1777",
        "--tmpfs", "/home/agent:rw,nosuid,nodev,size=512m,uid=1001,gid=1001,mode=0700",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges:true",
        "--user", AGENT_USER,
        "--pids-limit", "512",
        "--memory", "2g",
        "--cpus", "2",
        "--init",
        "--log-driver", "none",
        "--workdir", "/output",
        "--mount", f"type=bind,source={input_path.as_posix()},target=/input,readonly",
        "--mount", f"type=bind,source={output_path.as_posix()},target=/output",
        "--mount", f"type=volume,source={auth_volume},target=/login,readonly",
    ]
    for key, value in env.items():
        command.extend(["--env", f"{key}={value}"])
    command.append(image)
    return command


def _read_answer(output_path: Path) -> dict:
    answer_path = output_path / "answer.json"
    if answer_path.is_symlink():
        raise SandboxError("answer.json must not be a symlink")
    if not answer_path.exists():
        raise SandboxError("agent did not produce /output/answer.json")
    try:
        info = answer_path.lstat()
    except OSError as exc:
        raise SandboxError("cannot stat answer.json") from exc
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise SandboxError("answer.json is not a regular file")
    if info.st_size <= 0 or info.st_size > MAX_ANSWER_BYTES:
        raise SandboxError("answer.json has an invalid size")
    try:
        data = answer_path.read_bytes()
    except OSError as exc:
        raise SandboxError("cannot read answer.json") from exc
    if len(data) > MAX_ANSWER_BYTES:
        raise SandboxError("answer.json has an invalid size")
    try:
        parsed = json.loads(data.decode("utf-8"))
    except (UnicodeError, ValueError) as exc:
        raise SandboxError("answer.json is not valid UTF-8 JSON") from exc
    if not isinstance(parsed, dict):
        raise SandboxError("answer.json must contain a JSON object")
    return {"path": "answer.json", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _count_output_files(output_path: Path) -> int:
    count = 0
    try:
        entries = list(output_path.iterdir())
    except OSError:
        return 0
    for entry in entries:
        try:
            info = entry.lstat()
        except OSError:
            continue
        if stat.S_ISREG(info.st_mode):
            count += 1
    return count


def run_agent(client: str, model: str, input_dir: Path, output_dir: Path, timeout: int,
              *, public_web: bool = False) -> dict:
    """Run one client inside the isolated Docker sandbox and return metadata.

    Raises ValueError for invalid caller input, TimeoutError when the agent
    exceeds ``timeout`` seconds, and SandboxError for Docker/setup/answer
    contract failures.  Containers and per-run Docker networks are always
    removed.
    """
    started = time.monotonic()
    model, image, proxy_image, auth_volume = _validated_config(client, model, timeout)
    input_path, output_path = _validate_paths(input_dir, output_dir)

    run_id = uuid.uuid4().hex[:12]
    internal_network = f"beatbench-internal-{run_id}"
    egress_network = f"beatbench-egress-{run_id}"
    proxy_name = f"beatbench-proxy-{run_id}"
    agent_name = f"beatbench-agent-{run_id}"

    created_networks: list[str] = []
    proxy_attempted = False
    agent_attempted = False
    agent_removed = False
    identity = {}

    try:
        image_id, proxy_id = (
            _run_docker(["image", "inspect", "--format", "{{.Id}}", tag]).stdout.strip()
            for tag in (image, proxy_image)
        )
        identity = {"image_id": image_id, "proxy_image_id": proxy_id}

        _run_docker([
            "network", "create", "--internal",
            "--label", "beatbench.sandbox=1",
            "--label", f"beatbench.run={run_id}",
            internal_network,
        ])
        created_networks.append(internal_network)
        _run_docker([
            "network", "create",
            "--label", "beatbench.sandbox=1",
            "--label", f"beatbench.run={run_id}",
            egress_network,
        ])
        created_networks.append(egress_network)

        proxy_attempted = True
        _run_docker(_proxy_command(proxy_name, egress_network, proxy_id, run_id, public_web))
        _run_docker(["network", "connect", "--alias", PROXY_ALIAS, internal_network, proxy_name])
        _wait_proxy_ready(proxy_name)

        agent_command = _agent_command(
            agent_name, internal_network, input_path, output_path,
            auth_volume, image_id, client, model, run_id,
        )
        agent_attempted = True
        proc = _popen_docker(agent_command)
        try:
            exit_code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            _cleanup_docker(["rm", "-f", agent_name])
            agent_removed = True
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=10)
            except Exception:
                pass
            raise TimeoutError(f"agent run timed out after {timeout}s") from exc

        if exit_code != 0:
            raise SandboxError(f"agent container failed (exit {exit_code})")

        try:
            answer = _read_answer(output_path)
        except SandboxError as exc:
            raise SubmissionError(str(exc)) from exc
        return {
            "backend": "docker",
            "client": client,
            "model": model,
            "exit_code": exit_code,
            "elapsed_s": round(time.monotonic() - started, 3),
            "timeout_s": timeout,
            "answer": answer,
            "output_regular_files": _count_output_files(output_path),
            "isolation": {
                "image": image,
                **identity,
                "egress_proxy_image": proxy_image,
                "network": "internal",
                "egress_proxy": f"http://{PROXY_ALIAS}:{PROXY_PORT}",
                "read_only_rootfs": True,
                "cap_drop": ["ALL"],
                "no_new_privileges": True,
                "user": AGENT_USER,
                "docker_socket": False,
                "privileged": False,
                "input_mount": "/input:ro",
                "output_mount": "/output:rw",
                "auth_volume": auth_volume,
            },
        }
    except (SandboxError, TimeoutError) as exc:
        exc.isolation = identity
        raise
    finally:
        if agent_attempted and not agent_removed:
            _cleanup_docker(["rm", "-f", agent_name])
        if proxy_attempted:
            _cleanup_docker(["rm", "-f", proxy_name])
        for network in reversed(created_networks):
            _cleanup_docker(["network", "rm", network])
