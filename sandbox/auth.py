#!/usr/bin/env python3
"""Manually log a client CLI into its own named Docker volume.

Usage: python sandbox/auth.py <codex|claude|agy|opencode> [--image IMAGE]

The owner completes the provider's login flow inside an interactive container.
Credentials never leave the named Docker volume and are never copied from the
host's own CLI configuration.  Delete the volume (docker volume rm ...) to log
out / reset.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

CLIENTS = ("codex", "claude", "agy", "opencode")
DEFAULT_IMAGE = "beatbench-agent-sandbox:latest"
DEFAULT_AUTH_PREFIX = "beatbench-auth"


def docker_exe() -> str:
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
    raise SystemExit("docker CLI not found; set BEATBENCH_DOCKER_EXE")


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[1] in ("-h", "--help"):
        print(__doc__.strip())
        return 0
    client = argv[1]
    if client not in CLIENTS:
        print(f"unknown client: {client!r}; choose from {', '.join(CLIENTS)}", file=sys.stderr)
        return 2
    image = os.environ.get("BEATBENCH_SANDBOX_IMAGE", DEFAULT_IMAGE)
    if len(argv) >= 4 and argv[2] == "--image":
        image = argv[3]
    prefix = os.environ.get("BEATBENCH_AUTH_VOLUME_PREFIX", DEFAULT_AUTH_PREFIX)
    volume = f"{prefix}-{client}"
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        print("run this command from an interactive terminal (TTY required)", file=sys.stderr)
        return 2
    name = f"beatbench-login-{client}-{uuid.uuid4().hex[:10]}"
    command = [
        docker_exe(), "run", "--rm", "-it",
        "--name", name,
        "--network", "bridge",
        "--read-only",
        "--tmpfs", "/tmp:rw,nosuid,nodev,size=256m",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges:true",
        "--user", "1001:1001",
        "--mount", f"type=volume,source={volume},target=/home/agent",
        "--workdir", "/home/agent",
        "--env", "HOME=/home/agent",
        "--env", "LANG=C.UTF-8",
        "--env", "LC_ALL=C.UTF-8",
        "--env", "TERM=xterm-256color",
        "--label", "beatbench.sandbox=1",
        "--label", "beatbench.role=login",
        image,
        "login", client,
    ]
    print(f"Logging in client '{client}' using named volume '{volume}'.")
    print("Credentials stay in that Docker volume; no host credentials are mounted.")
    print("Complete the provider's login prompt inside the container, then exit.")
    try:
        return subprocess.run(command, check=False).returncode
    except OSError as exc:
        print(f"failed to start docker: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
