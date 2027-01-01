#!/usr/bin/env python3
"""Container entrypoint for the BeatBench agent sandbox.

The container is already the security boundary (Docker, non-root, read-only
root filesystem, no privileges, internal network only).  Each client is run
without interactive confirmations and gets the same filesystem/network
permissions.  stdout/stderr are intentionally not persisted by Docker
(--log-driver none in the host runner).
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
from typing import NoReturn

INPUT_DIR = Path("/input")
PROMPT_PATH = INPUT_DIR / "prompt.txt"
OUTPUT_DIR = Path("/output")
LOGIN_COMMANDS = {
    "codex": ["codex", "login", "--device-auth"],
    "claude": ["claude", "auth", "login"],
    "agy": ["agy", "login", "--no-browser"],
    "opencode": ["opencode", "auth", "login"],
}


def fail(message: str, code: int = 2) -> "NoReturn":
    print(f"beatbench-entrypoint: {message}", file=sys.stderr, flush=True)
    raise SystemExit(code)


def read_prompt() -> str:
    for name in ("prompt.txt", "song.ogg", "cover.png"):
        path = INPUT_DIR / name
        if path.is_symlink() or not path.is_file():
            fail(f"missing required input file: /input/{name}")
    try:
        return PROMPT_PATH.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        fail(f"cannot read /input/prompt.txt: {type(exc).__name__}")


def run_login(client: str) -> None:
    command = LOGIN_COMMANDS.get(client)
    if command is None:
        fail("unknown login client", 64)
    try:
        os.execvp(command[0], command)
    except FileNotFoundError:
        fail(f"CLI not installed in this image: {command[0]}", 127)


def main() -> None:
    os.environ.setdefault("HOME", "/home/agent")
    os.environ.setdefault("LANG", "C.UTF-8")
    os.environ.setdefault("LC_ALL", "C.UTF-8")

    if len(sys.argv) >= 2 and sys.argv[1] == "login":
        client = sys.argv[2] if len(sys.argv) >= 3 else os.environ.get("BEATBENCH_CLIENT", "")
        run_login(client)
        return

    client = os.environ.get("BEATBENCH_CLIENT", "")
    model = os.environ.get("BEATBENCH_MODEL", "")
    if client not in LOGIN_COMMANDS:
        fail(f"unsupported client: {client!r}", 64)
    if not model.strip():
        fail("empty BEATBENCH_MODEL", 64)

    # Each trial starts from the owner's login-only snapshot. Never persist
    # an agent's code, instructions, or previous conversations into later trials.
    shutil.copytree("/login", "/home/agent", dirs_exist_ok=True, symlinks=True)
    prompt = read_prompt()
    if not OUTPUT_DIR.is_dir():
        fail("/output is not a directory", 66)

    stdin_path: str | None = None
    if client == "codex":
        command = [
            "codex", "exec",
            "--model", model,
            "--dangerously-bypass-approvals-and-sandbox",
            "--skip-git-repo-check",
            "--ephemeral",
            "--ignore-user-config",
            "--ignore-rules",
            "-C", "/output",
            "-",
        ]
        stdin_path = str(PROMPT_PATH)
    elif client == "claude":
        command = [
            "claude", "-p", prompt,
            "--model", model,
            "--dangerously-skip-permissions",
            "--output-format", "text",
            "--add-dir", "/input",
            "--strict-mcp-config",
            "--no-session-persistence",
        ]
    elif client == "agy":
        command = [
            "agy", "-p", prompt,
            "--model", model,
            "--dangerously-skip-permissions",
            "--disable-slash-commands",
            "--add-dir", "/input",
        ]
    elif client == "opencode":
        command = [
            "opencode", "--standalone", "run",
            "--auto",
            "--model", model,
            prompt,
        ]
    else:  # pragma: no cover - guarded above
        fail(f"unsupported client: {client!r}", 64)
        return

    if stdin_path is not None:
        fd = os.open(stdin_path, os.O_RDONLY)
        os.dup2(fd, 0)
        os.close(fd)

    try:
        os.chdir("/output")
    except OSError:
        fail("cannot enter /output", 66)

    try:
        os.execvp(command[0], command)
    except FileNotFoundError:
        fail(f"CLI not installed in this image: {command[0]}", 127)


if __name__ == "__main__":
    main()
