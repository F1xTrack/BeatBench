FROM node:22-bookworm-slim

ARG DEBIAN_FRONTEND=noninteractive
ARG CODEX_VERSION=0.180.0
ARG CLAUDE_CODE_VERSION=2.1.358
ARG OPENCODE_VERSION=2.7.0
ARG AGY_INSTALL_URL=https://antigravity.google/cli/install.sh
ARG AGENT_UID=1001
ARG AGENT_GID=1001

ENV LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/agent \
    XDG_CONFIG_HOME=/home/agent/.config \
    XDG_DATA_HOME=/home/agent/.local/share \
    XDG_CACHE_HOME=/home/agent/.cache \
    XDG_STATE_HOME=/home/agent/.local/state

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates curl ffmpeg git jq procps python3 python3-pip python3-venv \
        ripgrep sed tar unzip xz-utils \
    && rm -rf /var/lib/apt/lists/*

# Official npm packages for Codex, Claude Code and OpenCode v2.
RUN npm install -g --no-audit --no-fund \
        "@openai/codex@${CODEX_VERSION}" \
        "@anthropic-ai/claude-code@${CLAUDE_CODE_VERSION}" \
        "@opencode/cli@${OPENCODE_VERSION}" \
    && npm cache clean --force

# Official Antigravity CLI installer (Linux glibc build, checksum verified by installer).
RUN mkdir -p /tmp/agy-install \
    && curl -fsSL "${AGY_INSTALL_URL}" | env HOME=/tmp/agy-install bash -s -- --dir /usr/local/bin \
    && rm -rf /tmp/agy-install

RUN groupadd --gid "${AGENT_GID}" agent \
    && useradd --uid "${AGENT_UID}" --gid "${AGENT_GID}" --home-dir /home/agent --create-home --shell /usr/sbin/nologin agent \
    && mkdir -p /input /output /login \
    && chown agent:agent /login \
    && touch /home/agent/.beatbench-home \
    && chown agent:agent /home/agent /home/agent/.beatbench-home /output \
    && HOME=/tmp codex --version \
    && HOME=/tmp claude --version \
    && HOME=/tmp opencode --version \
    && HOME=/tmp agy --version

COPY entrypoint.py /usr/local/bin/beatbench-entrypoint
RUN chmod 0755 /usr/local/bin/beatbench-entrypoint

USER 1001:1001
WORKDIR /output
ENTRYPOINT ["/usr/local/bin/beatbench-entrypoint"]
