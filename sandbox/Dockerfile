FROM node:22-bookworm-slim

ARG DEBIAN_FRONTEND=noninteractive
ARG CODEX_VERSION=0.180.0
ARG CLAUDE_CODE_VERSION=2.1.358
ARG OPENCODE_VERSION=2.7.0
ARG AGY_RELEASE=1.6.7-6098544143237120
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

# Pinned archives from the official Antigravity CLI Linux release manifests.
RUN case "$(dpkg --print-architecture)" in \
      amd64) archive=linux-x64/cli_linux_x64.tar.gz; \
        checksum=2de21550d8eebf98b21e7c5bbb430dadece3dc66a1ae021cab3feeab2fe42b76fc5729f446f4d7158f645225034b78465dcbdbcda4b7cab20500744de58fba6b ;; \
      arm64) archive=linux-arm/cli_linux_arm64.tar.gz; \
        checksum=07912ba513449f8804faf28dccf258482a104121f1c661f517f61dba1518533abcccef3451ef7b0463648a7260745ef2f088964a1c2de82d9727aacbab57eddd ;; \
      *) exit 1 ;; \
    esac \
    && curl -fsSL --retry 3 "https://storage.googleapis.com/antigravity-public/antigravity-cli/${AGY_RELEASE}/${archive}" -o /tmp/agy.tar.gz \
    && echo "$checksum  /tmp/agy.tar.gz" | sha512sum -c - \
    && tar -xzf /tmp/agy.tar.gz -C /tmp antigravity \
    && install -m 0755 /tmp/antigravity /usr/local/bin/agy \
    && rm /tmp/agy.tar.gz /tmp/antigravity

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
