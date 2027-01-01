# Docker agent sandbox

`run_agent(client, model, input_dir, output_dir, timeout)` in
`src/beatbench/runner/agent_docker.py` runs one of the four agent CLIs inside
a fresh, non-privileged Docker container. The same container image, mounts,
timeout, and permissions are used for the native CLI track (`codex`, `claude`,
`agy`) and the OpenCode variation (`opencode run`). Live clients use your
account. The stub and unit tests need no account.

## What is mounted and enforced

The host runner creates one container and one proxy container per attempt:

- `input_dir` is bind-mounted read-only at `/input`. `prompt.txt`, `song.ogg`
  and `cover.png` must be regular, non-symlink files; the rest of the project
  is never mounted.
- `output_dir` must be an empty directory (or absent) and is bind-mounted
  read-write at `/output`. The result contract is `/output/answer.json`.
- A per-client login snapshot `beatbench-auth-<client>` is mounted read-only
  at `/login`. The entrypoint copies it to a fresh in-memory `/home/agent`.
  Session history, tools and changes to the home directory disappear on exit.
  Login refreshes also disappear: repeat manual login if a token expires.
  **Agent tools can read the credentials in this snapshot.** Use a dedicated
  account with limited privileges. Keep unrelated accounts out of the volume.
- The container runs as `1001:1001` with `--read-only` root filesystem,
  `--cap-drop ALL`, `--security-opt no-new-privileges:true`, `--init`,
  `--pids-limit 512`, `--memory 2g`, `--cpus 2`, and a `tmpfs` at `/tmp`.
  There is no `--privileged`, no Docker socket, no host credential directory,
  and no host environment inheritance (all `--env` values are explicit).
- `--log-driver none` plus discarded client streams means container stdout and
  stderr are not stored in host Docker logs and never enter the returned
  metadata.
- `run_agent` removes the agent container, proxy container, and both per-run
  Docker networks in `finally`; a timeout force-removes the agent container
  and raises `TimeoutError`.

Returned metadata is JSON-compatible and contains only public fields: client,
model, image names, exit code, elapsed seconds, timeout, answer path/bytes/SHA-256,
regular output file count, and the isolation flags/volume name. It contains no
prompt text, answer content, tokens, or raw stdout/stderr. Any failure raises
`ValueError` (bad caller input), `TimeoutError` (agent timeout), or
`SandboxError` (Docker/setup/answer contract failure).

## CLI commands to verify before each live series

The following references informed the adapters. Test the actual image and
account combination before accepting live results:

- Codex CLI 0.179.0 local help and
  <https://developers.openai.com/codex/noninteractive>:
  `codex exec --model M --dangerously-bypass-approvals-and-sandbox
  --skip-git-repo-check --ephemeral --ignore-user-config --ignore-rules
  -C /output -` with the full prompt on stdin.
- Claude Code CLI reference and <https://code.claude.com/docs/en/headless>:
  `claude -p PROMPT --model M --dangerously-skip-permissions
  --output-format text --add-dir /input --strict-mcp-config
  --no-session-persistence`.
- Antigravity CLI (`agy`) reference and
  <https://antigravity.google/docs/cli/headless>:
  `agy -p PROMPT --model M --dangerously-skip-permissions
  --disable-slash-commands --add-dir /input`.
- OpenCode CLI (<https://opencode.ai/docs/cli/> and local
  `opencode run --help`, v2.6.4): `opencode --standalone run --auto --model M
  PROMPT`. `--auto` auto-approves non-denied permissions; `--standalone` keeps a
  private server inside the container. Model must use OpenCode's
  `provider/model#variant` format.

`--dangerously-skip-permissions` / `--dangerously-bypass-approvals-and-sandbox`
and `--auto` are acceptable only because the outer Docker container is the
security boundary (non-root, read-only rootfs, internal-only network, minimal
mounts). They are not used on the host.

## Build

Image builds need network access. Build and review the images before login.
`run_agent` resolves local image tags to immutable IDs for each attempt.

```sh
docker build -t beatbench-agent-sandbox:latest -f sandbox/Dockerfile sandbox
docker build -t beatbench-egress-proxy:latest -f sandbox/Dockerfile.proxy sandbox
# Small stub image for tests (no real CLIs, no external API calls):
docker build -t beatbench-sandbox-stub:latest -f sandbox/Dockerfile.stub sandbox
```

The real image installs official packages
`@openai/codex@0.180.0`, `@anthropic-ai/claude-code@2.1.358`,
`@opencode/cli@2.7.0`, and Antigravity CLI 1.6.7. The Dockerfile checks
the Linux amd64 or arm64 archive against a pinned SHA-512 from Google's
release manifests. Update both checksums when changing that release.

Environment overrides: `BEATBENCH_SANDBOX_IMAGE`,
`BEATBENCH_PROXY_IMAGE`, `BEATBENCH_AUTH_VOLUME_PREFIX` (default
`beatbench-auth`), and `BEATBENCH_DOCKER_EXE`.

## Egress proxy and network policy

Each attempt creates two Docker networks:

1. `beatbench-internal-<run>` (`docker network create --internal`). The agent
   container is attached only to this network. Check the host firewall and
   bridge gateway separately; an internal bridge alone cannot protect host services.
2. `beatbench-egress-<run>` (normal bridge) attached only to the egress proxy.

The proxy container (`sandbox/proxy.py`, built by `sandbox/Dockerfile.proxy`)
is dual-homed, listens on port 3128, and is the only egress path. Its own
container is read-only, non-root (`10001:10001`), `--cap-drop ALL`, and
`no-new-privileges`. The agent receives `HTTP_PROXY`, `HTTPS_PROXY`,
`ALL_PROXY` (upper and lower case) pointing to `http://egress-proxy:3128` with
empty `NO_PROXY`.

Policy (`sandbox/proxy.py` + `sandbox/egress-allowlist.txt` +
`sandbox/egress-blocklist.txt`):

- Default-deny allowlist for package registries/OS mirrors and official model
  provider/auth endpoints (npm, PyPI, Debian/Ubuntu mirrors, GitHub, crates,
  Go proxy, OpenAI/Anthropic/OpenCode/Google/Antigravity domains).
- `beatsaver.com` is always denied, including all subdomains. The blocklist
  file is loaded too, and `beatsaver.com` is also hardcoded in `proxy.py` so a
  missing or edited file cannot re-enable it.
- Local/private/link-local/loopback/metadata IP literals are denied, as are
  local/metadata hostnames (`localhost`, `*.local`, `*.internal`,
  `metadata.google.internal`, `host.docker.internal`, single-label names,
  etc.).
- Hostnames are resolved once; **every** resolved address must be globally
  routable, otherwise the request is denied. The upstream connection uses the
  already-validated address (no second DNS lookup), reducing DNS-rebinding
  risk. Private DNS answers for allowlisted names are rejected.
- Only ports 80 (plain HTTP) and 443 (`CONNECT`) are accepted.
- To extend the allowlist, edit `sandbox/egress-allowlist.txt` and rebuild the
  proxy image. For broad public HTTP(S) downloads use `trial --public-web`.
  This sets `EGRESS_ALLOW_ALL=1` on the proxy while retaining the domain and
  address denials. The mode increases exposure to untrusted downloads and
  data leaks. The proxy filters requested hosts; it cannot detect mirrors,
  copied maps, or requests made by a remote provider. Do not mix policies.

The stub entrypoint (`sandbox/stub_entrypoint.py`) verifies the policy from
inside the sandbox: BeatSaver root/subdomain, metadata IP, loopback IP,
metadata hostname, and an unlisted domain must return 403; a package mirror
must accept a CONNECT tunnel; and a direct connection to `1.1.1.1:443` must fail.

## Manual authentication (named Docker volumes)

Credentials are never copied from the host's `~/.codex`, `~/.claude`,
`~/.gemini`, or `~/.local/share/opencode`. Instead, the owner logs in once per
client inside an interactive container that mounts only that client's named
volume at `/home/agent`:

```sh
python sandbox/auth.py codex
python sandbox/auth.py claude
python sandbox/auth.py agy
python sandbox/auth.py opencode
```

`auth.py` runs the official CLI login flow in the container
(`codex login --device-auth`, `claude auth login`,
`agy login --no-browser`, `opencode auth login`). The login container uses
direct bridge networking because OAuth endpoints are interactive; the agent
container later sees the resulting credentials only through its named volume.
Each client has a separate volume, so volumes are not shared across clients.
Reset a login with `docker volume rm beatbench-auth-<client>`.

Login flows that require a browser or OS keyring may not work in a headless
container; use the CLI's printed URL/device-code flow where available and
verify `--status`/`auth status` inside the login container. No automated token
transfer is attempted.

## Verification

```sh
uv run --frozen pytest tests/test_agent_docker.py -q
```

The unit tests use mocked Docker commands and verify policy, command flags,
validation, timeout/error cleanup, answer validation, and metadata secrecy.
If a Docker daemon is reachable, `test_docker_stub_sandbox_end_to_end` builds
only the tiny stub and proxy images and runs the real sandbox with no paid
model requests.

## Honest limitations

- Docker is the trust boundary, not a VM: containers share the host kernel.
  Docker daemon access is root-equivalent; the sandbox protects against the
  agent process, not against a compromised Docker daemon or host kernel.
- The proxy container is intentionally dual-homed and has internet egress. The
  control plane trusts it; a compromise of the proxy image is out of scope.
- Allowlisted provider APIs and package mirrors are reachable. The agent can
  send the prompt, audio, cover, and tool outputs to the model provider (the
  benchmark's purpose) and can download packages. BeatSaver is blocked, but
  other public hosts are blocked only because of the default-deny allowlist;
  if the allowlist is extended broadly, data-exfiltration/benchmark-integrity
  risk grows.
- Runtime package installs work only in writable locations (`/tmp`, `/output`,
  or `/home/agent`), not in the read-only OS root. Agents run as non-root and
  cannot install system packages.
- Only HTTP proxy traffic on ports 80/443 is supported; non-HTTP protocols and
  other ports do not work. Plain HTTP forward relay handles Content-Length
  requests (no chunked request bodies); CONNECT streams bi-directionally.
- Bound mount outputs are not size-quota-limited. `answer.json` is checked for
  symlink/non-regular file, size (<= 8 MiB), UTF-8 JSON object, and hash;
  other output files are only counted, not validated or limited.
- Auth volume contents are not encrypted and are readable by the host Docker
  owner. Keyring-based CLI auth in a container needs verification; some
  headless OAuth flows may require the owner's manual interaction.
- If the host process is killed with SIGKILL, `finally` cannot run; labeled
  containers/networks (`beatbench.sandbox=1`, `beatbench.run=...`) may remain
  and must be cleaned manually. Normal failures and timeouts are cleaned.
- Tests were run with mocked Docker when the daemon was unavailable; the stub
  end-to-end test skips automatically when `docker version` cannot reach a
  daemon. Real provider CLIs were not invoked and no real subscriptions/APIs
  were used.
