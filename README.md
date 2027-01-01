# A.L.I.C.E.

**A.L.I.C.E.** (*Autonomous LLM Investigation & CTF Engine*, CLI: `alice`) solves
individual CTF challenges using DeepSeek or OpenAI models inside category-based
Docker sandboxes. It supports resumable execution, local evidence-linked memory
and Skill retrieval, batched tool execution, and optional multi-agent
collaboration.

**Contents:** [Quick Start](#quick-start) · [Solving & Cleanup](#solving-and-cleanup) · [Tools, Memory & Skills](#tools-memory-and-skills) · [Durable Execution & Resume](#durable-execution-and-resume) · [Multi-Agent Collaboration](#multi-agent-collaboration) · [Model API Customization](#model-api-customization) · [Docker & Sandbox](#docker-and-sandbox) · [Testing](#testing) · [Q&A](#qa)

---

## Quick Start

**Requirements:** Python 3.13+ (with `venv`), Bash on a Unix-like host, and
Docker Engine. The installer creates the Python environment only; it does not
install Python or Docker.

### 1. Install the CLI

Run once from the repository root:

```bash
bash scripts/install_cli.sh
```

This creates or reuses the repository's `.venv` and installs an `alice` launcher
into `~/.local/bin` (no `source .venv/bin/activate` needed).

<details>
<summary>Installer options and alternative ways to run</summary>

- If `~/.local/bin` is not in your `PATH`, the installer prints the export line
  to add; it does not modify your shell config and preserves any unrelated
  existing command at the destination.
- Use `--bin-dir PATH` to choose another install directory, or
  `--python /path/to/python3.13` to pick a specific Python interpreter.
- From a checkout whose `.venv` is already set up, `./alice --help` works
  directly without PATH installation.
- Developer installation (`python -m pip install -e ".[dev]"`) is also supported.

</details>

### 2. Set an API key

Set `DEEPSEEK_API_KEY` (default, for `model.name: deepseek`) or `OPENAI_API_KEY`
(for `model.name: gpt`):

```bash
export DEEPSEEK_API_KEY="..."
# or
export OPENAI_API_KEY="..."
```

### 3. Solve a challenge

Enter a challenge directory containing only that challenge's attachments (and an
optional `challenge.yml`):

```bash
cd /path/to/challenge
alice i                 # Create challenge.yml if needed, then edit it.
alice s                 # Solve, or automatically resume an unfinished run.
```

Full command names (`init`, `solve`, `clean`) and short aliases (`i`, `s`, `c`)
are equivalent. You can also pass a target directory from anywhere, e.g.
`alice s /path/to/challenge`. To switch CLI and writeup language, run
`alice language zh` or `alice language en`.

Minimal `challenge.yml`:

```yaml
name: example-challenge
# category options: pwn, rev, crypto, web, forensics, misc, unknown
category: crypto
# Paste statement, flag format, remote endpoints, hints, and notes here.
# Keep description lines indented. alice attempts to repair malformed YAML,
# but cannot identify every unindented line that is also valid YAML syntax.
description: |-
  Paste the challenge text here.
  nc example.com 31337
  Flag format: flag{...}

limits:
  max_steps: 100
  command_timeout_sec: 600
  max_output_chars: 50000

model:
  # name options: deepseek, gpt
  # deepseek => deepseek-flash
  # gpt => gpt-6.1-sol with high reasoning
  name: deepseek
```

Put raw connection strings directly in `description` (`nc example.com 31337`,
`example.com:31337`, or an HTTP URL); the agent parses host, port, and protocol
from context.

---

## Solving and Cleanup

### Solving workflow

- **Direct solve by default:** Single-agent runs start directly in solve mode
  (`--planning-steps 0`). The agent can still call `set_plan` at any time to
  record or update `plan.md`. Pass `--planning-steps N` (e.g.
  `--planning-steps 6`) for an explicit upfront planning phase.
- **Outputs on success:** The CLI prints the flag and elapsed solve time, then
  writes `writeup.md` and a solve/replay script (such as `solve.py` or
  `solve.sage`) in the challenge directory. Output language follows
  `alice language` (`en` or `zh`).
- **Script export:** Single-agent export selects a script from commands that
  successfully produced the accepted flag (including names like
  `solve_flag.py`). If no standalone script can be identified, the exported file
  and writeup explicitly mark it as result-only. Helper files and dependencies
  are not bundled; keep the run workspace for full reproduction.

### Cleanup

Each command runs in a temporary Docker container removed immediately after
execution. On startup, `alice` best-effort reaps exited/dead `alice`-managed
containers left by abrupt kills, and rebuilding a sandbox image automatically
removes its superseded image ID and prunes build cache older than 24h. Manual
`clean` is only needed to delete run logs or remove the sandbox images
themselves:

```bash
alice clean .                 # default: --all (runs + images + docker cache)
alice clean . --runs          # only remove .alice and alice-notes.md
alice clean . --image         # only remove alice-sandbox:* images
alice clean . --docker-cache  # only prune Docker build cache
```

<details>
<summary>Cleanup scope and safety checks</summary>

- Cleanup never removes `writeup.md` or generated solve scripts in the challenge
  directory.
- `--runs` removes all saved parent/child runs and memory archives under
  `.alice` as well as `alice-notes.md`.
- `--image` removes all category sandbox images (`alice-sandbox:base`,
  `alice-sandbox:crypto`, `alice-sandbox:pwn`, `alice-sandbox:web`,
  `alice-sandbox:forensics`) and the legacy `alice-sandbox:latest` tag if
  present.
- `--docker-cache` runs `docker builder prune -f` on the active Docker builder
  (which may also remove unused build cache from other projects). Default
  `clean` and `--all` include this step.
- Before deleting run files, cleanup checks run locks and running Docker
  containers mounting those files. If they are still in use, or Docker is
  installed but cannot be inspected, cleanup stops and preserves the files
  without stopping containers automatically. Do not start a new solve
  concurrently with cleanup.

</details>

---

## Tools, Memory, and Skills

### Tools and run state

Agents can run sandbox commands, inspect/write/patch workspace files
(`edit_file`), read saved artifacts, use memory and Skill tools, and batch up to
8 calls per turn via `call_tools` (consecutive read-only calls run in parallel
while mutating and shell calls execute in order).

Runs are stored under `<challenge>/.alice/runs/<run>/`:

- `plan.md`, `state.json`, `tools.jsonl`, and `artifacts/` store plans,
  progress, tool calls, and output.
- Team workers keep their own logs and workspaces under
  `agents/<task-id>/run/`.
- Keep the entire run directory if you plan to resume: `state.json` alone is not
  sufficient.

### Memory and Skills

- **Memory:** Local task memory is enabled automatically and exported to
  `alice-notes.md`. Later single-agent runs reuse matching task memory; changing
  remote settings marks remote-dependent observations stale. Recheck remote
  facts after service resets, which cannot be detected from an unchanged
  address. Team workers keep private memory (restored on parent resume, not
  automatically shared across brand-new team runs).
- **Skills:** Built-in Skills provide reusable workflows and on-demand
  `references/` method guides, not answers to the current challenge. See the
  [knowledge library guide](src/alice_ctf/knowledge/README.md) to add or
  maintain Skills.

---

## Durable Execution and Resume

Run `alice s` again from the challenge directory (or pass its path) to inspect
and handle the latest saved run automatically:

| Latest run state | What plain `alice s` does |
| --- | --- |
| Interrupted (e.g. `Ctrl-C` or transient error), environment unchanged | Resumes from the saved checkpoint (preserving model, limits, language, planning settings, Docker network, sandbox profile, and single/team mode). |
| `challenge.yml` changed, new CLI flags passed, or previous run finished without a flag | Starts a new run while reusing saved memory, `alice-notes.md`, and prior solve scripts. |
| Already solved with a flag | Prints the saved result without calling the model again. Pass `--new` (or run `alice c --runs`) to start over. |
| `recovery_blocked` | Stops and warns instead of silently starting over. Inspect the workspace and target, then pass `--new` (or run `alice c --runs`). |

To force a fresh run or explicitly resume a specific run (by path, directory
name, or `run_id`):

```bash
alice s --new
alice s --run /path/to/challenge/.alice/runs/20261021_120000
alice s /path/to/challenge --run 20261021_120000
alice s /path/to/challenge --run <run_id>
```

<details>
<summary>Resume semantics, network inheritance, and recovery blocks</summary>

- **Network inheritance:** Plain `alice s` preserves the last saved Docker
  network even when automatically starting a new run after a config change or
  unsuccessful attempt (for example, after `alice s --network none`, plain
  `alice s` keeps commands offline). A legacy manifest without a network setting
  defaults to `none`. If the manifest is unreadable or the saved network is
  invalid, automatic recovery stops. When explicitly passing `--new` or other
  override flags, pass `--network none` again to stay offline.
- **Environment checks:** Before resuming an unfinished checkpoint, recovery
  verifies original attachments, configuration, model settings, and executor
  identity. With explicit `--run`, any mismatch blocks resume; with plain
  `alice s`, a mismatch starts a new run carrying over saved memory. Existing
  workspace edits are preserved, and newly added files in the challenge
  directory are not imported into a resumed checkpoint.
- **Uncertain tool calls:** Completed tool results are replayed from the ledger.
  If a tool started without a recorded result, recovery stops with
  `recovery_blocked` rather than blindly repeating an operation with unknown
  side effects (there is no force-replay option). In team mode, remote command
  timeouts or executor transport failures also block further remote work while
  independent local work may continue (there is no CLI command to clear that
  block).
- **Process state & compatibility:** Recovery restores saved checkpoints, not
  live TCP connections, background processes, or container state. Normal exit,
  timeout, and caught interrupts remove temporary containers automatically;
  forced kills or an unavailable Docker daemon may still require manual cleanup.
  Older v1 checkpoints containing the retired `retrieved_cases` cache are read
  automatically, and schema validation failures preserve the existing
  `state.json`.

</details>

---

## Multi-Agent Collaboration

Enable team mode with `--multi-agent` or `--workers N` (`1`–`4`):

```bash
alice s --multi-agent              # Supervisor + up to 2 Solvers + Verifier.
alice s --workers 4                # Team mode with up to 4 concurrent Solvers.
alice s --workers 1                # One Solver at a time, with a Verifier.
alice s                            # Automatically resumes an interrupted team run.
```

A Supervisor assigns subproblems to isolated Solvers, merges their structured
findings, and asks an independent Verifier to check candidate solutions.

| Option or setting | Single-agent mode | Team mode |
| --- | --- | --- |
| `--workers N` | Omit for single-agent mode. | Enables team mode; 1–4 concurrent Solvers (default 2 with `--multi-agent`). |
| `--max-steps` / `limits.max_steps` | Solving step budget. | Supervisor decision budget; subtasks have separate budgets. |
| `--planning-steps` | Initial planning budget. | No separate planning phase; Supervisor maintains the plan. |
| `--model` / `model.name` | Solver model configuration. | Same model configuration for all roles. |
| `alice s` (again) | Resumes interrupted run, or starts new run on config change. | Resumes interrupted parent and children; no team flag needed. |

Key isolation and verification rules:

- Each worker has its own workspace, logs, and checkpoint; concurrent output is
  prefixed with labels like `[solver:factor-a]` and `[verifier:verify-2]`.
- Local subtasks run in parallel with networking disabled (`--network none`).
  Remote subtasks are serialized within the same parent run (separate CLI
  invocations do not share that lock). Agents do not share live processes or TCP
  sessions.
- A team publishes a flag only after an independent Verifier reports `supported`
  with its own command evidence and host checks pass. (This validates recorded
  checks, not competition platform acceptance.)

<details>
<summary>Worker budgets, cancellation, and team script export</summary>

- `--workers` counts Solvers only. Solver subtasks default to 12 steps and a
  300-second soft deadline per attempt, assigned by the Supervisor. Deadlines
  do not forcibly kill an in-flight model request; cancellation is cooperative
  and there are no standalone pause/cancel CLI commands.
- Completed child work is reused on resume; failed tasks can receive follow-up
  assignments.
- On success, team script export selects `solve.py`, `solve.sage`, or
  `exploit.py` from the chosen worker's workspace root. Other entry-point names,
  nested scripts, and helper dependencies are not automatically exported—keep
  `agents/<task-id>/run/work/` if the solution depends on them. If no eligible
  script exists, the fallback preserves the result only and labels it
  accordingly.

</details>

---

## Model API Customization

Normal usage only needs `model.name: deepseek` or `model.name: gpt` in
`challenge.yml` (verified 2026-10-21: `gpt` uses
[GPT-6.1 Sol](https://developers.openai.com/api/docs/models/gpt-6.1-sol) with
`high` reasoning; `deepseek` uses `deepseek-flash`, serving
[DeepSeek-V4.1-Flash-1017](https://api-docs.deepseek.com/updates/)).

To change models, endpoints, or credentials without editing solver code, edit
[model_providers.py](model_providers.py):

- `MODEL_PROVIDERS` defines accepted `model.name` entries and their aliases,
  `api_key_env`, `base_url`, `api_model`, `api_style` (`"responses"` for
  `client.responses.create(...)` or `"chat_completions"` for
  `client.chat.completions.create(...)`), optional `reasoning_effort`, and
  `sample_comment`.
- Aliases select a provider entry rather than a separate API model within it
  (e.g. `deepseek-v4-flash` resolves to the `deepseek` entry's `api_model`). To
  expose a different API model, edit that entry or add a new provider key.

<details>
<summary>Default provider entries in model_providers.py</summary>

```python
"deepseek": {
    "aliases": ["deepseek", "deepseek-flash", "deepseek-v4-flash"],
    "api_key_env": "DEEPSEEK_API_KEY",
    "base_url": "https://api.deepseek.com",
    "api_model": "deepseek-flash",
    "api_style": "chat_completions",
    "reasoning_effort": None,
    "sample_comment": "deepseek => deepseek-flash",
},
"gpt": {
    "aliases": ["gpt", "openai", "gpt-6.1-sol", "gpt-6.1-sol-high"],
    "api_key_env": "OPENAI_API_KEY",
    "base_url": None,
    "api_model": "gpt-6.1-sol",
    "api_style": "responses",
    "reasoning_effort": "high",
    "sample_comment": "gpt => gpt-6.1-sol with high reasoning",
},
```

</details>

---

## Docker and Sandbox

Install Docker Engine using the
[official instructions](https://docs.docker.com/engine/install/), then verify
local dependencies, API-key variables, and Docker daemon access:

```bash
alice doctor --strict
```

`doctor` does not build images, start containers, or call models; `--strict`
only checks that at least one configured provider's API-key environment variable
is set (it does not validate the key against the API).

- **Category sandboxes:** `alice` selects and lazily builds a Docker image based
  on `category` in `challenge.yml`—`alice-sandbox:crypto` (includes SageMath and
  `rsa_factordb` for RSA triage), `alice-sandbox:pwn` (`pwn` and `rev`),
  `alice-sandbox:web`, `alice-sandbox:forensics`, and `alice-sandbox:base`
  (`misc` / `unknown`).
- **Networking:** New runs default to Docker's `bridge` network. Pass
  `--network none` to run sandbox commands offline, or `--network NAME` to
  attach a custom Docker network. In team mode, local subtasks always run
  offline while remote subtasks inherit the parent's network setting and are
  serialized.

---

## Testing

### Offline regression suite

Install dev dependencies once (not included by `install_cli.sh`), then run
`pytest` with simulated models/executors (no API keys or Docker required):

```bash
.venv/bin/python -m pip install -e ".[dev]"

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
ALICE_CONFIG_DIR="$PWD/.pytest-tmp-config" \
.venv/bin/python -m pytest tests --basetemp=.pytest-tmp-tests -q
```

### Docker smoke tests

Exercise the single-agent Docker sandbox path on a temporary generated challenge
(ignores the current directory's `challenge.yml`):

```bash
alice smoke --fake-llm    # Free: exercises Docker sandbox without an API key.
alice smoke --real-llm    # Calls DEFAULT_MODEL_PROVIDER (currently deepseek / DEEPSEEK_API_KEY).
```

---

## Q&A

### Why does Docker say permission denied?

`alice` invokes Docker as the current user without `sudo` or privilege
escalation. If `docker run --rm hello-world` fails, Docker-backed commands
(`solve`, `smoke`, `clean --image`, `clean --docker-cache`, `clean --all`, and
`clean --runs` container checks when Docker is installed) will also fail.

Add your user to the `docker` group and refresh the session:

```bash
sudo usermod -aG docker "$USER"
newgrp docker
docker run --rm hello-world
```

If `newgrp docker` does not apply cleanly, log out and back in, then recheck
with `alice doctor --strict`. Avoid `sudo alice solve .` because generated files
will be owned by `root`.

### Why does `clean` fail with `unable to delete alice-sandbox:...`?

Docker still has a stopped or running container referencing that sandbox image.
List `alice`-managed containers (or filter by the specific image):

```bash
docker ps -a --filter label=alice.managed=true
# or for a specific profile image:
docker ps -a --filter ancestor=alice-sandbox:crypto
```

Remove stale containers you no longer need and rerun image cleanup:

```bash
docker rm -f <container-id>
alice clean . --image
```

<details>
<summary>Cleanup ordering when combining --runs and --image</summary>

When running default `clean`, `--all`, or combining `--runs` with `--image`, a
running container mounting the challenge's saved files blocks cleanup before any
deletion. After that check, local run cleanup runs before image removal; if
another container still blocks image removal, that error does not undo local run
cleanup. Running `--image` alone leaves run logs and `alice-notes.md` untouched.

</details>
