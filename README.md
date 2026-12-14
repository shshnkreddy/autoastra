<h1 align="center">AutoAstra 🚀</h1>

<p align="center"><strong>A coding agent writes and tests Python solutions against a fitness function you define.</strong></p>

<p align="center">
  <a href="#autoresearch-loop">Autoresearch loop</a> ·
  <a href="#set-up-with-an-agent">Agent setup</a> ·
  <a href="#run-the-demo">Quickstart</a> ·
  <a href="#setup-your-own-task">Custom tasks</a> ·
  <a href="#builder-only-mode">Builder-only mode</a> ·
  <a href="tasks/continuous_mountain_car/">Example task</a>
</p>

## Autoresearch loop

One Codex, Claude Code, or OpenCode session runs the experiment in Docker. The agent uses each score to decide what to try next.

```text
task_spec.md ──▶ agent ──edits──▶ final_solution.py
                   ▲                      │
                   │                      │ submit for eval
                   │                      ▼
                   └── score ────── fitness-eval
```

<details>
<summary><strong>Sandbox directory structure</strong></summary>

```text
/task/
├── AGENTS.md              # CLAUDE.md for Claude Code
├── bin/                   # Read-only commands
│   ├── fitness-eval
│   ├── experiment-ledger
│   └── lifetime
├── context/               # Read-only task files
│   ├── task_spec.md
│   ├── fitness_api.md
│   ├── run_config.json
│   └── ledger.py
├── ledger/                # Read-only experiment history
│   ├── ledger.jsonl
│   └── snapshots/
└── workspace/             # Editable
    ├── final_solution.py
    └── scratch.py
```

</details>

## Set up with an agent

Paste this into your coding agent from your project directory:

```text
I want to use AutoAstra to optimise my task. Its documentation is at
https://github.com/shshnkreddy/autoastra. Help me set it up for this project.

1. Read the README. Help me install AutoAstra and my chosen coding agent,
   configure an API key or subscription login/token, and set up a custom
   task if needed.
2. If I need a custom task, first read and follow the task-creation skill:
   https://github.com/shshnkreddy/autoastra/blob/main/.agents/skills/autoastra-create-task/SKILL.md
   Read its linked guides as needed for Docker, multiple seeds, and wrappers.
   a. Ask whether I want to create it from an existing codebase.
   b. Always generate and show me a preview of the initial sandbox.
   c. Ensure the required Docker image is available locally on the machine
      that will run the task; build or pull it if necessary.
```

## Setup

With Python 3.11 or newer, install AutoAstra:

```sh
python -m pip install --upgrade autoastra
```

This installs AutoAstra and its Python dependencies. Also install [Docker](https://docs.docker.com/engine/install/) and your chosen agent CLI on a Linux machine.

## Configure coding agent

**Install your chosen agent(s):**

| Agent | Install command |
| --- | --- |
| [Codex](https://learn.chatgpt.com/docs/codex/cli) | `curl -fsSL https://chatgpt.com/codex/install.sh \| sh` |
| [Claude Code](https://code.claude.com/docs/en/setup) | `curl -fsSL https://claude.ai/install.sh \| bash` |
| [OpenCode v1](https://opencode.ai/install) | `curl -fsSL https://opencode.ai/install \| bash` |

Make the installed commands available in your launch shell:

```sh
export PATH="$HOME/.local/bin:$HOME/.opencode/bin:$PATH"
```

**Codex subscription (default):** sign in with the ChatGPT account you want to use:

```sh
export AUTOASTRA_CODEX_HOME="$HOME/.codex-autoastra"
CODEX_HOME="$AUTOASTRA_CODEX_HOME" codex -c 'cli_auth_credentials_store="file"' login
```

Use a different profile directory and sign in again for each subscription account.

**Other access options:** create an API key in your provider's console, or use a Claude subscription token. Set the variable in the same shell that launches AutoAstra.

| Access | Setup | Add to `autoastra run` |
| --- | --- | --- |
| OpenRouter via Codex | `export OPENROUTER_API_KEY="your-key"` | `--provider openrouter --model PROVIDER/MODEL` |
| Claude API | `export ANTHROPIC_API_KEY="your-key"` | `--provider anthropic` |
| [Claude subscription](https://code.claude.com/docs/en/authentication#generate-a-long-lived-token) | Run `claude setup-token`, sign in, then `export CLAUDE_CODE_OAUTH_TOKEN="the-returned-token"`. Leave `ANTHROPIC_API_KEY` unset to use the subscription. | `--provider anthropic` |
| OpenCode | Export the key for your model: `OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, or `OPENCODE_API_KEY`. For example, `export OPENROUTER_API_KEY="your-key"`. | `--provider opencode --model provider/model` |

OpenCode uses API keys here; AutoAstra does not import its saved interactive logins.

## Run the demo

The Mountain Car demo asks the agent to write a policy in `final_solution.py`
that drives a car up a hill, maximising the environment's mean episode return.

On your Linux execution machine, get the checkout if you do not already have it:

```sh
git clone https://github.com/shshnkreddy/autoastra.git
cd autoastra
```

Build the CPU environment, then preview what the agent will see:

```sh
docker build -t autoastra-mountain-car:cpu tasks/continuous_mountain_car
autoastra preview tasks.continuous_mountain_car:task \
  --provider codex --output previews/mountain-car --print-to previews/mountain-car.md
```

[View the Mountain Car sandbox preview](previews/continuous-mountain-car/codex.md).

With your coding agent configured, start one run:

```sh
autoastra run tasks.continuous_mountain_car:task \
  --provider codex --model gpt-6.1-sol --seed 0 \
  --cpus 2 --memory-mb 4096 --output runs/mountain-car
autoastra result runs/mountain-car
```

The default budget is two hours, with no token or evaluation-count limit. Read
its experiment history in `runs/mountain-car/task/ledger/ledger.md`. After the
run finishes, evaluate the selected policy on the separate held-out batch:

```sh
python -m autoastra.wrappers.mountain_car runs/mountain-car \
  --output reports/mountain-car-test
```

<details>
<summary><strong>Generated final policy and return — Sol 6.1</strong></summary>

**Final held-out return: 99.65** (mean over 1,024 episodes).

The generated policy's controller is shown below. Its encoded trajectory table
and decoding code are omitted for readability; this excerpt is not standalone.

```python
import jax.numpy as jnp

# _TABLE is decoded from the packed trajectory data in the complete file.

def init_state():
    return jnp.asarray(0,jnp.int32),jnp.asarray(0.,jnp.float32)

def act(obs,state,rng):
    t,x0=state
    x0=jnp.where(t==0,obs[0],x0)
    index=jnp.clip((x0+.6)/.0025,0.,80.)
    lo=jnp.minimum(jnp.floor(index).astype(jnp.int32),79)
    mix=index-lo
    ref=(1-mix)*_TABLE[lo,jnp.minimum(t,998)]+mix*_TABLE[lo+1,jnp.minimum(t,998)]
    force=ref[0]+6.*(ref[1]-obs[0])+30.*(ref[2]-obs[1])
    return jnp.asarray([jnp.clip(force,-1.,1.)],jnp.float32),(t+1,x0)
```

</details>

General internet access is disabled by default. Add `--allow-internet` to enable it.

See the [task guide](tasks/continuous_mountain_car/README.md) for multiple seeds
and reporting, or read the complete initial sandbox previews:
[Codex](previews/continuous-mountain-car/codex.md),
[Claude Code](previews/continuous-mountain-car/claude.md), and
[OpenCode](previews/continuous-mountain-car/opencode.md).

## Setup your own task

Define a `Task` in a Python module. Give it a **task specification** describing what to build and which metric to optimize, a **fitness function** that scores the submitted solution, and a **Docker image** with the task’s dependencies. See the [Mountain Car task](tasks/continuous_mountain_car/__init__.py), or the smaller [affine task definition](tasks/affine/__init__.py) and its [evaluator](tasks/affine/evaluate.py).

The image must contain Python and your environment's dependencies. You can build it on the execution host or use an image from Docker Hub or another registry. AutoAstra reuses the local image if present and pulls it if missing; it does not build images automatically.

<details>
<summary><strong>Example: Mountain Car task object</strong></summary>

From [`tasks/continuous_mountain_car/__init__.py`](tasks/continuous_mountain_car/__init__.py):

```python
"""Code policies for Gymnax Continuous Mountain Car."""

import json
from pathlib import Path

from autoastra.task import Task
from .evaluate import evaluate

_directory = Path(__file__).parent

task = Task(
    task_spec=json.loads((_directory / "task_spec.json").read_text()),
    fitness_fn=evaluate,
    image="autoastra-mountain-car:cpu",
    starter=(_directory / "starter.py").read_text(),
    context_files={name: (_directory / name).read_text() for name in
                   ("policy_api.md", "environment.md")},
    run_config=json.loads((_directory / "run_config.json").read_text()),
)
```

`starter` provides the initial solution, `context_files` adds read-only instructions,
and `run_config` sets the time, token, and evaluation budgets.

</details>

If your module is `my_task.py` and the object is named `task`, preview it first to check the instructions and files the coding agent will see:

```sh
autoastra preview my_task:task --output previews/my-task --print-to previews/my-task.md
```

Then start the run:

```sh
autoastra run my_task:task --output runs/my-task
```

## Builder-only mode

Use `BuildTask` when you already have a proposal and will evaluate the implementation elsewhere.
Install this fork with `python -m pip install -e .` from its checkout. Preview works without Docker.
For a build, configure the same Linux Docker host and coding agent as for `autoastra run`.
The default model gateway and `lifetime` need host Unix sockets mounted into the container.
Docker Desktop on macOS can reject these connections even when a test agent can edit files.

For example, save this as `proposal.py` next to your original `train.py`.

```python
from pathlib import Path
from autoastra import BuildTask

task = BuildTask(
    prompt="Shorten the learning rate warmup.",
    specification="Use 128 warmup steps. Preserve the decay schedule and all other settings.",
    starter=Path(__file__).with_name("train.py").read_text(encoding="utf-8"),
    filename="train.py",
    image="python:3.12-slim",
)
```

The agent receives the prompt, specification and original source as read-only context,
plus a writable copy of the source. Supply additional text files through `context_files`.
The agent can run shell commands in the development container. It is instructed to leave
training and scoring to the reviewer. The only AutoAstra tool it gets is `lifetime`.
There is no fitness function, candidate selection, job submission or automatic evaluation.

```sh
autoastra preview proposal:task --output previews/proposal
autoastra build proposal:task --output runs/proposal --time-seconds 600
autoastra result runs/proposal
```

To call the builder directly from another project, pass a fresh destination for each run.

```python
from autoastra.autoresearch import RunnerConfig, build
from autoastra.sandbox import SandboxConfig
from proposal import task

result = build(
    task,
    destination="runs/implementation",
    config=RunnerConfig(),
    sandbox_config=SandboxConfig(cpus=4, memory_mb=8192, gpus=0),
    run_config={"time_seconds": 600, "max_tokens": 50000},
)
if result["status"] == "completed":
    print(result["solution"], result["diff"])
else:
    print(result["stop_reason"], result["error"])
```

The default time limit is 600 seconds. An optional token limit uses reported usage.
After the container stops, the builder exports only the declared file to `output/train.py`
and writes `changes.diff`. The file must be changed, nonempty UTF-8 text up to 1 MiB.
Links are rejected. Python files are checked for syntax without executing them on the host.
Review the diff before running any exported code. A completed build says nothing about
correctness or performance.

Inspect `result.json` and `task/ledger/ledger.md` for the outcome. A failed, interrupted
or budget-stopped session leaves its workspace available for inspection with no solution
path in the result.

## Citation

If you use this code in your research, please cite [Coding Agents Are Zero-Shot Coordinators](https://arxiv.org/abs/2611.37528).

```bibtex
@misc{chirra2026codingagentszeroshotcoordinators,
  title = {Coding Agents Are Zero-Shot Coordinators},
  author = {Shashank Reddy Chirra and Ryo Nakahashi and Shimon Whiteson and Jakob Foerster},
  year = {2026},
  eprint = {2611.37528},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url = {https://arxiv.org/abs/2611.37528}
}
```
