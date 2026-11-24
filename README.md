# Discipline Repair Agent

The Discipline Repair component of the Proctor C-to-Rust translation pipeline.
Discipline Repair is a Step 1 *non-local* transformation, running after Translation
(C2Rust + Crat) and Abstraction Recovery, and before Step 2 local type-directed
transformations.

Translated C idioms often violate Rust safety disciplines (e.g. pointer arithmetic
with negative offsets, or aliased pointers mutating shared memory). This component
identifies such violations dynamically using a sequential suite of modular discipline
tools (`DisciplineTool`), prompts an external coding agent for scoped repairs, and
verifies each repair against independent compiler and test suite oracles.

Currently active discipline tools:
- `ptr-offset` (`ptr_offset_analyzer`): detects and repairs negative pointer offsets.
- `axm-violation` (`axm_violation_analyzer`): detects and repairs Aliasing XOR Mutation (AXM) violations.

This project drives an existing coding agent binary non-interactively, once per
iteration, and serves as the deterministic harness around it: it generates targeted
prompts, gathers independent evidence, and authoritatively evaluates the result.

## Environment and Setup

### 1. Prerequisites

- **Python**: >= 3.13, managed with `uv`.
- **Rust Toolchain**: `nightly` with `rustc-dev` and `llvm-tools-preview` components (required by analyzer compiler plugins):
  ```bash
  rustup toolchain install nightly --component rustc-dev llvm-tools-preview
  ```
- **Agent Binary** (for live runs): `opencode`, `claude-code`, or `antigravity` available on `PATH`.

### 2. Workspace Installation

Clone with submodules, sync the Python environment, and install hooks:

```bash
# Initialize analyzer submodules
git submodule update --init --recursive

# Install Python dependencies and pre-commit hooks
uv sync
uv run pre-commit install --hook-type pre-commit --hook-type pre-push
```

### 3. Resource Setup (`./setup.sh`)

Compile the analyzer crates and configure the test infrastructure.

```bash
# Standard setup (analyzers only; testinfra is resolved at PROCTOR_TESTINFRA_ROOT)
./setup.sh

# Link an existing local checkout of test_infrastructure
./setup.sh --testinfra /path/to/test_infrastructure

# Or clone a standalone copy of test_infrastructure at the pinned commit
./setup.sh --testinfra clone
```

### 4. Environment Variables

The harness respects two environment variables for system integration and portability:

| Variable | Description | Default Fallback |
| :--- | :--- | :--- |
| `PROCTOR_TESTINFRA_ROOT` | Root directory of `test_infrastructure`. Used by both the orchestrator and generated scripts for the agent. | `src/resources/test_infrastructure` |
| `PROCTOR_DR_AGENT_ROOT` | Root directory of `discipline_repair`. Used by generated scripts for the agent to use | Repository root resolved at scaffolding time |

## Entry Points

### 1. Standalone CLI (`dr-agent`)
Designed for local development and debugging:

```bash
# Live run with a coding agent (opencode, claude-code, or antigravity)
uv run dr-agent --rust-project <project> --run-dir <directory> --agent opencode

# Select specific discipline tools to run in sequence
uv run dr-agent --rust-project <project> --run-dir <directory> --tools ptr-offset axm-violation

# Rounds over the tools (default 2): a repair one tool accepts can bring back another
# tool's sites, so later rounds run again the tools whose code a repair changed
uv run dr-agent --rust-project <project> --run-dir <directory> --max-rounds 3

# What one repair attempt covers, per tool: file, function or cause
# (defaults: --ptr-offset-group-by file, --axm-group-by cause)
uv run dr-agent --rust-project <project> --run-dir <directory> --axm-group-by function

# Skip debug info in the instrumented build (functions are then not recovered;
# not allowed with a group-by of function)
uv run dr-agent --rust-project <project> --run-dir <directory> --no-debuginfo

# Offline deterministic replay (requires no agent binary, LLM API, or compilers):
# a run's recorded reports stand in for the analyzer, one per call
uv run dr-agent \
  --rust-project <project> \
  --run-dir <directory> \
  --agent fake \
  --tools axm-violation \
  --replay <path/to/baseline.json> <path/to/after.json>

# Replay a run of several tools: each replays its own reports
# (--replay gives every tool the same ones, from the first)
uv run dr-agent \
  --rust-project <project> \
  --run-dir <directory> \
  --agent fake \
  --ptr-offset-replay <artifacts>/iterations/01-ptr-offset/baseline/baseline.json \
                      <artifacts>/iterations/01-ptr-offset/01/after.json \
  --axm-replay <artifacts>/iterations/02-axm-violation/baseline/baseline.json \
               <artifacts>/iterations/02-axm-violation/01/after.json
```

### 2. Standalone Analyzers
The underlying analyzer drivers can also be invoked directly:

```bash
uv run ptr-offset-analyzer --rust-project <project>
uv run axm-violation-analyzer --rust-project <project>
```

### 3. Pipeline Stage (`dr-stage`)
The Proctor stage contract interface used by cluster orchestrators:

```bash
uv run dr-stage --input stage_input.json --output stage_output.json
```

A run that finishes is reported as `success` with residue in `metrics` (partial repairs
remain usable by downstream pipeline stages). Only runs that cannot complete due to harness
failures report `failure` with diagnostic details in `error`. The exit code is `0` unless the
status is `failure`.

## Pipeline Contract

- **Inputs**: Rust project (**read-only**), output destination, test package, and optional C project.
- **Deliverable**: `out/rust` (a Cargo-buildable, test-passing Rust project preserving Git history).
- **Evidence**: `out/artifacts` (`stage_output.json`, `dr-agent.log`, `report.json`, and `iterations/`: one directory per pass of a tool, with its baseline and attempts).
- **Scratch**: `work/` (isolated staging workspace; cleaned up on completion).
- **Console**: Strictly silent. Nothing reaches stdout/stderr; all logging and execution streams are redirected to `dr-agent.log`.

It repairs **one project per invocation**. Batch corpus iteration belongs to outer orchestrators or cluster scripts.

## Execution Lifecycle

1. **Staging**: Copy the input into an isolated staging workspace. The input project is
   never modified in place, ensuring an agent exploring upwards cannot affect source files.
2. **Sequential Instrumentation**: Instrument the staged project with active discipline
   tools sequentially, run the test suite, and record concrete violation occurrences.
3. **Target Grouping**: Group occurrences into targets, per tool -- one per file, one per
   enclosing function, or (axm-violation, its default) one per cause, the cause that alone
   removes the most sites first -- and select the next target in deterministic order.
4. **Agent Repair**: Prompt the coding agent non-interactively to repair that target within its workspace.
5. **Authoritative Gate Evaluation**: Evaluate the attempt across a three-stage gate:
   - **Compiler Build**: Does `cargo build` succeed?
   - **Test Oracle**: Does the test suite pass under `testinfra`?
   - **Re-instrumentation**: Did the target violations decrease without introducing new violations?
   Agent self-reports are never consulted; only independent verification decides the verdict.
6. **Checkpoint or Rollback**: Accept and Git-checkpoint on clean verification, or roll back
   to the prior state on rejection. Repeat per target until resolved or budget is exhausted.
7. **Rounds**: A repair one tool accepts changes the code the other tools measured, and can
   bring their sites back. After the first round over the tools, each later round runs again,
   in order, the tools a repair accepted since their last pass may have affected; targets a
   tool gave up on stay given up on. The rounds end when no repair changes another tool's
   code, or after `--max-rounds` (default 2). A tool still affected then is measured, not
   repaired, so every tool's final count is of the delivered code.
8. **Delivery**: Deliver the final verified project to the output destination.

## Output Layout

The only outputs are the exit code and the corresponding artifacts of the format:

```
<run-dir>/
  out/
    rust/              the repaired project -- the deliverable, and only that
    artifacts/
      stage_output.json  status, metrics, error
      dr-agent.log       complete redirected output stream
      config.json        run configuration used
      report.json        full final outcome, each pass's baseline and final report
      accepted.diff      only for a run that did not finish: the repairs it accepted
      iterations/
        01-ptr-offset/   one per pass of a tool, numbered in the order they ran
          baseline/      the report the pass started from (baseline.json), and the
                         analyzer's raw output it was read from (instrument/)
          final.json     the report the pass ended with
          01/            one per attempt, numbered within the pass:
                           target.json, prompt.md, sites.json,
                           previous/ (on a retry: the rejected attempt),
                           agent.jsonl (streamed live), agent.log,
                           agent.stderr.log (when non-empty), attempt.diff,
                           before.json, verdict.json,
                           after.json and instrument/ (when it built)
          02/
        02-axm-violation/
          baseline/, 01/, …, final.json
        03-ptr-offset/   a later round: the axm repairs changed ptr-offset's code
          baseline/, final.json
                         (and its attempts, if it found sites to repair; a pass
                         that only measured, as the rounds ran out, has none)
  work/                staging copies; scratch, not output
```

The passes in order, and the attempts in order within each, are the order in which the
project was changed. A missing `attempt.diff` indicates the agent made no changes; an
attempt that did not build has no `after.json` and no `instrument/`: nothing was
re-analysed. Checkpoints preserve the project's Git history across repairs.

A resumed run (`--resume`) follows the same schedule: a pass the stopped run finished
(its `final.json` is there) is taken as recorded, and the one it was cut short in
continues its numbering. An attempt a stop cut short
is kept as `NN-interrupted/` and attempted again. The resumed run's first report goes to
`NN-resumed/`, after the attempt whose code it measured, and the pass keeps its original
`baseline/`. A run recorded before attempts were kept by pass cannot be resumed and has
to be started again.
