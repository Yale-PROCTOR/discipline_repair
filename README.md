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

## Pipeline Contract

- **Inputs**: Rust project (**read-only**), output destination, test package, and optional C project.
- **Deliverable**: `out/rust` (a Cargo-buildable, test-passing Rust project preserving Git history).
- **Evidence**: `out/artifacts` (`stage_output.json`, `dr-agent.log`, `baseline.json`, `report.json`, iterations).
- **Scratch**: `work/` (isolated staging workspace; cleaned up on completion).
- **Console**: Strictly silent. Nothing reaches stdout/stderr; all logging and execution streams are redirected to `dr-agent.log`.

It repairs **one project per invocation**. Batch corpus iteration belongs to outer orchestrators or cluster scripts.

## Execution Lifecycle

1. **Staging**: Copy the input into an isolated staging workspace. The input project is
   never modified in place, ensuring an agent exploring upwards cannot affect source files.
2. **Sequential Instrumentation**: Instrument the staged project with active discipline
   tools sequentially, run the test suite, and record concrete violation occurrences.
3. **Target Grouping**: Group occurrences into targets -- one per enclosing function --
   and select the next target in deterministic order.
4. **Agent Repair**: Prompt the coding agent non-interactively to repair that target within its workspace.
5. **Authoritative Gate Evaluation**: Evaluate the attempt across a three-stage gate:
   - **Compiler Build**: Does `cargo build` succeed?
   - **Test Oracle**: Does the test suite pass under `testinfra`?
   - **Re-instrumentation**: Did the target violations decrease without introducing new violations?
   Agent self-reports are never consulted; only independent verification decides the verdict.
6. **Checkpoint or Rollback**: Accept and Git-checkpoint on clean verification, or roll back
   to the prior state on rejection. Repeat per target until resolved or budget is exhausted.
7. **Delivery**: Deliver the final verified project to the output destination.

## Entry Points

### 1. Standalone CLI (`dr-agent`)
Designed for local development and debugging:

```bash
# Live run with a coding agent (opencode, claude-code, or antigravity)
uv run dr-agent --rust-project <project> --run-dir <directory> --agent opencode

# Select specific discipline tools to run in sequence
uv run dr-agent --rust-project <project> --run-dir <directory> --tools ptr-offset axm-violation

# Offline deterministic replay (requires no agent binary, LLM API, or compilers)
uv run dr-agent \
  --rust-project <project> \
  --run-dir <directory> \
  --agent fake \
  --replay <path/to/baseline.json> <path/to/after.json>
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

## Environment and Setup

Python >= 3.13, managed with `uv`. The sole runtime dependency is `pydantic`.

```bash
uv sync
uv run pre-commit install --hook-type pre-commit --hook-type pre-push

# 1. Standard setup (analyzers only; relies on PROCTOR_TESTINFRA_ROOT for testinfra)
./setup.sh

# 2. Fetch-only setup (fetches repositories without building crates, e.g. on host before Docker build)
./setup.sh --no-build

# 3. Setup with local test_infrastructure symlink
./setup.sh --testinfra /path/to/test_infrastructure

# 4. Setup with standalone clone of test_infrastructure
./setup.sh --testinfra clone
```

The `./setup.sh` script clones the analyzer tools at pinned commits and compiles their `instrumenter` and `runtime` crates. Passing `--no-build` fetches/checks out the pinned commits without compiling. It is also declared as the `warmup` hook in `stage.toml` for automated setup during `proctor warmup`.

Alternatively, you can point to a single local checkout of `test_infrastructure` globally across stages via the `PROCTOR_TESTINFRA_ROOT` environment variable without cloning it into `src/resources/`:

```bash
export PROCTOR_TESTINFRA_ROOT=/path/to/test_infrastructure
```

When set, `PROCTOR_TESTINFRA_ROOT` takes precedence in `default_testinfra_root()`, falling back to `src/resources/test_infrastructure` if unset.

Live runs require `cargo` and `rustup` with a nightly toolchain (including `rustc-dev` and
`llvm-tools-preview` components for compiler plugin wrappers), and the chosen agent binary
(`opencode`, `claude-code`, or `antigravity`) on `PATH`.

## Output Layout

Nothing reaches the terminal during a run; the exit code and output artifacts constitute
the entire report:

```
<run-dir>/
  out/
    rust/              the repaired project -- the deliverable, and only that
    artifacts/
      stage_output.json  status, metrics, error
      dr-agent.log       complete redirected output stream
      config.json        run configuration used
      baseline.json      initial combined instrumentation report
      report.json        full final outcome
      instrument/        instrumentation outputs per pass (or instrument/<tool>/)
      iterations/NN-<target>/
                         prompt.md, before.json, after.json, verdict.json,
                         agent.jsonl, agent.log, attempt.diff
  work/                staging copies; scratch, not output
```

A missing `attempt.diff` indicates the agent made no changes. Checkpoints preserve the
project's Git history across repairs.
