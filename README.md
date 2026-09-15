# Discipline Repair Agent

The Discipline Repair component of the Proctor C-to-Rust translation pipeline. C
allows pointer arithmetic with negative offsets; Rust slices require non-negative indices,
so a naive pointer-to-slice conversion introduces panics. This component finds those sites
in a translated Rust project and repairs them.

This project drives an existing coding agent binary non-interactively, once per
iteration, and is the deterministic harness around it: it decides what to ask for,
gathers its own evidence about what happened, and judges the result.

## Contract

Inputs: the input Rust project (read-only), an output destination (empty or
nonexistent), a test package, and optionally the original C project.

Output: a Cargo-buildable, test-passing Rust project at the destination.

It repairs **one project per invocation**. Applying it to a corpus belongs to its
driver, e.g. the orchestrator or a custom script.

## How a run works

1. Copy the input into a staging directory outside the output. The input is never
   modified, and an agent exploring upwards out of its workspace cannot reach it.
2. Instrument the project, run it, and record every negative offset observed.
3. Group those occurrences into targets -- one per enclosing function -- and take the next
   one.
4. Prompt the coding agent to repair that target.
5. Build, test, re-instrument, then judge.
6. Accept and checkpoint, or roll back. Repeat until no occurrences remain or the budget
   is spent.
7. Deliver the workspace to the output destination.

## Two ways in

They differ only in how the configuration arrives.

**`dr-agent`** -- flags, for local development:

```bash
uv run dr-agent --rust-project <project> --run-dir <directory> --agent opencode
```

**`dr-stage`** -- the proctor stage contract, for the orchestrator. `stage.toml` declares
what we consume and produce:

```bash
uv run dr-stage --input stage_input.json --output stage_output.json
```

Either way, a run that finished is a `success` whatever it managed to repair, with the
residue in `metrics` -- a partial repair still leaves a project the rest of the pipeline
can use. Only a run that could not finish is a `failure`, and it says why in `error`.
**Exit code is `0` unless the status is `failure`**; what is left over is in the envelope,
not in the exit code.

## Setup

Python >= 3.13, managed with `uv`. The sole runtime dependency is `pydantic`.

```bash
uv sync
uv run pre-commit install --hook-type pre-commit --hook-type pre-push

# create local resources
mkdir -p src/resources
cd src/resources

# install test_infrastructure
git clone git@github.com:Yale-PROCTOR/test_infrastructure

# install ptr_offset_analyzer
git clone git@github.com:Yale-PROCTOR/ptr_offset_analyzer.git
```

A real run additionally needs `cargo` and `rustup` with a nightly toolchain, the
`ptr_offset_analyzer` instrumentation tool, and the chosen agent binary (`claude` or
`opencode`) on `PATH`. Without them, recorded instrumentation reports can be replayed
instead -- `--replay` on the CLI, `config.replay` in a stage envelope -- which exercises
everything but the tool and the agent.

## What a run leaves behind

Nothing reaches the terminal, on either the success or the failure path -- the exit code
and the envelope are the whole report. `--run-dir` is laid out the way the orchestrator
lays out a stage, so nothing of ours ends up inside the project being handed on:

```
<run-dir>/
  out/
    rust/              the repaired project -- the deliverable, and only that
    artifacts/
      stage_output.json  status, metrics, error
      dr-agent.log       every stream the process writes
      config.json        the configuration this run used
      baseline.json      the first instrumentation report
      report.json        the outcome in full
      instrument/NNN/    one directory per instrumentation pass
      iterations/NN-<target>/
                         prompt.md, before.json, after.json, verdict.json,
                         agent.jsonl, agent.log, attempt.diff
  work/                staging copies; scratch, not output
```

A missing `attempt.diff` means the agent changed nothing.

A stage envelope names these three places itself, and they need not be siblings; the
layout above is what the CLI picks when nobody says otherwise.

The delivered project keeps its version history: a project arriving with a repository
carries it across, our checkpoints extend it, and the result goes out with the project --
so an earlier stage's record of what it did survives ours.
