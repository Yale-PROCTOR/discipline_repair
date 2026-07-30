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

Both build the same `RunConfig` and run the same loop.

**`main`** -- flags, for local development:

```bash
uv run main --rust-project <project> --output <destination> --agent opencode
```

Exit code is `0` when every occurrence was repaired, `1` otherwise.

**`dr-stage`** -- the proctor stage contract, for the orchestrator.
`stage.toml` declares what we consume and produce:

```bash
uv run dr-stage --input stage_input.json --output stage_output.json
```

Note `--output` means different things: the repaired project to `main`, the output
envelope to `dr-stage`. That is why they are separate entry points rather than one with a
flag.

The stage reports a completed run as `success` whatever it managed to repair, with the
residue in `metrics`; a partial repair still leaves a project the rest of the pipeline can
use. Only a run that could not finish is a `failure`, and it says why in `error`. Exit
code is `0` unless the status is `failure`.

## Setup

Python >= 3.13, managed with `uv`. The sole runtime dependency is `pydantic`.

```bash
uv sync
uv run pre-commit install --hook-type pre-commit --hook-type pre-push
uv run main --help  # the options
```

A real run additionally needs `cargo` and `rustup` with a nightly toolchain, the
`ptr_offset_analyzer` instrumentation tool, and the chosen agent binary (`claude` or
`opencode`) on `PATH`. Without them, recorded instrumentation reports can be replayed
instead -- `--replay` on the CLI, `config.replay` in a stage envelope -- which exercises
everything but the tool and the agent.

## Evidence output

Nothing reaches the terminal, on either the success or the failure path -- the exit code
and, for the stage, the output envelope are the whole report. Everything else is written
under `<output>/.dr_agent/`, or under the `artifacts_dir` a stage envelope names:

```
.dr_agent/
  log.err              every stream the process writes
  config.json          the configuration this run used
  baseline.json        the first instrumentation report
  report.json          the outcome of the whole run
  instrument/NNN/      one directory per instrumentation pass
  iterations/NN-<target>/
                       prompt.md, before.json, after.json, verdict.json,
                       agent.stdout, agent.stderr, attempt.diff
```

A missing `attempt.diff` means the agent changed nothing.
