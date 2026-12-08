# DFT-Agent Bench Anonymous Artifact

This artifact accompanies a double-blind AI4Mat-NeurIPS 2026 short-form
submission. It contains the complete predefined 100-task diagnostic slice, the
scoring and provenance-gating code, the two frozen agent implementations and
their prompts, and the per-task scores and analysis used for the paper's primary
matched comparison.

## Primary result

Both agents use the same `deepseek-v4-pro` model on the same 100 tasks. Code and
task definitions are fixed, v5.1 experience retrieval is disabled, all tasks are
paired, and unsuccessful runs are scored as zero. The slice was defined in
advance for diagnosis: 73 tasks have baseline headroom and 27 are saturated
controls. It is not a random sample of the complete benchmark.

Run the released-score analysis with Python 3.10 or newer:

```bash
python analysis/frozen_matched.py summarize \
  --scores results/frozen_matched_scores.csv \
  --samples 100000 \
  --seed 20260817
```

Expected rounded output:

```text
v1 mean                         0.706
v5.1 mean                       0.876
paired difference              +0.170
95% paired task bootstrap CI   [0.108, 0.234]
```

`results/frozen_matched_summary.json` contains the full-precision result.

## Contents

- `questions/`: the 100 task definitions and referenced DOS ground-truth curves
- `schema/prompts/`: benchmark prompt templates
- `pseudos/`: upstream download script and checksums for the pseudopotentials
- `harness/`: task loader, evaluator, scorer, provenance audit, and runner
- `solvers/v1/`: frozen near-bare ReAct baseline (source revision `82feeec`)
- `solvers/v5_1/`: frozen engineered agent (source revision `10f9283`)
- `results/`: one gated score per agent and task, plus the generated summary
- `analysis/`: deterministic export and paired-bootstrap analysis

The experience-store data are intentionally absent because retrieval was off in
the primary comparison. API credentials, execution transcripts, private service
configuration, and pseudopotential binaries are not distributed.

## Re-running tasks

The harness requires Python dependencies from `harness/requirements.txt`, one
solver's requirements, Quantum ESPRESSO 7.5, and the GBRV USPP PBE v1.5
pseudopotentials named by each task JSON. Put the QE executables on `PATH`, make
the pseudopotentials available to the solver environment, and set
`DEEPSEEK_API_KEY`.

Example harness invocation:

```bash
python harness/run.py \
  --task-id M1_T2_Si_bands_dos \
  --solver solvers/v1/agent/solve.py \
  --solver-args "--model deepseek-v4-pro" \
  --runs-dir workdir/v1-si
```

For the engineered arm, use `solvers/v5_1/solve.py` and append
`--no-experience` to `--solver-args`. The released CSV is the review
artifact for the paper's frozen executions; live API and numerical runs need not
be bitwise identical.

## Provenance and sanitization

The benchmark code was exported from source revision
`6aa682bd0d5e61598118b71984ea2f85711483e7`. The solver revisions are listed
above. The artifact starts with fresh Git history and an anonymous commit
identity. Environment-specific absolute paths, contributor names in comments,
and a maintainer issue URL were replaced with generic equivalents; no scoring,
task value, agent decision logic, or released result was changed.

No API key, token, credential file, private endpoint, execution transcript, or
original repository remote is included.
