# Reproducing DynaEval

[Install both benchmark views](../README.md#load-the-benchmark) before running the evaluations. This repository provides the code needed
for the paper's FH, Oracle, and OST evaluations, response-applied state (RAS)
analysis, and state-injection experiments. Run commands from the repository root.
The package does not contain model weights, API credentials, bulk generated
model-response logs, or unrelated dataset versions and exploratory experiments.
It retains the small adjudication records needed by the RAS audit.

## Contents

| Path | Purpose |
| --- | --- |
| `data/dynaeval_dataset_v12.jsonl` | Incremental task updates used by FH. |
| `data/dynaeval_dataset_v12_oracle.jsonl` | Complete current tasks used by Oracle and OST. |
| `data/dynaeval_dataset_v12.database_metadata.jsonl` | Sequence-to-Spider-database scoring map. |
| `data/spider_v12_generation/database_generated_hardness.jsonl` | Database difficulty labels for stratified metrics. |
| `data/raw/spider/spider_data/database/` | The 127 SQLite databases needed to score the 200 database sequences. These are scoring fixtures, not another DynaEval dataset version. |
| `scripts/run_evaluation.py` | FH, Oracle, and OST generation and scoring. |
| `evaluation/`, `model.py`, `config.py`, `utils.py` | Shared answer extraction, graders, model client, and utilities. |
| `analysis/history_state_heatmap/` | RAS extraction, source assignment, adjudication, and Figure 4 rendering. |
| `scripts/run_v12_state_injection.py` | Independent current-turn replacement with the complete state. |
| `analysis/state_injection_controls/` | RR, HR, and ES appended-information controls and paired statistics. |
| `analysis/partial_state_injection/qwen3-8b/` | Update-result and inherited-condition ablation. |
| `analysis/state_repair_persistence/qwen3-8b/` | Single and repeated injection continuations. |

The two JSONL views have identical `(seq, turn, domain, answer, level)` values:
543 sequences, 11 turns each, and 5,973 rows per view. The model-facing
`prompt` differs between views. The imported SQLite files are limited to the
database IDs used by these sequences.

## Setup and offline check

Use Python 3.10 or newer on Linux. The code scorer executes candidate Python
programs in restricted subprocesses; use a disposable compute environment.
Install the pinned SQL parser and other dependencies, then check the data:

```bash
python -m pip install -r requirements.txt
python verify_materials.py
```

The generators need an OpenAI-compatible model endpoint. Set `OPENAI_BASE_URL`
and `OPENAI_API_KEY`, or pass the available endpoint flags shown by each
runner's `--help`. No endpoint is contacted by `verify_materials.py`.

## Main FH, Oracle, and OST runs

```bash
python scripts/run_evaluation.py \
  --mode fh oracle ost --model qwen3-8b \
  --base-url http://localhost:8000/v1 --max-tokens 4096 --runs 1
```

Use the [Table 1 run counts](table1.csv) for each model and protocol. The example runs one replicate. Qwen3-8B uses five in Table 1.
`fh` uses the incremental JSONL; `oracle` uses the complete-state JSONL while
retaining the model's conversation history; `ost` uses the same complete-state
JSONL with a fresh conversation at each turn. The runner writes response logs
under `logs_test/state_pressure_v12/<model>/` and scores under
`results_test/state_pressure_v12/<model>/`. Rerunning resumes completed work.
The database scorer uses the imported SQLite fixtures and metadata automatically.

For a request-free check of the selected data and prompt budget:

```bash
python scripts/run_evaluation.py --mode fh oracle ost \
  --model qwen3-8b --estimate-only
```

## RAS analysis

After generating Qwen3-8B FH run 1, the Figure 4 mathematics analysis uses the
frozen 105-sequence inclusion ledger in
`analysis/history_state_heatmap/full_output/agg_math/inclusion_stats.json`.
The commands below are offline and do not call a model:

```bash
python analysis/history_state_heatmap/math_aggregate.py
python analysis/history_state_heatmap/adjudicate.py
python analysis/history_state_heatmap/gt_provenance.py
python analysis/history_state_heatmap/ras_panel_v7.py
python analysis/history_state_heatmap/plot_paper_figure4.py
```

`ras_panel_v7.json` contains the underlying source-mass arrays. The plotting
script writes `figure4.pdf`, `.svg`, and `.png` beside itself. The broader
math/code/database extraction pipeline is also included; after both FH and
Oracle run-1 logs and FH scores exist, run `db_run.py`, `mc_run.py`, then
`aggregate.py` in that order to regenerate its cross-domain audit files.

## State injection

All intervention runners require the corresponding FH run-1 log as the
unaltered history prefix. They write new responses locally and do not require
prepackaged model outputs.

### Current-turn state replacement

```bash
python scripts/run_v12_state_injection.py \
  --model qwen3-8b --base-url http://localhost:8000/v1 \
  --inject-turns 2-10 --runs 1
```

### Appended reminder, history recap, and effective state

The frozen cohort and exclusion lists are in `analysis/state_injection_controls/`.
Build model-specific materials from its own FH log, then run the conditions:

```bash
python analysis/state_injection_controls/scripts/build_materials.py \
  --mode full --model-tag qwen3-8b
python analysis/state_injection_controls/scripts/run_controls.py \
  --model qwen3-8b --instances \
  analysis/state_injection_controls/materials/instances_full.jsonl \
  --log-subdir qwen3-8b --base-url http://localhost:8000/v1 \
  --conditions review_reminder historical_recap effective_state
```

For the Haiku control, build materials with `--model-tag claude-haiku-4-5`,
`--run1-log` pointing to Haiku's FH run-1 log, and `--suffix _haiku`.
Run `simultaneous_fh review_reminder historical_recap effective_state` with
`--model claude-haiku-4-5 --log-subdir claude-haiku-4-5`. Once both models'
logs exist, run `analysis/state_injection_controls/scripts/score_and_stats_multi.py`.

### Partial state injection

```bash
python analysis/partial_state_injection/qwen3-8b/build_materials_v4.py
python analysis/partial_state_injection/qwen3-8b/run_experiment_v2.py
python analysis/partial_state_injection/qwen3-8b/analyze_v2.py
python analysis/partial_state_injection/qwen3-8b/verify_v2.py
```

This experiment uses Qwen3-8B FH run 1 and the imported databases. The
material builder produces the task-level state cards and the 313-target
eligible cohort. The runner uses `OPENAI_BASE_URL` and `OPENAI_API_KEY`,
defaulting to a local vLLM endpoint.

### One-time and repeated state injection

```bash
python analysis/state_repair_persistence/qwen3-8b/build_cohort.py
python analysis/state_repair_persistence/qwen3-8b/run_experiment.py
python analysis/state_repair_persistence/qwen3-8b/verify.py
python analysis/state_repair_persistence/qwen3-8b/analyze.py
```

This experiment starts three separate continuations from Qwen3-8B's first
five FH turns. It uses the FH run-1 log and scored results to build its cohort;
its runner also reads `OPENAI_BASE_URL` and `OPENAI_API_KEY`. The analysis
scripts produce paired scores and bootstrap summaries from a local SQLite
checkpoint.

## Release notes

The experiment code is copied from the project while retaining its scoring
and prompt logic. Release-only changes replace machine-specific paths and
internal endpoints with package-relative paths or configurable local defaults.
The partial-injection runner also tolerates the absence of its earlier pilot
checkpoint, which is not part of this package. Regenerating model results
requires the model versions, provider settings, and run counts documented in
the paper; the two datasets alone do not contain generated responses.

## Figure 7 from archived inputs

Run `python figures/figure7/redraw.py` from the repository root. It reads the preserved dispersion rows and partial and repeated injection summaries in `figures/figure7/inputs/`. The script resamples whole sequences 2,000 times with seed 20260917, retaining repeated draws. It writes the combined figure, individual panels, statistics and a manifest beside the script. The release uses DejaVu Serif for portability. Regenerated model outputs are kept separate from these archived inputs.
