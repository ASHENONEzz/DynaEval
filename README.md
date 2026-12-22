# DynaEval

[Paper (ICLR 2027)](https://openreview.net/forum?id=FBehQjLVYZ) · [Dataset](data/README.md) · [Reproduction guide](docs/REPRODUCING.md) · [Results](docs/table1.csv) · [Citation](CITATION.cff)

**What happens when a user asks a model to undo a change?** In the example below, the user changes a number from 64 to 256, then asks to go back to the first turn and add 10. The model does the arithmetic correctly but keeps 256. It answers **26** instead of **22**.

![Figure 1. Accuracy falls over eleven turns. A worked example shows a model retaining the wrong logarithm argument after a rollback.](docs/figures/figure-1.png)

DynaEval measures how well language models track changing requirements across a conversation. In [*DynaEval: Large Language Models Struggle to Track Evolving Task States*](https://openreview.net/forum?id=FBehQjLVYZ), all ten models were less accurate on the last turn than on the first. Mean accuracy fell from **67.9% to 32.9%**. When each turn spelled out the current task, final accuracy reached **66.9%** with the same history policy.

## Contents

- [The benchmark](#the-benchmark) · [Evaluation protocols](#evaluation-protocols)
- [Results](#results) · [Where errors come from](#where-errors-come-from) · [What helps](#what-helps)
- [Getting started](#getting-started) · [Load the benchmark](#load-the-benchmark) · [Evaluate a model](#evaluate-a-model)
- [Reproducing the experiments](#reproducing-the-experiments) · [Usage and licensing](#usage-and-licensing)

## The benchmark

Each of the **543 conversations** begins with a task and continues through ten revisions. A revision can change a value, add a constraint, or restore an earlier version of the task. Each turn has two prompts that share a target and a reference answer.

For example, at turn 4 of [sequence 298](data/README.md#inspect-a-pair), the two prompts ask for the same calculation.

| View | What the model sees | Answer |
| --- | --- | ---: |
| Incremental | Add an `offset` of -4 to the final result, and replace the `multiplier` with 2. | 12 |
| Complete | Evaluate $2\log_2 256 - 4$. | 12 |

The incremental prompt leaves two facts implicit. The model must recover the base of the logarithm from turn 1 and its argument from turn 2.

![Figure 6. Paired incremental and complete prompts for a Python function, a logarithm and a database query.](docs/figures/figure-6.png)

The [dataset](data/README.md) includes 193 mathematics, 150 Python and 200 SQL conversations. Each view contains **5,973 turns**. Join the views on `(seq, turn)` to compare the same task under different conditions.

## Evaluation protocols

The three protocols vary what the model sees at the current turn and whether it can read earlier messages.

![Figure 3. Three paths through the evaluation loop show where task updates and conversation history enter the model context.](docs/figures/figure-3.png)

| Protocol | Current prompt | Earlier user and model messages |
| --- | --- | --- |
| **FH** · Full history | Initial task, then incremental updates | Retained |
| **Oracle** | Complete current task | Retained |
| **OST** · Oracle single turn | Complete current task | Cleared |

Compare **FH with Oracle** to see how performance changes when the model receives the current conditions explicitly. Compare **Oracle with OST** to measure the effect of conversation history when both prompts already contain everything needed to solve the task.

## Results

### Accuracy over eleven turns

Under FH, mean accuracy fell by **35.0 percentage points**. Oracle finished within one point of its starting accuracy. OST also declined, so part of the change across turns persists even when each task is presented independently.

![Figure 2. Individual model trajectories and ten-model means for FH, Oracle and OST.](docs/figures/figure-2.png)

| Mean accuracy across ten models | Turn 1 | Turn 11 | Change |
| --- | ---: | ---: | ---: |
| FH | 67.9% | 32.9% | −35.0 pp |
| Oracle | 67.5% | 66.9% | −0.6 pp |
| OST | 68.0% | 60.7% | −7.3 pp |

[Download Table 1 as CSV](docs/table1.csv) for all eleven turns, model IDs and run counts.

### Which tasks show the largest gap?

At turn 11, the gap between Oracle and FH was largest for SQL. Supplying the full query requirements raised mean accuracy from **16.8% to 66.6%**. The corresponding gaps were 25.9 points for mathematics and 23.4 points for Python.

![Figure 8. Final-turn accuracy by domain and model. Dark bars show FH and light bars show Oracle.](docs/figures/figure-8.png)

### Where errors come from

A response can reveal which version of a task the model solved. For 105 mathematics conversations, we traced the values used by Qwen3-8B back to the turns that introduced them. We then compared those turns with the sources of the values the task actually required.

![Figure 4. Heatmaps compare the turns that supplied required values with the turns that supplied values used in model responses.](docs/figures/figure-4.png)

Early in the conversation the two distributions track each other closely. By turn 11, the values used in responses came from turn **5.4** on average, while the required values came from turn **7.0**. The rollback in Figure 1 illustrates why choosing the right version matters.

### What helps

**Does repeating the conversation help?** At turns 8–10, appending a chronological recap of past requests improved accuracy by 1.86 points for Qwen3-8B and 1.43 points for Claude Haiku 4.5. Appending the conditions that still applied improved accuracy by **35.82** and **21.43** points, respectively.

![Figure 5. Replacing the current prompt brings accuracy close to Oracle across seven models. Appending the effective state produces larger gains than reminders or recaps.](docs/figures/figure-5.png)

**What information matters?** On 313 database turns, Qwen3-8B reached 21.4% accuracy under FH. Giving it the result of the latest update raised accuracy to 47.0%. Giving it only the earlier conditions that still applied yielded 36.5%. Providing both raised accuracy to **75.1%**.

![Figure 7. Accuracy by number of source turns, by the information supplied and by how often the model receives a complete task description.](docs/figures/figure-7.png)

**How long does a correction last?** When Qwen3-8B received the complete task once at turn 6, most of the gain had disappeared by turn 8. Giving it the complete task at every subsequent turn kept accuracy between 68.9% and 73.5% across the three domains.

## Getting started

Clone the repository on Linux with Python 3.10 or newer. The following commands test the three protocols on a synthetic conversation and redraw Figure 7 from archived results. They require neither a model endpoint nor the benchmark download.

```bash
git clone https://github.com/ASHENONEzz/DynaEval.git
cd DynaEval
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python figures/figure7/redraw.py
```

### Load the benchmark

The data are distributed separately from this code repository. Download the [OpenReview supplementary ZIP](https://openreview.net/attachment?id=FBehQjLVYZ&name=supplementary_material) if you have access. Pass its local path to the importer. It verifies checksums against the v12 release, installs only the required data files and leaves existing files intact.

```bash
python scripts/import_data.py /path/to/supplementary_material.zip
python verify_materials.py
python scripts/run_evaluation.py --mode fh oracle ost --model qwen3-8b --estimate-only
```

Expect 543 sequences, 5,973 turns per view and 127 SQLite databases. The estimate uses no model calls.

## Evaluate a model

Point the runner at an OpenAI-compatible endpoint. Set `OPENAI_API_KEY` in the environment if required. Replace `qwen3-8b` with the served model ID. This example requests two math turns per protocol and can incur API charges.

```bash
export OPENAI_BASE_URL=http://localhost:8000/v1
python scripts/run_evaluation.py --model qwen3-8b --mode fh oracle ost \
  --domain math --max-sequences 1 --max-turns 2 --runs 1 --max-tokens 4096
```

Check `results_test/state_pressure_v12/<model>/` for scores and `logs_test/state_pressure_v12/<model>/` for conversations. Runs resume from local files. Use a clean checkout for full experiments to keep trial outputs separate.

**Before running the code domain**, use an isolated disposable environment without personal files or privileged credentials. The grader executes generated Python. Its subprocess limits do not provide a security sandbox.

## Reproducing the experiments

The [reproduction guide](docs/REPRODUCING.md) describes the required inputs, model settings, run order and output files.

| Experiment | Entry point |
| --- | --- |
| FH, Oracle and OST evaluation | [Evaluation runner](scripts/run_evaluation.py) and [graders](evaluation/) |
| Historical sources of task values | [Response analysis](analysis/history_state_heatmap/) |
| Replacing the current task and appending reminders or recaps | [State injection](scripts/run_v12_state_injection.py) and [controls](analysis/state_injection_controls/) |
| Supplying part of the task or repeating a correction | [Partial information](analysis/partial_state_injection/) and [persistence](analysis/state_repair_persistence/) |
| Redrawing Figure 7 without model calls | [Plotting script and numeric inputs](figures/figure7/) |

## Usage and licensing

Use whole conversations when sampling. Keep each model's own responses in its history and keep reference answers out of the prompts. The tasks use controlled revisions in three domains. See the [dataset card](data/README.md) for scope and limitations.

The code and original data contributions use the [MIT License](LICENSE). See [third-party terms](THIRD_PARTY.md) for upstream materials. Figures 1–8 are from the [ICLR 2027 paper](https://openreview.net/forum?id=FBehQjLVYZ) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [citation file](CITATION.cff) provides the full reference.
