# DynaEval

[![Offline checks](https://github.com/ASHENONEzz/DynaEval/actions/workflows/check.yml/badge.svg)](https://github.com/ASHENONEzz/DynaEval/actions/workflows/check.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**DynaEval: Large Language Models Struggle to Track Evolving Task States** · ICLR 2027

[Zongtao Yang](https://openreview.net/profile?id=~Zongtao_Yang1) · [Xiang Wang](https://openreview.net/profile?id=~Xiang_Wang17) · [Wei Wei](https://openreview.net/profile?id=~Wei_Wei14) (corresponding author)<br>
Huazhong University of Science and Technology

[Paper on OpenReview](https://openreview.net/forum?id=FBehQjLVYZ) · [Dataset](data/README.md) · [Reproduction guide](docs/REPRODUCING.md) · [Table 1 scores](docs/table1.csv) · [Citation](#citation)

Can a model keep track of which instructions still apply after ten revisions to a task? DynaEval follows **543 conversations of 11 turns** across mathematics, Python and SQL. Each turn has two prompts with the same reference answer. One gives the latest update. The other spells out the entire current task.

Across the ten models in Table 1, mean full-history accuracy fell from **67.9% to 32.9%**. Giving the model the complete task at each turn while retaining the conversation brought final-turn accuracy to **66.9%**.

![Mean accuracy across ten models over eleven turns. FH drops by 35 percentage points, while Oracle finishes near its starting accuracy.](docs/accuracy.svg)

## What changes between protocols?

| Protocol | Prompt at each turn | Previous conversation | Turn 1 | Turn 11 |
| --- | --- | --- | ---: | ---: |
| FH · Full history | Initial task, then incremental updates | Retained | 67.9% | 32.9% |
| Oracle | Complete current task | Retained | 67.5% | 66.9% |
| OST · Oracle single turn | Complete current task | Cleared | 68.0% | 60.7% |

For example, in [sequence 298](data/README.md#inspect-a-pair), the model first evaluates a base-2 logarithm, then changes the argument to 256 and multiplies the result by 3. At turn 4, FH asks it to replace the multiplier with 2 and add −4. Oracle and OST give the entire expression, $2\log_2(256)-4$. All three expect **12**.

## Quick start

Run from the repository root on Linux with Python 3.10+. Test all three protocols with a synthetic example and redraw Figure 7 offline.

```bash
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

## Reproduce the paper

- **Table 1** — [Per-model accuracies and run counts](docs/table1.csv) cover all 30 model–protocol pairs. Each score is a percentage averaged over runs. The chart shows the paper's equal-weight model means.
- **Figure 4 and interventions** — Follow the [experiment guide](docs/REPRODUCING.md) to generate response histories, reconstruct applied states and run the intervention studies.
- **Figure 7** — Run `python figures/figure7/redraw.py` to rebuild all three panels from archived numeric inputs without a model.

## Citation

```bibtex
@inproceedings{yang2027dynaeval,
  title = {{DynaEval}: Large Language Models Struggle to Track Evolving Task States},
  author = {Yang, Zongtao and Wang, Xiang and Wei, Wei},
  booktitle = {International Conference on Learning Representations},
  year = {2027},
  url = {https://openreview.net/forum?id=FBehQjLVYZ}
}
```

## License

The authors release the code and their original data contributions under the [MIT License](LICENSE). The paper is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [third-party sources and terms](THIRD_PARTY.md) for upstream materials.
