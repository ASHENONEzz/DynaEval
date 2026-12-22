# Sources and release status

The benchmark adapts seed tasks from the following projects.

| Source | Use in DynaEval |
| --- | --- |
| [MATH](https://github.com/hendrycks/math) · Hendrycks et al. (2021) | Mathematical tasks |
| [HumanEval](https://github.com/openai/human-eval) · Chen et al. (2021) | Python programming tasks |
| [Spider](https://yale-lily.github.io/spider) · Yu et al. (2018) | SQL tasks, source identifiers and 127 SQLite scoring databases |

The paired prompts, state updates and evaluation protocols are described in the DynaEval paper. The database sidecar preserves Spider source keys and omits original question text, SQL and build-time validation records.

The [MIT License](LICENSE) applies to the authors’ code and original data contributions. Upstream content remains subject to its own terms. The benchmark JSONL files and Spider databases are excluded from Git. See the [data setup instructions](README.md#load-the-benchmark) to install a local copy from the paper supplement.
