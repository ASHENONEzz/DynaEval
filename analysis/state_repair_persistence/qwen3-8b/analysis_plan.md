# 状态注入收益持续性实验 — 冻结分析计划

- **实验 ID**：`srp_v1`（完整 ID = `srp_v1_<config_hash 前 8 位>`，见 `manifest.json`）
- **冻结时间**：2026-09-18（北京时间），在任何正式生成调用之前
- **模型服务**：vLLM `http://localhost:8000/v1`，served id `qwen3-8b`，root `Qwen/Qwen3-8B`，`max_model_len=40960`，`--max-num-seqs 8`，`--enable-prefix-caching`
- **新文件目录**：`analysis/state_repair_persistence/qwen3-8b/`（不覆盖任何旧实验）

## 1. 研究问题

论文 §3.3 的状态注入实验每轮从原始 FH 轨迹独立分叉，测量的是**即时恢复**。本实验问：

> **在第 6 轮提供一次正确有效状态后，收益能否延续到第 7–11 轮？持续提供状态是否进一步改善后续表现？**

单模型（Qwen3-8B）、单次轨迹、预定对比。不以趋势是否理想决定继续、停止或换样本；允许持久收益、收益缩小、无明确差异等结果；**不能**把行为差异解释成模型内部记忆已被修复。

## 2. 三分支设计

每条序列截取第 1–5 轮完整 FH 历史 H5（系统提示 = `FH_SYSTEM_PROMPT`；用户提示 = 当前 `dynaeval_dataset_v12.jsonl` 的 incremental 提示；助手消息 = FH run 1 日志 `raw_response` 原文，保留原始错误回答），复制为三个独立分支，生成第 6–11 轮：

| 分支 | 第 6 轮 | 第 7–11 轮 |
|---|---|---|
| A：FH continuation | incremental prompt | incremental prompt |
| B：One-time state injection | 完整当前状态 prompt（oracle） | incremental prompt |
| C：Repeated state injection | 完整当前状态 prompt（oracle） | 每轮完整当前状态 prompt |

- 状态注入沿用 §3.3（`scripts/run_v12_state_injection.py` 的 `build_injection_messages`）：仅把当轮 incremental 用户提示替换为同 (seq, turn) 的 aligned self-contained oracle 提示；系统提示、任务要求与领域上下文（如 SQL schema）保持不变；不添加答案、解释或解题提示。
- 所有分支每轮的新用户消息与回答都进入该分支下一轮历史；保留 H5 原始回答，不清空、不截断、不滑动窗口；**严禁**从旧 FH 第 6 轮之后消息分叉。
- B/C 第 6 轮请求消息完全一致（同一冻结 H5 + 同一 oracle 提示），分别独立生成，作为两条独立轨迹；允许采样差异。
- 评分目标：三分支同一 (seq, turn) 使用同一 scoring context（由 oracle 轮编译，与 §3.3 及控制实验一致），保证评分口径完全一致。

## 3. 生成配置（三分支统一，沿用 §3.3 已验证设置）

| 参数 | 值 | 依据 |
|---|---|---|
| temperature | 0.0 | §3.3 / 原 FH 基线 |
| max_tokens | 4096 | §3.3 注入日志最大 completion_tokens=4096 实证 |
| stream | False | `run_v12_state_injection.py` 默认 |
| stop_after | None | 同上 |
| thinking | 服务端默认（未发送 `chat_template_kwargs`） | §3.3 注入日志 4887/4887 含 `<think>`，即按服务端默认开启；Qwen3 模板会从历史消息剥离推理内容（控制实验 SPEC 已记录，本次 smoke 实证核验） |
| top_p / seed | 未发送（服务端默认；temperature=0 为贪心解码，seed 无实际作用） | 如实记录，不假设服务端遵循 |
| 重试 | 仅限超时/连接失败/限流/HTTP 5xx；指数退避 [2,4,8,16,30]s，最多 5 次；不因答错、空内容或格式不佳重试 | 预定规则 |

旧 FH 生成配置（背景核查用）：2026-07 主体验证于 `earlier deployment`（temp 0，max_tokens 3072，流式，无可见 thinking），2026-08-20 database 行重生成。当前服务权重版本无法与旧 run 确认同批（服务器与部署不同）——**本实验分数不与旧 FH 第 6–11 轮做同批比较**，旧 FH 后半段仅用于背景核查。

## 4. 样本：纳入/排除规则（正式调用前冻结）

从全部 543 条 × 11 轮 × 3 领域出发，使用所有符合条件的完整序列，不按模型对错抽取子集，不根据第 6 轮及以后表现纳入。三分支使用完全相同清单。

| 规则 | 内容 | 处理 |
|---|---|---|
| E1 | 数据结构不完整：轮次缺失、键不唯一、incremental/oracle 答案或 domain 不一致 | 整条排除 |
| E2 | H5 前缀不真实：T1–5 日志缺失、`raw_response` 为空、或日志 `prompt` ≠ 当前数据集提示 | 整条排除 |
| E3 | 缺失可用 oracle 状态或 reference | 整条排除 |
| E4 | 已确认且未修复的 FH/Oracle 语义缺陷（12 条，来自 `analysis/state_injection_controls/audit/exclusions_full.json`，逐条人工裁决记录） | 整条排除 |
| E5 | 旧日志 T6–T11 提示与当前数据集偏差（本次全量核验新发现 373、429，加上控制实验已记录的 384、525，共 4 条 9 行） | **不排除**：偏差全部为数据集侧歧义修复（把"某个 contact name/phone/outcome"明确为"lexicographically smallest/greatest"）；T1–5 零偏差、目标轮 T6–11 全部按当前数据集重新生成、旧日志行不进入任何分支历史 |

既有模型答错、使用旧状态或生成了错误代码**不是**排除理由——这些历史是干预起点的一部分。不能把单纯的 GT 提取器不支持等同于 benchmark 本身无效。

- 预期 cohort：**531 条**（math 187 / code 148 / database 196）。
- 计划生成数：**531 × 3 × 6 = 9,558 次**（不含 smoke 配置试验与故障重试）。
- 冻结产物：`analysis_plan.md`（本文件）、`cohort.jsonl`、`exclusions.csv`、`manifest.json`（含全部输入 sha256 与配置哈希）。

## 5. Smoke test

固定随机种子 20260918，在冻结 cohort 内每领域抽 2 条，共 6 条，三分支各跑第 6–11 轮（108 次生成）。核验：

1. A/B/C 前 5 轮消息哈希相同；B/C 第 6 轮完整请求哈希相同；领域上下文未丢失；
2. B 仅第 6 轮注入、C 每轮注入；后续历史仅包含本分支真实输出，无跨分支串线；
3. 评分器输出可复现；代码/SQL 沿用原项目受限执行环境；
4. 无静默上下文截断、请求参数被拒绝或普遍 max_tokens 截断（length 比例记录）；
5. thinking 历史剥离实证（含 `<think>` 与剥离后历史 prompt_tokens 对比）。

配置与正式一致 → smoke 结果计入正式运行；若必须修正配置 → 保留旧记录，使用新 experiment/config ID 重跑 smoke，不混用。

## 6. 运行与持久化

- 全局并发上限 8（客户端 ThreadPool=8，与服务端 `--max-num-seqs 8` 对齐）；同一分支内按轮次串行，不同序列/分支并行。
- SQLite checkpoint：唯一键 `(experiment_id, model_id, sequence_id, branch, turn)`，关联 `config_hash`/`prefix_hash`；断点续跑前核对哈希，已完成结果不得重复提交。
- 保存：原始请求/响应、finish_reason、token usage、延迟、重试错误、评分及分支完整消息链；API key 不写入结果。
- 传输类失败 → 该分支标 incomplete（`chain_errors` 表），不当答错、不跳轮；可恢复，重跑续传。
- `progress.json` 每约 60 秒更新：完成生成数、完整序列数、各分支进度、失败/待重试数、吞吐、预计剩余时间。
- 持续监督到全量生成、评分与分析结束；若会话中断，README 留有准确恢复命令。

## 7. 预定分析

**唯一主要终点**：对每条序列 s，

`future_gain_s = mean_{t=7..11}(correct_B(s,t) − correct_A(s,t)) × 100`

**主聚合**：领域内序列等权 → 三领域等权平均（domain-macro）。分领域结果进附录；明确 domain-macro，不与论文其他微平均数字直接混比。

**辅助终点（预定，逐项 95% CI，不做多重比较校正声明）**：
1. 第 6 轮即时恢复：`(correct_B6 − correct_A6) × 100`；
2. 第 7–11 轮持续注入增益：`mean_{t=7..11}(correct_C − correct_B) × 100`。

同时报告 A/B/C 第 6–11 轮逐轮准确率（domain-macro）与配对差值；不只挑被修复的题，不计算仅原错误样本的"总体收益"。

**不确定性**：固定种子 20260918，按领域分层、以整条序列为簇有放回 bootstrap 5,000 次；每个 replicate 在每个领域抽取与原领域等量的序列，保留全部轮次与三分支；**序列抽中 k 次贡献 k 次**（禁止 set/去重后等权）；所有对比使用同一组抽样索引；报告点估计与百分位 95% CI；CI 条件于本次单 run 轨迹，不涵盖重新生成整批轨迹的随机性；不添加 p 值。

**主图**：横轴第 6–11 轮（副标注距注入 0–5 轮），纵轴 domain-macro accuracy，A/B/C 三条曲线，误差带为逐轮序列 bootstrap 95% CI，第 6 轮标注 injection。只画预定六轮。

**描述性**：逐轮 B−A；不通过各轮是否显著推断"显著衰减"；不搜索衰减拐点、最佳轮次或最有利领域。

未完成全部轨迹时：优先恢复；确实无法完成时只用三分支均完整的共同序列计算配对统计，同时报告缺失原因与范围，并标记为不完整实验。

## 8. 解释边界

本实验从同一真实 FH 前缀开始、比较状态支持策略：一次注入同时改变当轮信息与后续回答历史，衡量的是**干预的后续总收益**，不能分解成内部记忆修复、答案质量或某具体机制的独立因果贡献。C 是 repeated state injection，**不是**原论文从首轮开始的 Oracle 条件。

## 9. 交付与验证

交付物：本计划、`cohort.jsonl`、`exclusions.csv`、`manifest.json`、`CHANGELOG.md`、可复现脚本、`checkpoint.sqlite3`、`results_*.jsonl`、`progress.json`、`paired_scores.csv`、`summary.json`、主图 `.pdf/.png`、`README.md`、中文 `report.md`、英文 `paper_text.md`。

针对性验证：重复抽样计权（固定抽样 [A,A,B] → (2A+B)/3）、按领域 macro 聚合、三分支键对齐、轨迹连续性、断点重复写入防护、评分配对与评分可复现。不跑无关全仓库测试。

建议标题：**How Long Do the Benefits of State Injection Persist?**
