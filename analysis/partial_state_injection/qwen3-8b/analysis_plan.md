# 部分状态注入（U/H 分区）实验 — 冻结分析计划

- **实验 ID**：`psi_v1`（完整 ID = `psi_v1_<config_hash 前 8 位>`，见 `manifest.json`）
- **冻结时间**：2026-09-18（北京时间），在任何正式生成调用之前
- **论文位置**：§5.4 *Which State Information Matters?*；与 §5.5 连续轨迹实验（`analysis/state_repair_persistence/`）完全独立，不读取、不修改、不暂停该实验
- **服务**：vLLM `http://localhost:8000/v1`（本机 localhost:8000），served id `qwen3-8b`（已通过 `/v1/models` 验证 root=`.../Qwen/Qwen3-8B`），`max_model_len=40960`，`--max-num-seqs 8`，`--enable-prefix-caching`
- **新文件目录**：`analysis/partial_state_injection/qwen3-8b/`；源数据与已有实验一律只读

## 1. 研究问题

完整状态注入（§3.3 effective-state）的改善，更多来自 **U：本轮更新结果**（本轮操作建立/改变/恢复/删除的状态事实），还是 **H：有效继承条件**（本轮未修改、但仍有效的状态事实）？两者合并（D）是否产生额外收益？

2×2 设计（同一目标轮共用完全相同的原始 FH 历史与当前 incremental prompt，仅追加不同的状态卡）：

| 条件 | 提供 U | 提供 H |
|---|---|---|
| A：FH | 否 | 否 |
| B：Update-result support | 是 | 否 |
| C：Inherited-state support | 否 | 是 |
| D：Full-state support | 是 | 是 |

U/H 是 GT 的语义分区；不根据模型答错哪里选择性修补；不把本轮句子里的所有数字都算 U，也不把所有历史文字都算 H。本实验测量正确状态信息的受控提供效果，不声称自动状态恢复无成本。

## 2. 领域裁定（在查看任何干预结果之前，基于离线可行性探针固定）

按预固定规则（每个领域至少 30 条独立序列有合格目标轮才纳入主 macro），在构建任何干预材料、查看任何模型响应之前运行离线可行性探针（`analysis/history_state_heatmap/psi_probe.py`、`psi_probe2.py`；不读取模型输出、不调用服务）：

| 领域 | 严格规则合格目标轮 | 有合格目标轮的序列数 | 裁定 |
|---|---|---|---|
| database | 488 / 600（含结构事实后；严格规则首轮为 300） | **185** | **纳入主分析** |
| math | 8 / 579 | 4 | 排除：仅覆盖审计 |
| code | 3 / 444 | 1 | 排除：仅覆盖审计 |

- math/code 排除原因（预固定、fail-closed）：`gt_replay` 有限更新指令语言对 logged prompt 链的回放覆盖不足——任何 ≤t 轮存在不可解析/不可判定子句（replay gap）时，该目标轮的 H 完整性无法保证。这是"确实无法可靠拆分"的既定排除，不是事后挑选；两领域仅交付覆盖审计（本计划 §8），不因效果好而事后加入。
- 主分析 = database 单领域；聚合为"领域内序列等权"（单领域时 macro = 该领域均值），论文文字明确范围限定，不与微平均混比，不填补缺失领域。

## 3. 目标轮与样本冻结

- 目标轮：每个 database 序列的第 8、9、10 轮（与 §3.3 晚轮控制窗口一致）。每个 seq–turn 从原始 FH run 1 的 H_(t−1) 独立分叉；四个响应均不进入任何其他目标轮的前缀。
- 起点：全部 200 条 database 序列。**整条序列排除**（R1，预固定）：`analysis/state_injection_controls/audit/exclusions_full.json` 中 12 条 all-model 语义缺陷序列（211、378、191、233、236、246、253、77、94、370、434、436）+ 2 条 qwen3-8b 日志-数据集偏差序列（384、525）；共 6 条 database 序列受影响。
- **目标轮排除**（逐目标记录于 `exclusions.csv`）：
  - R2 前缀完整性：turns 1..t−1 任一轮日志行缺失、`raw_response` 为空、或日志 `prompt` ≠ 当前数据集提示（空白归一化后字节相等）。已核实 373/429 的数据集-日志偏差仅在 T11，不影响任何前缀，不排除（与 5.5 E5 同判）。
  - R3 参考链完整性：turns 1..t 任一轮参考 SQL 解析失败。
  - R4 U 为空：该轮无任何原子/结构事实事件（纯保留/重述轮），或 H 为空（全量回滚且无可独立定义的继承条件）。
  - R5 oracle 行缺失或 reference 与 FH 行不一致。
  - R6 审计发现系统性分区错误且无法按同类规则修复的（记录于 CHANGELOG）。
- 探针实测（预注册记录）：R4 类 h_empty 91、u_empty 3（结构事实纳入后 u_empty 由 183 降为 3）；预期合格 **488 个目标轮 / 185 条序列**（最终数以 `cohort.jsonl` 冻结为准）。
- 四条件使用同一冻结样本；所有已答错的历史保留（模型历史答错不是排除理由）。

## 4. U/H 严格定义（database 域）

以 turn-t 参考 SQL（GT，model-independent）解析出的**谓词原子集 + 查询结构事实**为 E_t（当前完整可验证操作状态）：

- **U（update-result facts）**：turn-t 事件建立/改变/恢复/删除的事实——原子版本时间线在 t 有 introduced/dropped/reactivated 事件；或结构事实（SELECT 投影 / ORDER BY 及方向 / GROUP BY / LIMIT）在 t 发生变化。删除在 U 中表达为"该条件已不再生效"，不写入 H，不追加 benchmark 未定义的默认值。
- **H（inherited active facts）**：t 时仍生效、最后触碰轮 < t 的原子与结构事实。显式重新指定同一个值（指令含 set/change 且新值等于旧值）按规则归 U——由 SQL 事件缺失 + 指令解析（`update_lang` 有限子句语言）联合判定；"keep/其他条件保持"类措辞**不**移动归属（仍为 H）。
- **公共背景**（不构成卡片事实）：SQL schema、表/列说明、join 等静态 opaque 条件（实测 0 条 predx 原子有任何 ≥2 轮事件）、当前请求句本身。四条件共享的原始历史保留全部这些信息。
- branch（OR）拓扑：`branches` 结构在 t 变化时，U 增加一条拓扑事实（"满足任一组即可/必须同时满足"）；继承时为 H 拓扑事实。
- 不把 reference SQL、最终答案、推导步骤放入卡片；卡片只含约束事实。

同一事实在 B/C/D 中的自然语言表达**逐字一致**（D 为二者原封不动并集，固定顺序 U 先 H 后）；B/C 卡片不声称所列即全部条件；D 语义上覆盖完整 E_t。所有条件保留原 incremental prompt，B/C/D 追加同一中性标题 `Additional current-task facts:`；A 不加空卡。不标注关键条件、不要求先重建状态、不因长度做填充配平（记录 U/H 字符数与逐请求 prompt_tokens）。

## 5. 生成配置（沿用 §3.3 as-run / 与 5.5 相同）

| 参数 | 值 |
|---|---|
| model (API id) | `qwen3-8b`（唯一模型；不新增 judge） |
| temperature | 0.0 |
| max_tokens | 4096 |
| stream | False |
| stop_after | None |
| thinking | 服务端默认（不发送 `chat_template_kwargs`；§3.3 as-run 4887/4887 含 `<think>`） |
| top_p / seed | 不发送（temperature=0 贪心） |
| system prompt | `run_evaluation.FH_SYSTEM_PROMPT`（字节一致） |
| 历史 | FH run 1 日志 `raw_response` 逐字原文（保留 `<think>`，不重建、不剥离）；用户轮 = 当前数据集 incremental 提示 |
| 重试 | 仅传输/服务故障；指数退避 [2,4,8,16,30]s，最多 5 次；答错/空内容/格式失败/截断不重试 |

- 四条件统一以上全部参数；**所有 A 对照本次重新生成**，不复用旧 FH 回答；不复用 §3.3 replacement-state 注入当 D。
- 每目标轮 4 次生成；计划 **488 × 4 = 1,952 次**（另 smoke 8 目标轮 × 4 = 32 次，配置一致则计入正式）。
- **共享并发约束**：本实验与 5.5 合计在途生成 ≤ 8。启动前核查 5.5 进程（启动时点核验：5.5 smoke 于 11:01 崩溃退出、done_total=0、无存活进程、无文件锁）。本实验 `client_max_workers=6`（< 8，留余量）；运行期每 30 s 轮询 5.5 进程，一旦出现立即暂停新提交（在途请求自然排空），恢复后继续；检测事件写入 `progress.json`。若 5.5 长期占用则等待或顺序运行，不改其并发、不终止它。
- SQLite checkpoint：唯一键 `(experiment_id, model_id, sequence_id, target_turn, condition)`，关联 config/prefix/卡片哈希；断点续跑核对哈希，已完成结果不重复提交。保存完整请求/响应、finish_reason、usage、延迟、重试错误、评分。API 持续失败标 incomplete，不计模型错误。
- `progress.json` 每 ~60 s 更新：材料覆盖、完成/待完成、各条件进度、5.5 共存检测、吞吐、ETA。持续监督到生成+评分+分析全部完成。

## 6. 评分

- 评分上下文由 **oracle 轮**编译（`run_evaluation.compile_scoring_contexts`，与 §3.3 全量及 5.5 完全一致的口径）；database = `sqlite-execution-v2` 确定性执行评分，代码/SQL 不在宿主直接跑，无 LLM judge。
- `score_response` + `truncate_at_final`；四条件同一 (seq,turn) 共用同一 scoring context。
- 已答错/空内容/格式失败/截断计入正常错误并如实报告 per-condition 失败计数，不静默丢弃。

## 7. 统计（预注册）

- 主样本：四条件均完成的 (seq, target) 交集。0/1 正确性，效应以百分点计。
- **唯一主要对比：C−B**（历史条件相对本轮更新结果的收益差）。正值表示补充继承条件比补充更新结果更有效（限于本次卡片定义与样本）；不得解读为两种错误的真实占比。
- 预定辅助对比：B−A、C−A、D−A（干预有效性检查）、交互项 D−B−C+A；另报 D−B、D−C 点估计。不做等效性声明。
- 聚合：序列内对合格目标轮等权平均 → database 域内序列等权（主数字）。报告序列数、目标轮数、U/H 字符数分布。
- Bootstrap：固定种子 **20260918**，以完整序列为簇、域内有放回重抽 5,000 次；抽中 k 次贡献 k 次（禁止去重）；四条件与全部对比用同一组抽样；百分位 95% CI；不计算 p 值。CI 条件于本次 run，不涵盖重生成随机性。
- 主图一张：左面板 A/B/C/D 准确率；右面板 B−A、C−A、D−A、C−B 效应与 95% CI。交互项进小表/正文。图注写明局部独立干预、目标轮、单领域范围、样本数、聚合方式。
- 解释边界：D−A 无改善时检查材料与 §3.3 差异并如实报告，不解读为"状态不重要"；不因区间宽或 C−B 近零而搜索新窗口/领域/模型；信息量/长度/领域结构可能影响 C−B，不做长度受控的机制声明。

## 8. math/code 覆盖审计（仅交付，不入主分析）

`coverage_audit.md`：记录两领域目标轮在 fail-closed 规则下的分类计数（replay gap 轮数分布、gap 类型、U/H 非空计数）、不可分区原因（更新指令语言覆盖不足）、以及若未来扩展所需的解析器注册要求。不含任何模型响应。

## 9. 验证与交付

验证（全部通过才进入统计）：
1. 四条件每目标轮：历史消息哈希一致、incremental prompt 逐字一致、请求唯一差异 = 追加块；
2. U∩H=∅（按事实 id）、U∪H 与 E_t 原子/结构集一致（D 完整性自动核验）；
3. 同一事实跨卡片逐字一致（哈希）；目标轮互相独立（响应不进入其他目标轮前缀）；
4. reference answer / 最终 SQL 未进入任何请求（泄漏扫描：reference 全文与 SQL 主结构不出现于请求材料）；
5. bootstrap 重复计权：固定抽样 [A,A,B] ≡ (2A+B)/3；domain 内配对差值复算；
6. 断点续跑哈希一致、无重复提交。

正式生成前质量关卡：按操作类型抽查 ≥24 个目标轮（覆盖普通覆盖、保留条件、可用部分回滚、删除、结构变化）做 **agent 语义核查**（直接对照原始用户链与 oracle 逐条核对事实归属与 D 覆盖；明确标注为 AI 辅助核查，不声称独立人工双盲审计）→ `material_audit.jsonl`。发现系统性问题：修复同类材料、更新版本、全部重查，再开始正式运行；禁止一边大规模调用一边改分区规则。若只能产出来源不明或不完整的卡片：停止推理并交付可行性结论。

交付目录 `analysis/partial_state_injection/qwen3-8b/`：`analysis_plan.md`（本文件）、`cohort.jsonl`、`exclusions.csv`、`manifest.json`、`materials.jsonl`、`material_audit.jsonl`、`coverage_audit.md`、运行/恢复/评分/分析/绘图脚本、`README.md`、`CHANGELOG.md`、`checkpoint.sqlite3`、`responses_*.jsonl`、`progress.json`、`paired_scores.csv`、`summary.json`、主图 `figure5_4.pdf/.png`、中文 `report.md`、英文 `paper_text.md`（标题 *Which State Information Matters?*，约 150–220 词结果段、图注、方法说明；只写实测数字，准确限定 database 域与可分区子集）。

完成标准：冻结的全部合格目标轮四条件完成生成与评分；统计验证通过；图表与文字数字一致。最终回复明确：是否完成全量合格样本、实际覆盖领域与数量、主要对比 C−B、完整状态 D−A、可用的 §5.4 文件路径。
