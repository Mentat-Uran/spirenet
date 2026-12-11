# 铁甲战士训练记录

## 目标与评测

- 《杀戮尖塔 2》v0.114.0，单人铁甲战士，约 417.7 万参数，从随机初始化用纯 PPO 训练。
- 普通难度由 A0 起步，当前难度首胜升一级；普通 A10 首胜后转恐惧模式。自动升阶尚未接入当前试训。
- 目标：恐惧模式独立评测胜率超过 90%。评测只使用 EMA 权重、公开信息及单次网络前向贪心决策，不用求解器、搜索教师、蒸馏或回退。
- 上游代码：192d5c650e8156481db515c67fc5fa182e6c7a13。

## 进展

| 中国时间 | 阶段 | PPO 更新 | 训练样本 | 训练胜局/完局 | 平均楼层 | 采样步/秒 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2026-12-08 00:54 | A0 试训中 | 140 | 149,992 | 0/1,701 | 9.67 | 193（最近窗口） |

宿主观测自检 21/21、驱动自检 41/41。当前汇总无记录到故障局。表中为训练内统计，不是独立评测成绩。30 分钟试训、存档续训、64 局固定种子 A0 基准和单卡吞吐对照尚待完成。

## 2026-12-08 01:01 · A0 试训复核（北京时间）

**结论：本机训练正常，暂未首胜，但同口径的楼层和首领通过率都在上升。** 此处是未跑满 30 分钟的中间快照，不是正式评测。

### 配置与已验证事项

- 单人铁甲战士，固定普通 A0，4,177,354 个参数，随机初始化；单卡 CUDA，当前 6 局并行。PPO 每批更新 1 遍，小批次 512、微批次 128。
- 宿主自检：观测 21/21、驱动 41/41；随机策略已在真实游戏逻辑中完整结算一局，正常落败于第 11 层。奖励计算单测 32/32。
- 已验证 CUDA 矩阵运算，隐藏信息标志关闭。无 ExIt、搜索教师、蒸馏或局中回退；模型自行选择出牌、喝药、抓牌、路线、商店和营火动作。

### 学习进展

| 训练窗口 | 胜局/完局 | 平均到达楼层 | 最远楼层 | 至少打过一个首领 |
| --- | ---: | ---: | ---: | ---: |
| 最早 400 局 | 0/400 | 7.69 | 17 | 0/400 |
| 最近 400 局 | 0/400 | 13.45 | 33 | 21/400 |
| 累计 | 0/2,279 | 10.54 | 33 | 35/2,279 |

已记录 202 次 PPO 更新、218,231 条训练样本；故障记录 0 条。两类指标取自独立追加的训练日志，可能相差几个决策。前后窗口都是训练时带探索的对局，不能作为正式胜率；最近 400 局仍没有打过第二个首领。现阶段不把零胜局等同于学习停滞。

### 吞吐和后续验收

- 暖机后采样吞吐中位数约 185 个决策/秒，最近约 171.2 个/秒；整卡显存峰值 2,682 MiB（含桌面），最近约 90 秒的 GPU 利用率中位数 29%。并行数优化尚未执行，不能把这些数据归到新配置。
- 已出现周期性检查点。还要验证正常停止、从检查点恢复后两项计数继续增长，以及退出 SSH 后长期后台训练仍在跑。
- 独立 A0 基准：64 个固定种子，EMA（指数移动平均）权重、贪心选择、每步一次前向；记录胜场、平均楼层和故障，后面用同一批种子复测。结果尚未产生。
- GPU 吞吐对照已排队：同一快照比较 6 局、8 局、8 局且允许两批推理重叠；至少提速 5%，且无故障、温度和显存留有余量，才用快档续训。
- 若后续同难度的平均楼层和首领通过率同时长期走平、且独立评测未见改善，再比较每批样本学 1 遍还是 2 遍。候选配置已通过解析和约束检查，未替换主线。不加人为打法奖励或提示。

## 12 月 8 日 01:25（北京时间）｜试训、续训与 A0 基准

- 30 分钟试训：完成 3,127 局、0 胜，300 次 PPO 更新、324,691 个训练样本、325,977 步游戏决策。没有故障局；主动停机时另有 6 局未完成，不计入完局。
- 暖机后决策吞吐中位 178.17 步/秒，端到端样本约 180 个/秒。整卡显存峰值 2,692 MiB（包括桌面）。
- 正常保存并恢复后，更新从 300 增至 320，样本从 324,691 增至 346,963。
- 独立固定 64 种子、第 320 次更新权重、EMA（指数移动平均）贪心、单次前向、无搜索和回退：A0 胜 0/64，平均到达 19.17 层，故障 0 局。固定种子用于复测，不进入训练。
- 同一检查点短测：6 并行/1 批为 160.77 步/秒，GPU 利用率中位 30%；8 并行/1 批为 180.05 步/秒，27%，峰值 2,699 MiB；8 并行/2 批为 180.37 步/秒，27.5%。三组均无错误。选更简单的 8 并行/1 批，比对照约快 12%，沿原检查点续训。
- 搜索对照单独运行，尚未结算；不参与训练、升阶或无搜索基准。

### 首轮搜索对照与后续升阶

- 同一检查点（第 321 次更新）与同一组 8 个种子，关闭/开启搜索分别为 0/8 与 0/8，平均均为 17.125 层。搜索了 96 个决策点，但没有一次替换原动作，无搜索分支故障。此次只验证流程，不足以判断搜索能否提高胜率。两组共用上游工具内置规则，与正式无搜索基准分开统计。
- 后台已安排每约 6 小时在普通难度做一次 32 对独立评测，不写入训练、不计首胜。
- 首胜升阶监控已启用，判定自测通过；各阶第一次真实、无故障的训练胜局触发存档并沿同一模型、优化器续训。正式 A0 首胜尚未发生。恐惧模式另做了两局宿主和两局模型推理的兼容性测试，均无故障，不是正式胜率评测。

### 12 月 8 日 01:47（北京时间）｜A0 首胜并自动升 A1

- 铁甲战士在第 48 层完成首个无搜索、无回退的 A0 胜局。该局最后使用第 558 次更新的训练权重；停机存档时 A0 共 1 胜 / 5,166 完局，累计 610,858 训练样本、559 次 PPO 更新。
- 首胜触发器完成了正常存档、留存 A0 快照并沿用同一模型及优化器启动 A1。01:53 复查确认仅采样 A1，已完成 415 局、暂 0 胜，其中 3 局打到最终首领；累计 675,936 样本、617 次 PPO 更新，无运行错误。
- 这是训练策略的首胜，不替代固定种子 EMA 贪心独立评测，也不代表 A0 已经稳定通关。

### 12 月 8 日 02:24（北京时间）｜A1、A2、A3 连续解锁

- A1：02:10:16 获得本阶首胜，留存 1 胜 / 1,504 完局快照（785 次 PPO 更新，861,237 样本），自动升 A2。
- A2：02:14:04 获得本阶首胜，留存 1 胜 / 216 完局快照（817 次更新，897,034 样本），自动升 A3。
- A3：02:22:44 获得本阶首胜，留存 1 胜 / 531 完局快照（898 次更新，987,353 样本），自动升 A4。前三场首胜均为第 48 层、无异常退出。
- 02:24 复查确认主训练只采样 A4，已完局 40、暂 0 胜，无运行错误，累计 993,002 样本、903 次更新。以上记录的是训练首胜，不是各阶独立胜率。
- 另按同一种子重打 A0 首胜局：用首胜后存档（第 559 次更新）、EMA 贪心、无搜索无回退，在第 33 层正常战败。原局边训练边采样，重打不是复现原决策，也不纳入独立基准。

### Ordinary A10 training cap

- The live curriculum stops increasing difficulty at ordinary A10. Its first clean win is archived, then training resumes at ordinary A10 from the same checkpoint. No automatic Dread transition. Search stays isolated from training and qualification.
- Matched A4 checkpoint, 70-second trials after warm-up: 8 concurrent games sustained 178.97 decisions/s (180.24 learner samples/s, 2560 MiB peak); 12 sustained 229.03 decisions/s (243.90 learner samples/s, 2584 MiB peak). The live run was resumed at 12 concurrent games from its original checkpoint. These figures measure throughput, not policy strength.

### A4 end-to-end throughput sweep and resume

- At a fixed 12 concurrent games, tested batching and inference overlap from the same frozen checkpoint: 215.86 to 401.01 decisions/s; 221.67 to 409.89 learner samples/s; median sample wait per update 4.61 to 2.21 s. The alternative used 0.85 ms batching, minimum group 4, and up to two inference batches in flight.
- Warmed-up 12/16/20/24 concurrent-game sweep: 395.71 / 438.10 / 470.31 / 501.18 decisions/s. Longer retests measured 470.63 for 20 and 498.78 for 24. The best tested setting was 24 with 1.2 ms batching, group size 6, and two batches in flight: 585.84 decisions/s, 596.44 learner samples/s, 2762 MiB peak, 56.08 C peak GPU, and 9.57 s median of reported p90 policy lags. This is the best measured candidate, not an upper bound on the hardware.
- Tests remained isolated. The original checkpoint and optimizer were used for the resumed A4 training; ordinary A10 is still the cap.

### A4 through A6 first wins; A7 underway

After resuming the 24-game configuration, the Ironclad earned a clean, search-free first win at A4 (03:04:13, 1/1695), A5 (03:09:08, 1/949), and A6 (03:16:59, 1/1551), local time on December 8. Each first win was archived and training continued on the next ordinary tier with the same model and optimizer. The recorded counts are from training, not a frozen-policy evaluation.

At 03:22:49, A7 was at 0/1087 completed games with 16 final-boss appearances and a maximum floor of 48; the live learner had processed 1,932,456 samples in 1,744 updates. Latest end-to-end throughput was approximately 610 decisions/s. No training faults were logged.

### A7 and A8 first wins (Dec 8, UTC+8)

- A7: first clean win at 03:23:48, on floor 48. The stage logged 1,284 clean completions including in-flight games finished before promotion.
- A8: first clean win at 03:35:54, on floor 48. The stage logged 2,736 clean completions including in-flight games finished before promotion.
- Promoted to ordinary A9 with the same model and optimizer. Both wins came from the sampled Ironclad policy without search. Ordinary A10 remains the training cap.

### A9 first win and ordinary A10 (Dec 8, UTC+8)

- A9 first clean win: 03:57:19, floor 48, on the 5,950th clean completion. No search.
- Training promoted to ordinary A10 using the same model and optimizer. It will stay on ordinary A10, including after a first win.
- Started the separate fixed 64-seed ordinary A10 baseline with frozen EMA weights and greedy no-search play. This uses CPU and does not change training.

### Ordinary A10 fixed-panel baseline, v3215

Ironclad, frozen EMA, greedy single-pass decisions, no search. Fixed independent 64-seed panel: **0/64 wins**, **18.40625 mean floor**, **0 faulted games**. The same panel will be reused for progress checks; this is a baseline, not a promotion gate.

### A10 PPO epoch ablation

To investigate an early A10 plateau, two isolated arms continued from the same checkpoint and optimizer, on the same setup except for PPO epochs per batch. Each used roughly 200,000 new decision samples, with no search or teacher. Evaluation reused the same fixed 64 A10 seeds with greedy EMA inference; both arms logged zero faults.

| Epochs per batch | New samples | Seconds to 200k | Evaluation wins | Mean floor |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 200,522 | 687.2 | 0/64 | 18.73 |
| 2 | 200,007 | 692.5 | 0/64 | 18.39 |

No clear improvement from two epochs in this short test. Main training stayed on one epoch throughout and did not inherit either arm's weights.

### First paired A10 search check, v13063

Separate from training and the fixed 64-seed benchmark. On 32 paired ordinary A10 seeds, search off and on both yielded 0 wins. Mean floors were 18.125 and 18.781 respectively; mean runtime was 3.12 and 25.64 seconds per game. The search arm searched 522 decisions, made 3 overrides, and logged no search child aborts. Both arms use the search harness's common action rules, including its removal rule; this is not an official pure greedy evaluation. No demonstrated win-rate improvement at this checkpoint, and no search output goes into main training.

### 100,000-game A10 milestone

At 10:54 (Dec 8, UTC+8), ordinary A10 had **0 wins in 103,325 clean training completions**, with 229 games ending in a third-act boss room and a maximum floor of 50. Of the latest 10,000 games, 5,594 ended at an Act 1 boss and 19 reached a third-act boss. Mean floor in this window was 18.16. End-to-end throughput was about 623 decisions/s, with 18.72 million cumulative training samples and 16,917 PPO updates across all difficulties. No host errors were logged. Training remains search-free and capped at ordinary A10.

### Same-size upstream positive control

Ran the upstream v2.0 4.2M Ironclad, v295149, and the locally trained 4.18M Ironclad, v17416, on the same 64 ordinary A10 seeds and the same Legion host. Both used greedy EMA decisions, observation flags 795, and no search. The upstream model used its published selection and free-removal interface settings; the local model used its standard unassisted settings. Results are a host and evaluation sanity check, not a controlled training-recipe comparison.

| Checkpoint | Wins | Mean floor | Cleared the Act 1 boss | Faults |
| --- | ---: | ---: | ---: | ---: |
| Upstream v295149 | 49/64 | 46.69 | 62/64 | 0 |
| Local v17416 | 0/64 | 18.88 | 17/64 | 0 |

The host and panel can record wins from a strong policy at this parameter scale. No upstream weights or decisions entered local training.

<!-- a10-first-win-191859 -->
### 普通 A10 首胜（2026-12-08，北京时间）

单人铁甲战士纯 PPO 本地随机初始化训练链，在普通 A10 的第 **191,859** 个有效对局首次通关：到达第 49 层并击败 4 个 Boss；宿主未中断。对局结束时的策略版本为 29490。此为训练采样首胜，不代表独立种子评测胜率。训练未使用求解器、教师或局中回退；记录与检查点已本地归档，后续继续普通 A10。

<!-- a10-first-win-fixed64-29492 -->
首胜后归档的检查点（v29492）在独立的 64 个固定种子上完成 EMA 贪心、单次前向、无搜索复测：**0/64**，无故障，平均到达第 **20.92** 层，25 局击败第一幕 Boss。与同面板 v21964 的 0/64、平均 19.97 层相比，平均楼层提高，但未观察到可重复通关。

<!-- a10-postwin-fixed64-39857 -->
后续检查点 v39857 同一 64 种子、EMA 贪心单次前向、无搜索复测：**0/64**，无故障，平均 **19.84 层**，16 局通过第一幕 Boss。首胜归档 v29492 同面板为 20.92 层、25 局通过第一幕 Boss。这两个检查点之间未观察到胜率改善，平均楼层及首幕通过数均有回落；继续维持普通 A10 训练。

<!-- a10-second-win-281192 -->
### 普通 A10 第二胜（2026-12-08，北京时间）

第 **281,192** 个有效训练对局取得第二胜，与首胜使用不同的种子。第 49 层击败第 4 个 Boss，宿主无中断；全程 329 次决策、17 场战斗获胜（含 1 个精英与 4 个 Boss），结束时策略版本为 43148。仍是无搜索训练采样结果，不代表独立评测胜率。

<!-- a10-postwin-fixed64-51316 -->
### A10 fixed-seed regression check (2026-12-09, UTC+8)

| EMA checkpoint | Wins | Mean floor | Cleared Act 1 boss | Faults |
| --- | ---: | ---: | ---: | ---: |
| v39857 | 0/64 | 19.84375 | 16/64 | 0 |
| v51316 | 0/64 | 16.28125 | 8/64 | 0 |

Same 64 paired evaluation seeds, solo Ironclad, standard A10, greedy one-pass public observations, no search. The later checkpoint ended at a lower floor on 31 seeds, higher on 6, tied on 27 (mean paired change −3.56 floors). The regression is observable independently of training rollouts; this comparison does not identify its cause. Both checkpoints were preserved and the live run was not interrupted.

<!-- a10-lr-ab-v39857-200k -->
### 普通 A10 学习率隔离对照（2026-12-09，北京时间）

两组从同一 v39857 检查点及优化器状态开始，每组新增约 20 万样本、181 次 PPO 更新；在同一固定 64 种子面板，使用 EMA 贪心、单次前向、公开观测、无搜索评测。

| 基础学习率 | 新增样本 | 胜场 | 平均楼层 | 过第一幕 | 过第二幕 | 故障 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00014 | 201,057 | 0/64 | 19.19 | 16/64 | 1/64 | 0 |
| 0.00007 | 200,814 | 0/64 | 19.61 | 20/64 | 0/64 | 0 |

学习率减半的配对平均差为 +0.42 层（95% 区间约 −0.60 至 +1.44 层），7 个种子更高、3 个更低、54 个持平。相较起点的平均 19.84 层，两组都没有改善。尚无足够证据切换，主训练未中断，继续原学习率。

<!-- a10-draft-trace-v39857-v51316 -->
### 普通 A10 首幕退化逐步复盘（2026-12-09，北京时间）

同一固定 64 个种子、EMA 单次前向贪心、无搜索，逐步日志评测逐种子重现原成绩。第一幕所有卡牌奖励的拿牌次数从 315/442 降至 27/518；只看前五层为 105/142 → 12/175。64 对中 38 对最早在卡牌奖励处分歧，其中 36 对旧模型拿牌、较新的模型跳过。

在 50 对匹配敌人、初始血量、牌组和起手等可见条件的首场战斗中，较新的模型结束血量平均高 0.18。可选择非精英路线时选择精英的次数为 9/104 → 10/104。这些数据把排查重点放在早期选牌，但不能单独证明训练算法的根因；也不能据首场战斗断言以后战斗都没有退化。主训练未改动。

<!-- a10-draft-entropy-ab-v51316-300k -->
### 普通 A10 选牌探索隔离对照（2026-12-09，北京时间）

两组从同一 v51316 权重及优化器状态出发，各新增约 30 万样本，只比较卡牌奖励动作的熵系数 0.03 与 0.09，不强制出牌或拿牌。独立评测使用 EMA、公开观测、贪心单次前向、无搜索，两批种子各 64 个，两组都无胜场、无故障。

| 面板 | 对照/探索组平均楼层 | 对照/探索组过第一幕 | 对照/探索组前五层拿牌 |
| --- | ---: | ---: | ---: |
| 原固定面板 | 17.52 / 15.63 | 12 / 9 | 47/152 / 0/179 |
| 新抽留出面板 | 16.56 / 15.58 | 6 / 4 | 37/159 / 0/179 |

各配对面板中探索组平均差为 −1.89 层和 −0.98 层。本次在两批独立种子上均未改善，不采用；原主训练没有切换。

<!-- a10-recovery-fixed64-v58584 -->
### 普通 A10 原配置自然回升（2026-12-09，北京时间）

未切换训练参数。冻结的主训 v58584 在原固定 64 种子上，平均从 v51316 的 16.28 回到 21.50 层（配对差 +5.22 层，约 95% 区间 +2.80 至 +7.63）。过第一幕从 8/64 回升到 30/64，前五层拿牌从 12/175 回到 93/148。与退化前 v39857 的 19.84 层相比，配对差 +1.66 层（约 95% 区间 −0.79 至 +4.11），尚不能确认超过退化前版本。

新抽留出面板上，v58584 平均 20.64 层，17/64 过第一幕、2/64 过第二幕，前五层拿牌 96/137。两批均为单人铁甲战士、普通 A10、EMA 一次前向贪心、无搜索，均 0/64、无故障。保存 v58584；独立通关率尚未验证改善，退化的算法根因未确认。

<!-- a10-boss-fresh256-v61862 -->
### 普通 A10 分地图与 Boss 评测（v61862，2026-12-09，北京时间）

256 个新种子，铁甲战士，普通 A10，EMA 单次前向贪心，无搜索。0/256 通关，无故障。分母为实际进入相应战斗的对局，不包括路上的死亡。所有逐场胜场已与宿主每局计数对齐。

| 幕 / 地图 | Boss 遭遇 | 胜场/遭遇 |
| --- | --- | ---: |
| 1 / Overgrowth | Ceremonial Beast | 35/49 |
| 1 / Overgrowth | Kin Priest & followers | 14/32 |
| 1 / Overgrowth | Vantom | 6/27 |
| 1 / Underdocks | Lagavulin Matriarch | 17/32 |
| 1 / Underdocks | Soul Fysh | 22/30 |
| 1 / Underdocks | Waterfall Giant | 10/50 |
| 2 | Crusher & Rocket | 0/14 |
| 2 | Knowledge Demon | 6/19 |
| 2 | The Insatiable | 4/20 |
| 3 / 第一只 | Aeonglass | 0/1 |
| 3 / 第一只 | Test Subject | 0/2 |

评测第一幕通过：Overgrowth 55/118，Underdocks 49/138。此前最近万局训练采样为 1,845/5,012 与 1,803/4,988，两种统计不可混为一谈。同一策略不同对阵的通过率差异明显，但牌组、进场状态和样本量不同，不能直接作为游戏平衡结论。主训练未改动。

<!-- a10-throughput-60-20261209 -->
### 2026-12-09：A10 训练吞吐调优

只调整单卡的对局并行数和推理组批。训练仍为单人铁甲战士、常规 A10、公开观测、纯 PPO。短测从各轮同一份冻结存档独立启动，测试权重不混入主训练。

| 对局并行数 | 同轮短测，学习样本/秒 | 正式续训复验 |
| --- | ---: | --- |
| 48 | 1,048 | 1,041 样本/秒 |
| 60 | 1,213 | 1,154 样本/秒，126 次更新，零过期样本 |
| 72 | 1,302 | 1,265 样本/秒，丢弃 256 条过期样本，未采用 |

最终保留 60 路，从主检查点续训。相对原先 24 路约 654 样本/秒，正式复验吞吐提高约 76%；相对 48 路正式复验提高约 11%。60 路复验整卡显存峰值 2,851 MiB、GPU 峰值约 57°C，最低可用内存约 7.7 GiB。以上是短窗口吞吐对比，不代表胜率提高。

<!-- a10-win7-20261211 -->
### 普通 A10 第七次训练通关（2026-12-11 17:06，北京时间）

单人铁甲战士、公开观测、无搜索，原 60 路训练在第 1,375,486 个无故障完局取得第七胜。到达第 49 层，通过四场首领战（含终幕双首领），此局结束权重版本为 v224805。第六至第七胜之间有 426,347 个连续未胜的无故障完局。这是训练采样中的单局通关，未计入独立评测，也不表示胜率已稳定改善。
