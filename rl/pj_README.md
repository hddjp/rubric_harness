# Rubric Harness RL 实验落地与维护说明（PJLab 环境）

本文档记录 `/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/project/rubric_harness/rl` 目录在当前 PJLab 共享存储与 8× H200 GPU Worker 环境下的**文件组织结构**、**实验运行现状**以及**断点接续（Checkpoint 滚动清理与进度跟踪）的 Bug 修复说明**。

> 上游通用的六组实验设计与基础启动说明请参见同目录下的 `README.md`；下游基准评测说明请参见 `eval/README.md`。

---

## 一、运行环境与 `rl/` 目录文件组织

### 1. 基础环境与只读模型权重路径
* **Conda 环境**：`/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/miniconda3/envs/ssttyy`
  * 核心版本：`Python 3.12`、`torch 2.11.0+cu130`、`vllm 0.24.0`、`verl 0.9.1`、`megatron-core 0.19.2`、`megatron-bridge 0.6.2`、`mbridge 0.15.1`、`flash-attn 2.8.3`、`transformer-engine 2.19.0`。
  * 环境激活脚本已内置 CUDA/cuDNN 动态库路径处理，各启动脚本也支持直接通过 `PYTHON_BIN=/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/miniconda3/envs/ssttyy/bin/python` 非交互式调用。
* **公共只读模型快照（禁止写入修改）**：
  * **Judge / Rubric 模型（`Qwen/Qwen3.8-27B`）**：`/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`（配置于 `serve_rar_judge.sh`）
  * **Policy 基座模型（`run_shipped.sh` / `run_baseline.sh` / `run_agentic.sh`，`Qwen/Qwen3-4B`）**：`/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/531c80e289d6cff3a7cd8c0db8110231d23a6f7a`
* **硬件分配约定（单台 8× H200 140GB Worker）**：
  * `GPU 0,1,2,3`（`TP=4`）：运行 `serve_rar_judge.sh`（vLLM OpenAI Server，监听 `127.0.0.1:8000`）。
  * `GPU 4,5,6,7`（`TP=4`）：运行 VERL + Megatron GRPO 训练任务（`RAY_TMPDIR` 必须指向节点本地短路径如 `/tmp/ray_shipped_science`，避免 GPFS 长路径超出 Unix Socket 107 字节上限）。

### 2. 目录树与文件职责说明

```text
rl/
├── AGENTS.md                        # Agent 导航说明（区分 README.md 与 pj_README.md 的职责与操作规范）
├── README.md                        # 项目原始通用实验指南（六组实验矩阵与基础命令说明）
├── pj_README.md                     # 本文档：PJLab 落地目录说明、实验进度记录与断点接续修复文档
├── simple.txt / nb.txt              # Python 常规依赖与需关闭 build isolation 编译的底层依赖清单
├── serve_rar_judge.sh               # 启动 Qwen3.8-27B Judge 服务的脚本（默认 TP=4, 端口 8000）
├── run_shipped.sh                   # 使用数据集自带（shipped）Rubric 的 GRPO 训练脚本（medicine | science）
├── run_baseline.sh                  # 使用单通生成（baseline）Rubric 的 GRPO 训练脚本（medicine | science）
├── run_agentic.sh                   # 使用多智能体（agentic）Rubric 的 GRPO 训练脚本（medicine | science）
│
├── src/                             # VERL 自定义 Reward 钩子与数据预处理代码
│   ├── shipped_reward.py            # Shipped Rubric 判分逻辑（并发请求 Judge + 极性翻转 + 类别加权计分）
│   ├── baseline_reward.py           # Baseline Rubric 判分钩子（复用 shipped_reward 底层 Judge 逻辑）
│   ├── agentic_reward.py            # Agentic Rubric 判分钩子
│   ├── prepare_verl_data.py         # 构建 VERL 训练/验证 Parquet 数据集
│   ├── generate_rar_rubrics.py      # Rubric 生成脚本
│   ├── dedupe_rar_datasets.py       # 数据集去重工具
│   └── download_hf_model.py         # Hugging Face 模型下载辅助脚本
│
├── data/                            # 训练与验证数据集（下载自 HuggingFace: soyorinlove/rubric_harness）
│   ├── raw/                         # 原始数据集文件
│   ├── rubrics/                     # 预生成的各类 Rubric 文件
│   └── verl-newnew/                 # VERL 直接读取的 Parquet 数据
│       ├── RaR-Medicine/            #   ├── train.parquet (15,483 条) / val.parquet (500 条)
│       └── RaR-Science/             #   └── train.parquet (11,900 条) / val.parquet (500 条)
│
├── checkpoints/                     # 训练检查点目录（按 <project_name>/<experiment_name>/ 组织）
│   └── shipped_raw/rar_science/     # run_shipped.sh science 的检查点目录
│       ├── latest_checkpointed_iteration.txt   # 原子记录最新落盘步数（供 resume_mode=auto 读取）
│       └── global_step_<N>/                    # 每 25 步保存一次（单个约 53 GB，滚动保留最新 10 个）
│           ├── data.pt                         # Dataloader 状态（约 7.2 KB）
│           └── actor/
│               ├── ckpt_contents.json          # 检查点落盘完成清单（由 Rank 0 最后写入）
│               ├── transformer_config.json     # Megatron 模型配置
│               ├── model/huggingface/          # 标准 HF safetensors 权重 + tokenizer（7.6 GB，可直接推理/上传）
│               ├── optimizer/dist_ckpt/        # Megatron TP=4 分布式优化器与学习率状态（45 GB，仅续训需要）
│               └── extra/dist_ckpt/            # 各卡 RNG 随机数状态（约 642 KB）
│
├── logs/                            # 带北京时间时间戳的运行日志、实时进度面板与守护脚本
│   ├── ts_pipe.py                   # 标准输入流时间戳管道（为每行日志加上 [YYYY-MM-DD HH:MM:SS]）
│   ├── check_progress.py            # 实时进度/ETA 统计 + 跨续训 Checkpoint 自动滚动清理守护脚本
│   ├── ckpt_gc.log                  # Checkpoint 自动滚动删除审计日志
│   ├── judge_qwen38_27b_*.log       # 各批次 Judge 服务日志（judge_latest.log 软链接指向最新）
│   ├── train_shipped_science_*.log  # 各批次训练与验证日志（train_shipped_science_latest.log 指向最新）
│   ├── shipped_science_progress.txt # 人类可读的实时训练进度、最近 5 步指标、保留检查点与 ETA 面板
│   ├── shipped_science_progress.json# 结构化进度状态文件（供监控与续训步内计数读取）
│   └── *.pid / latest_run_tag.txt   # 当前守护进程 PID（judge / train / progress_monitor）与时间戳批次号
│
├── outputs/                         # 模型推理明细、WandB 离线记录与编译缓存
│   ├── wandb/wandb/                 # WandB 离线运行目录（offline-run-*，支持后续 wandb sync）
│   ├── verl_rar_reward_log.jsonl    # 追加式样本级打分明细（题目、模型回复、rubric、Judge 输出与得分）
│   ├── reward_time.txt              # 单条 Judge 打分耗时记录
│   └── .cache/                      # HF / vLLM / Triton / TorchInductor / FlashInfer 离线缓存目录
│
├── log.json                         # shipped_reward 开启磁盘日志时追加写入的 Judge 原始请求/响应记录
├── eval/                            # 下游评测工具（HealthBench、GPQA-Diamond，详见 eval/README.md）
├── debug/                           # 环境搭建阶段的冒烟测试脚本、小模型与真实模型连通性测试产物
└── test/                            # Judge 输出长度与响应 token 分布分析脚本
```

---

## 二、当前实验运行情况汇总

项目共规划 `{baseline, shipped, agentic} × {medicine, science}` 六组实验：

| 实验组 | 启动命令 | 数据集 | 当前状态 | 备注 |
| :--- | :--- | :--- | :---: | :--- |
| **Shipped - Science** | `./run_shipped.sh science` | `RaR-Science` | **已完成 (`300 / 300`)** | 完整训练、验证记录与最新 10 个检查点已落盘 |
| Shipped - Medicine | `./run_shipped.sh medicine` | `RaR-Medicine` | 待启动 | 数据与脚本已就绪 |
| Baseline - Science / Medicine | `./run_baseline.sh {science\|medicine}` | `RaR-*` | 待启动 | 数据与脚本已就绪 |
| Agentic - Science / Medicine | `./run_agentic.sh {science\|medicine}` | `RaR-*` | 待启动 | 基座为 `Qwen3-4B`，`contrast4_zw_cz` Rubric 数据与脚本已就绪 |
| Agentic Origin - Science | `./run_agentic.sh science` 加下述覆盖项 | `RaR-Science` | 2026-12-13 21:44 错峰训练启动 | `agentic_origin / rar_science` 使用 `rar_science_agentic-tools_glm53.jsonl`，实时步数见 `logs/agentic_origin_science_progress.txt` |

### Agentic Origin Science 单机八卡运行记录（2026-12-13）

#### 21:44 错峰训练

* 前 3 步与首轮的 96 道题全部匹配，平均每步从 427.9 秒缩短至 206.1 秒。按原规则判分失败记零的回答由 13/768 增至 20/768，均连续三次触及长度上限。见 [回放与训练对照](logs/agentic_origin_science_opt_20261213_2122/benchmark.md)。首轮与错峰运行分别采样，短测不能确定最终模型的精度变化。
* 沿用 21:36 会话的 MTP、并发与微批量配置。每个评分进程空闲 50 秒后，新一批请求共用最长 18 秒等待窗口，减少策略生成与 Judge 在同一组 GPU 上的竞争。每个进程的 `RAR_JUDGE_MAX_CONCURRENT` 调为 32。会话内的 `defer_judge.py` 只控制派发时间，实际调用原 `src/agentic_reward.py`。等待时间计入训练的 `timing_s/gen`，单条 `reward_time.txt` 从调用原评分函数时开始计时。
* 启动记录在 `logs/agentic_origin_science_opt_20261213_2122/start_deferred.sh`，运行目录为 `logs/agentic_origin_science_20261213_214416/`，生效配置在 `outputs/2026-12-13/13-44-23/.hydra/`。训练日志为 `logs/train_agentic_origin_science_20261213_214416.log`，本次打分文件使用前缀 `outputs/agentic_origin_science_fast_20261213_214416_`。
* 每 25 步保存和验证，`checkpoints/agentic_origin/rar_science/` 保留 12 个模型及最新完整检查点的优化器。离线记录为 `outputs/wandb/wandb/offline-run-20261213_134659-b9a8a1d9/`，归档进程会在正常结束并确认 300 步连续后生成 `outputs/agentic-origin-science-wandb.tar.gz`。

#### 21:36 即时判分提速测试（已停止）

* 首轮完成 8 步，未到首个检查点。停止后保留日志和 W&B，第二轮从第 1 步重新训练。两组 TP4 Judge 都启用了 MTP，每次预测 2 个 token。推理强度保持默认 `xhigh`，保持原判据、温度、长度上限与重试规则。固定请求的耗时和分数差异见 [回放记录](logs/agentic_origin_science_opt_20261213_2122/benchmark.md)。
* 沿用首轮训练配置，将 `actor_rollout_ref.rollout.max_num_seqs` 提至 128，将 `actor.ppo_micro_batch_size_per_gpu`、`rollout.log_prob_micro_batch_size_per_gpu` 和 `ref.log_prob_micro_batch_size_per_gpu` 均提至 4。全局批量、每次更新的样本数、TP4、DP2 和 CPU AdamW 保持原样。生效配置在 `outputs/2026-12-13/13-36-21/.hydra/`。
* 会话文件在 `logs/agentic_origin_science_20261213_213329/`，训练日志为 `logs/train_agentic_origin_science_20261213_213329.log`。两个 Judge 的日志在 `logs/agentic_origin_science_opt_20261213_2122/judge_{0,1}_mtp2.log`。本次打分文件使用前缀 `outputs/agentic_origin_science_fast_20261213_213329_`，与首轮分开。
* 完成第 1 步后停止，保留离线 W&B 运行 `c923b160` 和首步统计 `timing_first.json`，不计入正式会话。

#### 20:15 首轮会话（已停止）

* 本次在 `worker-4rztr` 的 GPU 0–3 和 4–7 各运行一个 TP4 Judge，监听本机 8000 和 8001 端口。每个 Judge 的显存比例为 0.38，最大并发序列数为 96。训练和 rollout 共用全部 8 卡，保持 TP4、CPU AdamW 和 300 步训练计划。生效配置保存在 `outputs/2026-12-13/12-15-36/.hydra/`。
* 对 `run_agentic.sh science` 传入 `trainer.n_gpus_per_node=8`、`ray_kwargs.ray_init.num_cpus=64`、`reward.num_workers=16`、`actor_rollout_ref.rollout.gpu_memory_utilization=0.35`，并指定 `trainer.default_local_dir` 为 `checkpoints/agentic_origin/rar_science` 的绝对路径。每 25 步保存和验证一次。监控使用 `--max-ckpt-to-keep 12 --max-optim-to-keep 1`，保留全部 12 个模型和最新完整检查点的优化器。
* 日志为 `logs/train_agentic_origin_science_20261213_201321.log` 和 `logs/judge_orig_sci_dp{0,1}_qwen38_27b_20261213_201321.log`。本次会话记录在 `logs/agentic_origin_science_20261213_201321/`。通过 `RAR_AGENTIC_LOG_PREFIX=agentic_origin_science` 将打分明细、原始请求和耗时分别写入 `outputs/agentic_origin_science_{reward_log.jsonl,model_log.json,reward_time.txt}`。
* 首轮 W&B 离线记录保存在 `outputs/wandb/wandb/offline-run-20261213_122317-8dd93353/`，不计入提速会话的 300 步归档。

### 已完成实验详情：`run_shipped.sh science`（`shipped_raw / rar_science`）

* **核心超参**：
  * 基座模型：`Qwen/Qwen3-4B`；Judge 模型：`Qwen/Qwen3.8-27B`（`temperature=0`，`paper_explicit` 类别权重：`Essential=1.0, Pitfall=0.9, Important=0.7, Optional=0.3`）。
  * 算法：Megatron-Core + vLLM Hybrid Engine `GRPO`（`train_batch_size=32`，`rollout.n=8` 即每步 256 条采样轨迹，`max_prompt_length=1024`，`max_response_length=3584`，`lr=1e-6`，`kl_loss_coef=0.01`，`use_kl_in_reward=False`）。
  * 步数与频率：总步数 `300`，每 `25` 步保存一次 Checkpoint 并在验证集上贪婪解码（`do_sample=False, temperature=0, n=1`）评测一次，`max_actor_ckpt_to_keep=10`。
* **两阶段运行记录（含跨节点无缝续训）**：
  1. **第一阶段（`step 1 ~ 150`）**：`2026-12-02 22:59` ~ `2026-12-03 15:19` 在 `worker-tjc4r` 运行，完整落盘 `global_step_150` 及第 150 步验证结果。
     * 日志：`logs/train_shipped_science_20261202_225947.log`
     * WandB：`outputs/wandb/wandb/offline-run-20261202_150215-d624o0bx`
  2. **第二阶段（`step 151 ~ 300`）**：`2026-12-03 15:45` ~ `2026-12-04 08:01` 切换至 `worker-9xhn7`，通过 `resume_mode=auto` 自动从 `global_step_150` 恢复并跑满 300 步正常退出（平均单步耗时约 `354.7 s`）。
     * 日志：`logs/train_shipped_science_20261203_154139.log`（`logs/train_shipped_science_latest.log`）
     * WandB：`outputs/wandb/wandb/offline-run-20261203_075258-mjbqi4wk`
* **全程验证集与当步训练得分（`step 25 ~ 300`）**：

  | Step | 完成时间（UTC+8） | 验证集 `val-core/rar_science/reward/mean@1` | 当步训练 `critic/score/mean` |
  | :---: | :---: | :---: | :---: |
  | 25 | `12-03 01:52` | `0.5897` | `0.5960` |
  | 50 | `12-03 04:30` | `0.6003` | `0.6165` |
  | 75 | `12-03 07:09` | `0.6242` | `0.6413` |
  | 100 | `12-03 09:44` | `0.6256` | `0.7085` |
  | 125 | `12-03 12:29` | `0.6160` | `0.6431` |
  | **150** | `12-03 15:16` | **`0.6274`** | `0.7335` |
  | 175 | `12-03 18:36` | `0.6105` | `0.6116` |
  | 200 | `12-03 21:16` | `0.5985` | `0.6136` |
  | 225 | `12-03 23:59` | `0.6060` | `0.6358` |
  | **250** | `12-04 02:39` | **`0.6203`** | `0.6534` |
  | **275** | `12-04 05:18` | **`0.6203`** | `0.5679` |
  | 300 | `12-04 08:01` | `0.6005` | `0.6103` |

  > **说明**：脚本设置 `data.val_max_samples=500` 会从 `val.parquet`（2,184 题）中随机抽取 500 题作为当次进程的验证子集，因此第一阶段（`step 25~150`）与续训阶段（`step 175~300`）各自对应一个固定的 500 题子集，两段之间存在约 `0.01~0.015` 的子集难度基线偏移；跨模型最终评测建议使用 `eval/` 或全量验证集统一测试。

* **保留的 Checkpoint**：
  `checkpoints/shipped_raw/rar_science/` 下保留了 `global_step_{75,100,125,150,175,200,225,250,275,300}` 共 **10 个**步数的 `actor/model/huggingface/` 权重（已清理不再续训的 `45 GB` 优化器目录，总占用仅 **`76 GB`**，每个 `7.6 GB`）。

---

## 三、断点接续（Resume）机制与 Bug 修复说明

### 1. 排查发现的原有问题

在跨节点换机断点续训（`trainer.resume_mode=auto`）时，排查出以下两处缺陷：

1. **VERL `BaseCheckpointManager` 跨次续训不清理旧检查点（导致磁盘无限增长）**：
   * **根因**：在 `verl/utils/checkpoint/checkpoint_manager.py`（`BaseCheckpointManager.__init__`）中，已保存检查点队列 `self.previous_saved_paths = []` **仅在单次 Python 进程内存中维护**；而 `megatron_checkpoint_manager.py` 的 `load_checkpoint()` 在断点恢复时**不会扫描磁盘上已存在的历史 `global_step_*` 目录**。
   * **后果**：每当更换服务器或重启训练进程，`previous_saved_paths` 都会从空列表重新计数，之前会话留下的所有检查点永远脱离 `max_actor_ckpt_to_keep` 的管控。若中途历经多次抢占/换机，检查点目录将无限堆积直至撑爆共享存储。
   * **次生问题**：即使在单次不中断的运行中，VERL 传入清理函数的路径也是 `global_step_<N>/actor`，删除后仍会在磁盘上残留仅包含 `data.pt` 的空壳 `global_step_<N>/` 目录。
2. **进度监控脚本在断点续训场景下的计数偏差**：
   * **根因**：续训刚启动、首个新 step 尚未跑完前，新日志文件中还没有 `step:<N>` 行，旧版 `check_progress.py` 会将进度误显示为 `0 / 300`；同时旧版用 `verl_rar_reward_log.jsonl` 总行数减去 `completed * 256` 来估算当前步内打分进度，混入了每 25 步的验证集打分行数和中断步的残留行数（例如显示为 `3239/256`）。

### 2. 修复方案（已落地于 `logs/check_progress.py`）

为保持 Conda 环境内第三方包纯净且对多卡分布式写入零竞争风险，修复逻辑全部集中在单进程伴随守护脚本 `logs/check_progress.py` 中：

1. **基于磁盘状态的原子级 Checkpoint 滚动清理（`enforce_ckpt_retention`）**：
   * 守护进程每 `15` 秒巡检一次 `--ckpt-dir`（如 `checkpoints/shipped_raw/rar_science`）：
     1. 先读取 `latest_checkpointed_iteration.txt` 获取 `latest_step`，并校验 `global_step_<latest_step>/actor/ckpt_contents.json` 已落盘（VERL 由 Rank 0 在所有权重与优化器分片写完后才最后写入这两个文件）；
     2. **安全边界**：任何步数 `> latest_step`（可能正在写入中）的目录一律跳过绝不触碰；若发现 `< latest_step` 且缺少 `actor/` 的残留空壳目录则顺带清理；
     3. **双层智能清理**：
        * **整目录上限（`--max-ckpt-to-keep`，默认 `12`）**：对所有 `<= latest_step` 的 `global_step_*` 按步数升序排列，超过上限时自动整目录删除最早的检查点；
        * **优化器状态上限（`--max-optim-to-keep`，默认 `2`）**：在保留的检查点中，仅最新 `2` 个步数保留 `45 GB` 的 `actor/optimizer/` 供 `resume_mode=auto` 断点续训，更早步数自动删除 `actor/optimizer/`、仅保留 `7.6 GB` 的 `actor/model/huggingface/` 供评测（单次 12 步实验总空间从 `636 GB` 降至约 `181 GB`），所有清理记录追加写入 `logs/ckpt_gc.log`。
   * **实测验证**：在 `rar_science` 续训过程中，守护脚本分别于 `2026-12-04 05:12:06`（`step 275` 落盘后）和 `2026-12-04 07:55:17`（`step 300` 落盘后）自动清理了 `global_step_25` 与 `global_step_50`，最终磁盘严格稳定在 10 个检查点（`525 GB`）。
2. **断点续训感知的进度与 ETA 统计（`summarize`）**：
   * 启动时自动从 `latest_checkpointed_iteration.txt` 及日志中的 `setting global step to <N>` 识别续训起点（如 `resumed from step 150`），在首个新训练步完成前也能准确显示当前总进度并沿用稳态单步耗时估算 ETA；
   * 在每次步数推进时记录 `verl_rar_reward_log.jsonl` 的基线行数 `step_base_judged` 并持久化至进度 JSON 中，使步内打分进度始终准确反映当前步的 `0/256 ~ 256/256`，同时在面板中实时展示 `Retained Checkpoints: k / 10 [...]`。

### 3. 后续实验的标准启动与断点续训模板

无论是首次启动还是换机断点续训（只要 `checkpoints/<project>/<exp>/` 下已有检查点，`trainer.resume_mode=auto` 就会自动接续），均建议在目标 8 卡 Worker 上按以下双守护进程方式启动：

```bash
RL_DIR="/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/project/rubric_harness/rl"
PY="/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/miniconda3/envs/ssttyy/bin/python"
RUN_TAG="$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)"
echo "${RUN_TAG}" > "${RL_DIR}/logs/latest_run_tag.txt"

# 1. 在 GPU 0-3 启动 Judge 守护进程（若当前节点已在运行可跳过）
JUDGE_LOG="${RL_DIR}/logs/judge_qwen38_27b_${RUN_TAG}.log"
ln -sf "$(basename "${JUDGE_LOG}")" "${RL_DIR}/logs/judge_latest.log"
nohup setsid bash -c "
  set -o pipefail
  export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0,1,2,3
  export RAR_JUDGE_PORT=8000 RAR_JUDGE_TP=4 RAR_JUDGE_GPU_MEMORY_UTILIZATION=0.90 RAR_JUDGE_MAX_NUM_SEQS=96
  export PYTHON_BIN='${PY}'
  exec 2>&1
  '${RL_DIR}/serve_rar_judge.sh' | '${PY}' '${RL_DIR}/logs/ts_pipe.py' '${JUDGE_LOG}'
" </dev/null >/dev/null 2>&1 &
echo $! > "${RL_DIR}/logs/judge.pid"

# 等待 http://127.0.0.1:8000/v1/models 返回成功后再启动下方训练进程

# 2. 在 GPU 4-7 启动训练进程（以 shipped + medicine 为例，自动支持首次训练或断点续训）
CKPT_DIR="${RL_DIR}/checkpoints/shipped_raw/rar_medicine"
TRAIN_LOG="${RL_DIR}/logs/train_shipped_medicine_${RUN_TAG}.log"
rm -rf /tmp/ray_shipped_medicine && mkdir -p /tmp/ray_shipped_medicine

nohup setsid bash -c "
  set -o pipefail
  export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=4,5,6,7
  export RAR_JUDGE_BASE_URL='http://127.0.0.1:8000/v1'
  export RAY_TMPDIR='/tmp/ray_shipped_medicine'
  export PYTHON_BIN='${PY}'
  exec 2>&1
  '${RL_DIR}/run_shipped.sh' medicine trainer.default_local_dir='${CKPT_DIR}' \
    | '${PY}' '${RL_DIR}/logs/ts_pipe.py' '${TRAIN_LOG}'
" </dev/null >/dev/null 2>&1 &
TRAIN_PID=$!
echo "${TRAIN_PID}" > "${RL_DIR}/logs/train_shipped_medicine.pid"

# 3. 启动伴随进度监控与双层 Checkpoint/Optimizer 自动滚动清理守护（随 TRAIN_PID 结束自动退出）
nohup setsid "${PY}" "${RL_DIR}/logs/check_progress.py" \
  --train-log "${TRAIN_LOG}" \
  --out-prefix "${RL_DIR}/logs/shipped_medicine_progress" \
  --ckpt-dir "${CKPT_DIR}" \
  --max-ckpt-to-keep 12 \
  --max-optim-to-keep 2 \
  --watch-interval 15 \
  --watch-pid "${TRAIN_PID}" \
  </dev/null >/dev/null 2>&1 &
echo $! > "${RL_DIR}/logs/progress_monitor.pid"
```
