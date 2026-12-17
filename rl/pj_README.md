# Rubric Harness RL 实验落地与维护说明（PJLab 环境）

本文档记录 `/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/project/rubric_harness/rl` 目录在当前 PJLab 共享存储与 8× H200 GPU Worker 环境下的**文件组织结构**、**实验运行现状**以及**断点接续（Checkpoint 滚动清理与进度跟踪）的 Bug 修复说明**。

> 上游通用的六组实验设计与基础启动说明请参见同目录下的 `README.md`；下游基准评测说明请参见 `eval/README.md`。

---

## Agentic Origin Science 八卡提速配置

`./run_agentic.sh science` 默认启用 `FAST_MODE=1`，适合单台独占的 **8× H200（每卡约 140 GB）**、可分配 64 个 CPU 的 worker。训练使用 Qwen3-4B，两个 Qwen3.8-27B Judge 和训练共用八张卡。适用于单次实验希望缩短总用时、判分占时较长的场景。单独调用 `serve_rar_judge.sh` 仍只启动一个通用 Judge。

### 启动和查看进度

在 GPU worker 上进入 `rl/`。默认使用全部八卡，若调度器设置了 `CUDA_VISIBLE_DEVICES`，按其中的顺序各取四卡。确保本机 8000、8001 两个端口空闲。使用内置双 Judge 时不要提前启动服务。

```bash
cd /mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/project/rubric_harness/rl
export PYTHON_BIN=/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/miniconda3/envs/ssttyy/bin/python
unset FAST_MODE RAR_JUDGE_BASE_URL

# 仅预览本次启动参数，不加载模型，不创建实验目录
./run_agentic.sh science --dry-run

# 正式训练 300 步。前台和下面的后台启动方式二选一
./run_agentic.sh science
```

通过 SSH 启动长任务时，可以用下面的后台命令。启动输出会列出日志目录、检查点目录、Judge 地址和 W&B 运行 ID。

```bash
launch_log="logs/launch_science_$(date +%Y%m%d_%H%M%S).log"
nohup ./run_agentic.sh science >"$launch_log" 2>&1 </dev/null &
echo "launcher PID $!"
tail -f "$launch_log"  # 确认启动信息后用 Ctrl+C 退出查看
```

启动器检查两个服务的 `/v1/models`，确认模型就绪后启动 VERL 和 `logs/check_progress.py`。训练结束或向启动器发送 `SIGTERM` 时会清理本次启动的子进程。无需再运行文末的手动监控模板。

* 每次启动创建 `logs/agentic_origin_science_fast_<北京时间戳>/`。在该目录查看 `judge0.log`、`judge1.log`、`train.log`、`monitor.log`、`progress.txt` 和 `progress.json`。首次编译期间先看 Judge 日志，开训后在日志目录内用 `tail -f train.log` 跟踪。
* 判分文件使用 `outputs/agentic_origin_science_fast_<北京时间戳>_` 前缀，后缀为 `reward_log.jsonl`、`model_log.json`、`reward_time.txt` 和出错时的 `error.txt`。W&B 默认离线写入 `outputs/wandb/wandb/offline-run-*/`，每次启动独立记录。旧实验的 W&B 归档文件保持不变。
* 项目和实验名仍为 `agentic_origin / rar_science`。新检查点放在 `checkpoints/agentic_origin/rar_science_fast/`，与已完成的 `rar_science/` 分开。每 25 步保存并验证一次，默认 300 步保留 12 份模型，只保留最新完整检查点的优化器。

### 续训和新实验

中断后使用相同命令和检查点目录，`trainer.resume_mode=auto` 从已有完整检查点接续。首次保存前中断会从头开始。已有进度达到目标步数或最新优化器已被清理时，启动器会退出。新实验请换目录，避免多个任务同时写同一个目录。Hydra 参数放在数据集名之后，命令行覆盖优先。

```bash
# 独立短测，后续正式实验另用一个目录
./run_agentic.sh science trainer.total_training_steps=3 \
  trainer.default_local_dir="$PWD/checkpoints/agentic_origin/science_pilot_01"

# 新的 300 步实验，若中断，原样重跑此命令即可续训
./run_agentic.sh science trainer.default_local_dir="$PWD/checkpoints/agentic_origin/science_run_02"
```

### 如何选配置

| 项目 | Science 默认提速 | 原四卡训练配置 |
| --- | --- | --- |
| 训练与 rollout | 8 卡、TP4 × DP2、64 CPU | 4 卡、TP4、32 CPU |
| 每卡 PPO、rollout 和 ref 的 micro batch | 4 | 1 |
| Rollout 显存比例 / 最大序列数 | 0.35 / 128 | 0.8 / 32 |
| Judge | 两个 TP4，每个显存比例 0.38、最大序列数 96、MTP 预测 2 个 token | 手动单独启动，通用默认 0.9 / 32，关闭 MTP |
| Reward workers / 每个进程请求并发上限 | 16 / 32 | 8 / 8（单 Judge） |
| 错峰判分 | 单个进程空闲满 50 秒后，新一批请求共享最长 18 秒的等待窗口 | 无等待 |

错峰减少 rollout 和 Judge 同时抢占 GPU 的时间，每个请求只等到本批次的共同截止时间。等待计入 `timing_s/gen`，不计入单次 `reward_time.txt`。全局每步仍是 32 题 × 8 条回答，PPO mini batch 仍为 8 题，保留 TP4、CPU AdamW offload、学习率、判据和权重规则。Judge 保持原推理强度、温度 0、8192 token 上限及最多两次重试。

* **追求吞吐**时优先使用默认值。历史 Science 任务从训练会话启动到 300 步完成约 17 小时 59 分钟。前 3 步的同题对照为 427.9 → 206.1 秒/步，基线已有双 Judge 和八卡混部。不同数据的生成长度和判分耗时会变，不能直接外推为固定加速倍数。
* **做严格对照、卡数或显存不足**时，用 `FAST_MODE=0` 回到原来的四卡训练入口，按文末分卡模板自行启动 Judge 和进度监控，并给新实验指定空的检查点目录。并发、微批量与 MTP 可能改变采样或判分。历史回放中，普通解码与 MTP 在 243 条共同可解析回答里有 33 条分数不同，未做最终模型精度的等价性验证。
* **Judge 已在其他 GPU 上运行**时，设置 `RAR_JUDGE_BASE_URL` 复用已有服务，并将 `RAR_JUDGE_DEFER_SECONDS=0` 取消错峰。外部服务需提供同名模型，启动器只检查就绪状态，不会管理其进程或更改解码配置。
* **其他数据集**中，`medicine` 默认仍为四卡训练，可用 `FAST_MODE=1` 试用同一套提速配置，建议先短测显存和判分失败率。Baseline 和 Shipped 的入口保持原样。

```bash
# 以下仅预览不同用法，去掉 --dry-run 后才实际启动
FAST_MODE=0 ./run_agentic.sh science --dry-run
FAST_MODE=1 ./run_agentic.sh medicine --dry-run
RAR_JUDGE_MTP_TOKENS=0 ./run_agentic.sh science --dry-run
RAR_JUDGE_PORT=8200 ./run_agentic.sh science --dry-run  # 使用 8200、8201
RAR_JUDGE_BASE_URL='http://judge-a:8000/v1,http://judge-b:8000/v1' \
  RAR_JUDGE_DEFER_SECONDS=0 ./run_agentic.sh science --dry-run
```

---

## 一、运行环境与 `rl/` 目录文件组织

### 1. 基础环境与只读模型权重路径
* **Conda 环境**：`/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/miniconda3/envs/ssttyy`
  * 核心版本：`Python 3.12`、`torch 2.11.0+cu130`、`vllm 0.24.0`、`verl 0.9.1`、`megatron-core 0.19.2`、`megatron-bridge 0.6.2`、`mbridge 0.15.1`、`flash-attn 2.8.3`、`transformer-engine 2.19.0`。
  * 环境激活脚本已内置 CUDA/cuDNN 动态库路径处理，各启动脚本也支持直接通过 `PYTHON_BIN=/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/miniconda3/envs/ssttyy/bin/python` 非交互式调用。
* **公共只读模型快照（禁止写入修改）**：
  * **Judge / Rubric 模型（`Qwen/Qwen3.8-27B`）**：`/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`（配置于 `serve_rar_judge.sh`）
  * **Policy 基座模型（`run_shipped.sh` / `run_baseline.sh` / `run_agentic.sh`，`Qwen/Qwen3-4B`）**：`/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/531c80e289d6cff3a7cd8c0db8110231d23a6f7a`
* **分卡模式硬件分配**（适用于 Shipped、Baseline 和 `FAST_MODE=0`，Science 默认混部见文首）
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
│   ├── agentic_reward.py            # Agentic Rubric 判分钩子，支持按批次错峰
│   ├── agentic_fast.py              # 双 Judge 同卡启动、就绪检查、训练与监控进程管理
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
| Agentic - Science / Medicine | 历史 `contrast4_zw_cz` 实验 | `RaR-*` | 均已完成 300 步 | 产物在 `checkpoints/agentic/` |
| Agentic Origin - Medicine | `./run_agentic.sh medicine` | `RaR-Medicine` | 已完成 300 步 | 默认使用分卡模式，历史产物在 `checkpoints/agentic_origin/rar_medicine/` |
| Agentic Origin - Science | `./run_agentic.sh science` | `RaR-Science` | 已完成 300 步 | 使用 `rar_science_agentic-tools_glm53.jsonl`。历史产物在 `rar_science/`，新任务默认在 `rar_science_fast/` |
| Agentic Contrast5 - Science | `RAR_AGENTIC_RUBRIC=contrast5 ./run_agentic.sh science` | `RaR-Science` | 已完成 300 步 | `worker-pjdsw` 单机八卡，保留 `checkpoints/agentic_contrast5/rar_science_fast/` 下的 12 份模型 |

### Agentic Contrast5 Science 单机八卡运行记录（2026-12-16）

* 00:23 在 `worker-pjdsw` 启动 `agentic_contrast5 / rar_science`。使用文首 Science 提速配置和 `paper_explicit` 权重。选择 `RAR_AGENTIC_RUBRIC=contrast5` 后，Science 判分读取 `data/rubrics/rar_science_agentic-tools-contrast5_zw_cz.jsonl`，11,900 条训练题和 500 条验证题均已核对。省略该变量仍使用原版 GLM53。
* 本次日志目录为 `logs/agentic_contrast5_science_fast_20261216_002342/`，含 `train.log`、`judge{0,1}.log`、`monitor.log`、`progress.txt`、`progress.json` 和输入校验记录 `input.sha256`。判分文件前缀为 `outputs/agentic_contrast5_science_fast_20261216_002342_`。
* 生效配置在 `outputs/2026-12-15/16-34-57/.hydra/`。与 12 月 13 日 21:44 的 Origin 运行相比，Hydra 配置仅奖励入口、项目名和检查点目录不同。00:45 完成首步，耗时 218.7 秒，训练奖励均值 0.6029。首步 32 题共 256 条判分记录的 Rubric 全部匹配 Contrast5。2 条在三次尝试中均达到 8192 token 上限，按原规则记零。
* 19:23 完成第 300 步，验证奖励均值为 0.626089。每 25 步保存并验证一次，12 份模型均已核验。训练完成后已删除最后一份 `global_step_300/actor/optimizer/`，释放约 45 GiB。现有检查点可供推理和评测，无法恢复本次 Adam 的状态。
* 离线 W&B 原始记录在 `outputs/wandb/wandb/offline-run-20261215_164120-d6d6e900/`，归档为 `outputs/agentic-contrast5-science-wandb.tar.gz`。退出清理期间 W&B 和 DataLoader 报错，训练与 W&B 退出码均为 0。已核对 W&B 记录校验码、连续 300 步历史和归档内容。
* 运行 `bash upload_agentic_contrast5_science_hf.sh` 会新建公开模型仓库 [moonSea/qwen3-4b-rar-agentic-contrast5-science](https://huggingface.co/moonSea/qwen3-4b-rar-agentic-contrast5-science)。最终模型放在根目录，其他 11 份放在 `checkpoints/step-<步数>/`，W&B 包放在 `wandb/`。同仓库的 `logs/agentic_contrast5_science_fast_20261216_002342_reward_log.jsonl` 对应本地 `outputs/` 的同名文件，共 82,788 行，含 2,403 条判分错误记录。用 `--prepare-only` 离线校验，`--resume` 续传，`--verify-only` 核对远端文件。

### Agentic Origin Science 单机八卡运行记录（2026-12-13）

#### 21:44 错峰训练

* 前 3 步与首轮的 96 道题全部匹配，平均每步从 427.9 秒缩短至 206.1 秒。按原规则判分失败记零的回答由 13/768 增至 20/768，均连续三次触及长度上限。见 [回放与训练对照](logs/agentic_origin_science_opt_20261213_2122/benchmark.md)。首轮与错峰运行分别采样，短测不能确定最终模型的精度变化。
* 沿用 21:36 会话的 MTP、并发与微批量配置。每个评分进程空闲 50 秒后，新一批请求共用最长 18 秒等待窗口，减少策略生成与 Judge 在同一组 GPU 上的竞争。每个进程的 `RAR_JUDGE_MAX_CONCURRENT` 调为 32。会话内的 `defer_judge.py` 只控制派发时间，实际调用原 `src/agentic_reward.py`。等待时间计入训练的 `timing_s/gen`，单条 `reward_time.txt` 从调用原评分函数时开始计时。
* 启动记录在 `logs/agentic_origin_science_opt_20261213_2122/start_deferred.sh`，运行目录为 `logs/agentic_origin_science_20261213_214416/`，生效配置在 `outputs/2026-12-13/13-44-23/.hydra/`。训练日志为 `logs/train_agentic_origin_science_20261213_214416.log`，本次打分文件使用前缀 `outputs/agentic_origin_science_fast_20261213_214416_`。
* 2026-12-14 15:42 完成第 300 步，验证奖励均值 0.5541。`checkpoints/agentic_origin/rar_science/` 保留 12 个模型，训练结束后已清理最后一步的优化器。离线记录为 `outputs/wandb/wandb/offline-run-20261213_134659-b9a8a1d9/`，历史归档为 `outputs/agentic-origin-science-wandb.tar.gz`。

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

### 3. 分卡模式的手动启动与断点续训模板

以下示例适用于 Shipped、Baseline 或 `FAST_MODE=0` 的 Agentic 任务。Agentic 分卡训练需要在训练子进程中导出 `FAST_MODE=0`，替换为 `run_agentic.sh`、相应数据集及独立的检查点和日志路径。若设置 `RAR_AGENTIC_LOG_PREFIX`，给监控器加上对应的 `--reward-log`。需要只保留最新优化器时传入 `--max-optim-to-keep 1`。Science 默认提速模式请直接使用文首命令。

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
