# 单机八卡 H200 跑 300 步的配置核查

依据为 2026 年 12 月 12 日启动的 `agentic_origin / rar_medicine`。本报告分析已有日志和 checkpoint，未在单机上实测混部。其他数据集、Rubric 和回答长度会影响耗时。

**建议先保留 CPU AdamW、BF16 梯度和原始 Judge 解码。** 若以仓库默认的 4 卡训练为对照，优先用 4 卡训练加 4 卡 Judge。若以最近 8 卡训练、两组 Judge 的实验为对照，单机八卡混部更接近这次训练的并行配置。两种对照的区别会影响样本怎样分到各个 rank 和每次更新。

## 300 步实际用了多久

[训练日志](/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/project/rubric_harness/rl/logs/train_agentic_origin_medicine_20261212_194820.log) 从 12 月 12 日 20:00:13 到 12 月 13 日 18:29:51，共 **22 小时 29 分 38 秒**。不含训练日志开始前 Judge 的启动。依据 [Hydra 最终覆盖项](/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/project/rubric_harness/rl/outputs/2026-12-12/12-00-13/.hydra/overrides.yaml#L75) 和两个服务的启动日志，训练用了 8 卡，Judge 有两个 TP4 实例。按给出的双机分配，这次共用了 16 卡。

| 阶段 | 次数 | 每次平均秒数 | 合计小时 |
| --- | ---: | ---: | ---: |
| 等待策略生成及外部 Judge 判分等工作完成 | 300 | 201.49 | 16.79 |
| 重算旧策略 log prob | 300 | 11.89 | 0.99 |
| 参考模型计算 | 300 | 12.27 | 1.02 |
| Actor 更新，含前后向和优化器 | 300 | 29.02 | 2.42 |
| 同步权重 | 300 | 1.87 | 0.16 |
| 保存 checkpoint | 12 | 11.56 | 0.04 |
| **训练步总计，含以上各项及其他开销** | **300** | **257.25** | **21.44** |
| 验证 | 12 | 277.34 | 0.92 |
| 初始化及计时区间外的开销 | | | 0.13 |

训练步中位数为 276.51 秒，P95 为 297.46 秒。VERL 的 [训练循环](/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/miniconda3/envs/ssttyy/lib/python3.12/site-packages/verl/trainer/ppo/v1/trainer_base.py#L473) 在结束 step 计时后才启动 testing 计时。[进度监控](/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/project/rubric_harness/rl/logs/check_progress.py#L218) 跳过首步并再次扣除验证时间，得出的 246.27 秒偏低。这里直接汇总了 300 条原始记录。

若初始化和验证耗时与此轮相同，要在 22 小时内跑完，300 步均值须低于约 251 秒。要在 20 小时内跑完，须低于约 227 秒。八卡混部会改变各阶段耗时，这两个数仅用于判断目标能否达到。

## 哪些请求拖慢了训练

生成和判分占训练步用时的 **78.3%**。12 月 12 日 20:08:11 左右，[策略服务](/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/project/rubric_harness/rl/logs/train_agentic_origin_medicine_20261212_194820.log#L1199) 有 32 条请求正在生成，[Judge 0](/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/project/rubric_harness/rl/logs/judge_orig_dp0_qwen38_27b_20261212_194820.log#L156) 在 20:08:09 已有 77 条请求在跑。把它们放在相同 GPU 上会产生资源竞争。vLLM 的 [显存比例参数](https://docs.vllm.ai/en/latest/configuration/engine_args/#--gpu-memory-utilization-device-memory-utilization) 仅控制单实例的显存预算。

| Judge 统计 | 训练 | 验证 | 总计 |
| --- | ---: | ---: | ---: |
| 待打分回复 | 76,800 | 6,000 | 82,800 |
| 实际请求，含重试 | 78,727 | 6,133 | 84,860 |
| 至少重试一次的回复 | 1,523 | 101 | 1,624 |
| 重试中出现不同返回文本的回复 | 1,514 | 100 | 1,614 |
| 因长度上限结束的请求 | 2,200 | 164 | 2,364 |
| 重试耗尽且按 0 分处理的回复 | 198 | 18 | 216 |

有 1,408 组请求在首次解析失败后通过重试得到可解析结果，其中 1,116 组首次以 `length` 结束，第二次以 `stop` 结束并成功解析。重试样本专门来自失败案例，不能用它的文本差异比例估算所有样本的分歧率。文本不同也不一定对应不同分数。直接减少重试、压缩 Judge 输出上限或改变思考方式均可能改变实际奖励。

有最终判分错误的 131 个训练步，生成与判分平均耗时 232.10 秒。其余 169 步平均为 177.77 秒。每步最慢的奖励请求与该步生成和判分耗时的 Pearson 相关系数为 0.974。这里包括等待和重试时间，两者的相关性不能直接换算成优化收益。

## 三项改动的精度影响

1. **并行度和同卡混部**。训练的 TP 固定为 4，PP 和 CP 均为 1。用 4 卡时 DP 为 1，用 8 卡时 DP 为 2。全局每步 256 条，PPO 每次更新 64 条，两个 DP 副本各处理 32 条。[VERL 根据 DP 和序列长度重排样本](/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/miniconda3/envs/ssttyy/lib/python3.12/site-packages/verl/trainer/ppo/v1/trainer_base.py#L1608)。归约顺序、单次更新所含样本、策略采样和在线判分都可能变化。相对双机 8 卡训练，混部可以保留 DP2。相对仓库默认 4 卡训练，它改变了 DP。参考 [PyTorch 数值精度说明](https://docs.pytorch.org/docs/2.11/notes/numerical_accuracy.html) 与 [vLLM 可复现性说明](https://docs.vllm.ai/en/latest/usage/reproducibility/)。
2. **优化器**。[脚本](/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/project/rubric_harness/rl/run_agentic.sh#L79) 配置了全量 CPU 更新。[Megatron 分支](/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/miniconda3/envs/ssttyy/lib/python3.12/site-packages/megatron/core/optimizer/__init__.py#L502) 使用 HybridDeviceOptimizer，实际 CPU 子优化器为 PyTorch AdamW，更新参数先[转为 FP32](/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/miniconda3/envs/ssttyy/lib/python3.12/site-packages/megatron/core/optimizer/cpu_offloading/hybrid_optimizer.py#L273)。核对 `agentic_origin/rar_medicine`、`agentic/rar_medicine`、`agentic/rar_science` 三份第 300 步优化器元数据，每份的 `param`、`exp_avg`、`exp_avg_sq` 都是 FP32，各有 4,023,056,384 个元素。模型和梯度缓冲仍为 BF16。

   仅把 `optimizer_cpu_offload` 设为 False，当前 GPU 分支会把两个 BF16 动量类型传给 FusedAdam。关闭 `use_precision_aware_optimizer` 可恢复默认 FP32 动量，也会让 [VERL 的梯度归约](/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/miniconda3/envs/ssttyy/lib/python3.12/site-packages/verl/workers/engine/megatron/transformer_impl.py#L455) 改为 FP32。若单独评估 GPU 优化器，可以保留 `use_precision_aware_optimizer=True` 和 `main_grads_dtype=bfloat16`，显式设 `exp_avg_dtype=fp32`、`exp_avg_sq_dtype=fp32`。如需完整 FP32 主权重存储，可在优化器覆盖项中设 `store_param_remainders=False`。这条路径仍会切换更新实现，需单独验证。`actor.megatron.optimizer_offload` 还控制训练阶段间的状态搬移，与 CPU 更新开关分开管理。
3. **Judge MTP**。[服务脚本](/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/project/rubric_harness/rl/serve_rar_judge.sh#L82) 的注释只能说明默认关闭。快照包含 MTP 权重，本地 vLLM 有相应模型实现。可用性、加速幅度与打分一致性要用实际服务验证。[vLLM 投机解码说明](https://docs.vllm.ai/en/latest/features/speculative_decoding/#lossless-guarantees-of-speculative-decoding) 也讨论了浮点和批次变化引起的差异。若评测 MTP，先对相同请求做两次关闭 MTP 的回放来量化自身波动，再比较开启 MTP 后逐条判据、最终分数、解析失败率、截断率和延迟。包括历史重试样本，并单独报告随机样本。

## 单机试跑建议

- 以最近双机记录为基准时，先在 GPU 0–3 和 4–7 各启一个 TP4 Judge，端口 8000 和 8001，训练与 rollout 使用全部八卡。先试 Judge `RAR_JUDGE_GPU_MEMORY_UTILIZATION=0.38`、rollout `actor_rollout_ref.rollout.gpu_memory_utilization=0.35`。这是试验起点。旧日志按 10 秒采样的 KV 缓存使用率最高为 Judge 10.8%、rollout 2.4%，仅说明有压缩空间。需实测峰值总显存、是否抢占和端到端时间。
- 保持 `RAR_JUDGE_MAX_NUM_SEQS=96`、`trainer.n_gpus_per_node=8`、`reward.num_workers=16`，CPU 资源足够时沿用 `ray_kwargs.ray_init.num_cpus=64`。当前工作区的 [Judge 路由](/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/project/rubric_harness/rl/src/shipped_reward.py#L25) 通过 `RAR_JUDGE_BASE_URL=http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1` 使用两个服务，启动后核对两个端口的请求计数。
- 用独立的 `trainer.default_local_dir`、实验名和 `RAR_AGENTIC_LOG_PREFIX`。原目录已经到 300 步，脚本默认自动续训。启动训练时按照 [项目约定](/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/project/rubric_harness/rl/AGENTS.md) 同步启动 `logs/check_progress.py`，传入对应的 `--ckpt-dir` 和 `--watch-pid`。
- 保持总步数为 300，预热比例为 0.1。跑到第 25 步观察一次完整的保存与验证周期。将总步数临时设成 25 会改变学习率预热。各方案使用相同数据顺序、Rubric、验证题目和解码参数。比较每步耗时和回答长度，记录判分错误、截断、KL、梯度范数与验证分数。短跑只能判断吞吐和明显异常，最终效果需要在同一评测集上做配对评估。若分数接近，结合多随机种子的波动判断。

## 数据核对方法

[逐步统计表](/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/project/rubric_harness/rl/outputs/agentic_origin_medicine_review_20261212/step_timings.csv) 中的 `log_line` 对应上述固定训练日志的行号。按训练每步 256 条、每 25 步另加 500 条验证回复，依次划分 `agentic_origin_medicine_reward_log.jsonl` 和 `agentic_origin_medicine_reward_time.txt`。全部 300 个训练均分及 12 个验证均分与训练日志逐一核对，最大绝对差小于 0.0000001。时间文件没有请求 ID，单步最慢值按各阶段写入顺序汇总。

对 `agentic_origin_medicine_model_log.json` 逐条按完整请求体的 SHA-256 分组，以最后一次请求完成顺序归入对应训练或验证阶段。所有 312 个阶段的请求边界均匹配，全部请求均使用 `temperature=0`、`max_tokens=8192`。解析检查使用项目的 [Judge 解析逻辑](/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/project/rubric_harness/rl/src/shipped_reward.py#L84)，并对照 [失败时的记分规则](/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/project/rubric_harness/rl/src/agentic_reward.py#L133)。表中 `*_retried` 按待打分回复计数，`*_finish_length` 按请求次数计数，`testing_s` 不包含在 `step_s` 里。
