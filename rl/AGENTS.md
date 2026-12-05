# AGENTS.md (`rl/` 目录说明)

本目录（`/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/project/rubric_harness/rl`）同时存有两份顶层 README 文档（此外 `eval/README.md` 仅用于下游评测子目录）。在阅读代码、启动训练、排查任务或接续实验前，请先区分这两份 README 的定位：

## 1. 两份顶层 README 的分工

1. **`pj_README.md`（当前 PJLab 集群实操与状态主文档 —— 优先阅读）**
   * **定位**：面向当前共享存储（GPFS）与 8× H200 GPU Worker 环境的**工程落地、实验进度与运维文档**。
   * **包含内容**：
     * 当前 `rl/` 目录的完整文件组织结构、Conda 环境（`ssttyy`）位置与公共只读 HuggingFace 模型快照路径；
     * 六组实验的当前进度，以及已完成的 `run_shipped.sh science`（`300 / 300` steps）两阶段训练与验证指标汇总、日志/WandB/Checkpoint 落盘位置；
     * 针对 VERL `BaseCheckpointManager` 在断点接续重启后内存列表清空、导致旧 Checkpoint 无法自动删除而无限堆积的 **Bug 根因分析与 `logs/check_progress.py` 修复说明**，以及标准的后台守护启动模板。

2. **`README.md`（上游项目原始通用运行指南）**
   * **定位**：代码仓库自带的**通用复现说明**。
   * **包含内容**：
     * `{run_baseline.sh, run_shipped.sh, run_agentic.sh} × {medicine, science}` 六组实验矩阵的整体定义；
     * 从零创建环境、使用 `download_hf_model.py` 下载模型、启动 `serve_rar_judge.sh` 以及运行各训练脚本的通用命令示例。
   * **注意**：`README.md` 中的模型下载步骤和手动修改 `JUDGE_BASE_URL` 等说明属于通用环境指引；在当前集群上，只读模型路径、离线缓存目录与 `RAR_JUDGE_BASE_URL` 环境变量覆盖均已配置完毕，实际执行请以 `pj_README.md` 为准。

---

## 2. 在本目录操作的关键约定

* **产物路径约束**：所有训练输出、缓存、日志与检查点均须保存在本 `rl/` 目录下；公共模型仓库（`/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/...`）仅限只读挂载，严禁修改。
* **断点续训必带守护监控**：启动或断点接续任何训练任务时，必须同步启动 `logs/check_progress.py`（传入对应的 `--ckpt-dir` 与 `--watch-pid`），以确保跨会话的磁盘级 Checkpoint 滚动清理（`enforce_ckpt_retention`）持续生效，防止检查点无限增长。
* **文档同步更新**：后续每完成一组新实验或调整启动/清理脚本后，请同步更新 `pj_README.md` 中的实验状态表与产物路径说明，保持 `README.md` 原始指南不被破坏。
