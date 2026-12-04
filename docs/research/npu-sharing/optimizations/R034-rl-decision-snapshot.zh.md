# R034：从同一运行快照比较 RL 调度决策

目标是在决策生效前保存共同起点，分别执行“切换”和“保持”，比较随后多批累计 RL 耗时、训练等题时间与实际生成量。原方案设想用 Kuasar 快照配合独立 NPU
后端；118 上的 checkpoint_lab 提供了另一条已部分验证的实现路线。

## 已有原型

- 单卡 RL 探针（run_rl.sh、rl_worker.py）：CPU rollout 子进程配合 NPU
  AdamW，在约定边界显式将参数和优化器状态保存到主机内存，结合 CANN Lock/Backup 和专用 Docker/CRIU
  转储。第二代候选在发布前注入控制器退出；恢复依据已发布的 LATEST 选择第一代，校验身份和声明的挂载文件，恢复设备并重投
  rollout，以参考结果和无重复更新为验收条件。普通挂载卷及用户 HBM 内容不可假定随容器自动回滚。
- 双卡 TP2 推理探针（run_tp2.sh、tp_worker.py）：donor 退出后，新 recipient 引擎按新块号恢复两个 rank 的 KV。验收比较
  baseline 的续算输出，并检查首步仅调度一个 token。这验证的是逻辑续跑，与单卡整容器恢复是两个独立实验。

## 证据与下一步

代码目录为 `benchmark/npu_share/checkpoint_lab/`。实验说明记载此前两项硬件实验通过；本次复核了整理版源码并在 118 运行
check.sh，通过离线检查。尚无完整 AReaL 作业从同一快照运行两种调度策略的配对结果，也未验证 Kuasar、跨机恢复或任意时刻快照。

下一步先选一个明确的 L01 决策边界，对齐训练状态、采样随机状态、在途请求与已消费答案、KV 所属
rank、权重版本和外部可写状态。先让两个分支执行同一策略，检查状态、请求及更新计数是否一致，再比较切换与保持；快照和恢复成本单独计时。该工具独立于默认共享调度。

## 118 上的 Docker 快照与恢复核验

这条实现使用专用 Docker daemon、runc、CRIU 及 Ascend 插件，不依赖 gVisor。设备状态还涉及
CANN；训练参数与优化器状态、外部挂载文件各有独立的保存与校验步骤。工具保存在 118 的工作树 full-unified-18f5af11-l01a4-118 下的
`benchmark/npu_share/checkpoint_lab/`。

单卡 RL 探针从同一已发布代次恢复两次，执行同一策略，保存的两份结果通过一致性检查。日志 `/mnt/nvme2/r034-aa-lzg7yjvq/driver.log`
记录了 SAME_POLICY_PASS。这项核验限于小型探针；完整 AReaL 作业仍待验证。

单卡 vLLM 实验使用 Qwen2.5-1.5B-Instruct，在预热完成且尚未接题时取快照。初次 CRIU 转储遇到 io_uring 映射而失败。整理版
warm_ttft.py、warm_probe.py 和 criu_compat.py 在导入前限制新建 io_uring，显式保存 311
个参数和缓冲区条目，恢复时初始化设备并回填权重。宿主机 host-times 显示冷启动至首 token 为 23.896 秒，快照写入 152.930 秒，恢复至首
token 为 113.955 秒（不含写入）。两次均返回 12095。仅这一模型、请求和设备配置验证了首 token 一致；恢复耗时高于冷启动。证据在
`/mnt/nvme2/warm-ttft-6r_30aq4/{host-times,events}`。R034 是实验工具，不计入本轮 41 项性能收益。
