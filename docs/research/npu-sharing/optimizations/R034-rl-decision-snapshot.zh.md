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

## Docker 路线迁移到第二台机器的环境条件

早期 Kuasar 设想与当前 Docker 原型的部署条件不同。已实现的路径使用 runc、CRIU、Ascend CRIU 插件和应用内 CANN 快照调用，无需
gVisor。

200 使用 Ascend 910B2 的物理卡 6、7。Docker 24.0.7 已开启 experimental，但原 runtime 找不到 CRIU。C01
镜像具备四个 CANN 进程快照接口。从 118 复制的 CRIU 要求 glibc 2.38，200 的主机版本为 2.34。使用 200 本机的 CRIU 3.19
构建并私有提供 libbsd、libmd 后通过了 CRIU 环境检查。依赖和插件应限制在实验运行时内。

独立 dockerd 和 containerd 使用各自的 socket、数据目录和运行状态目录，CRIU
配置与设备视图放在私有挂载命名空间内。插件会枚举设备节点，因此需要同时限制插件可见的设备和容器实际传入的设备，只暴露分配的物理卡及必要管理设备。私有 daemon
关闭网桥与防火墙管理。200 的普通 CPU 容器已通过一次快照保存与恢复，此项只验证容器层。

200 部署根目录为 `/mnt/nvme2/r034-native-67/`，客户端连接 d.sock，验证记录保存在
logs/。训练作业分叉时，可写外部状态需为每条分支单独恢复；graph 模式训练及 rollout 进程、权重版本、在途答案仍需在目标批次边界做完整作业验收。

```sh
docker -H unix:///mnt/nvme2/r034-native-67/d.sock info
docker -H unix:///mnt/nvme2/r034-native-67/d.sock image ls
```

### 200 上的双卡验收

探针使用从 C01 镜像展平得到的文件系统（源镜像 ID 为 `6deffddcf7fe`）。私有设备树保留 6、7
卡的字符设备节点、三个昇腾管理设备以及驱动库。仅指定设备时，打开两张卡均返回 EBUSY；在私有设备视图内使用 privileged 容器后可打开。探针设置
`ASCEND_RT_VISIBLE_DEVICES=6,7`，先核验两个可见设备节点，再分配张量。这套环境用于可信实验作业。展平镜像后需要显式提供入口和环境变量。

同一 PyTorch 进程在两张卡分别创建不同张量，校验其和并保留主机副本。CANN Lock、Backup 成功后保存一次 Docker
快照，随后串行恢复两次。每次先用容器内辅助进程初始化双卡，再执行 CANN Restore、Unlock，从主机副本回填设备并再次运算；两次均得到预期的 78 和
90，退出码均为 0。控制器记录 PASS_TWO_RESTORES。部署目录中的
`probe/test.py`、`logs/npu-test-v2`、`logs/first.log`、`logs/second.log`
可用于复查。此结果验证了双卡运行环境；C01 第三批分叉仍需捕获应用层状态并为两个分支隔离输出。
