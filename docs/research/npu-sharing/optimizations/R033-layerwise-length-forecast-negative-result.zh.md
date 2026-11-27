# R033：基于层间图的剩余长度预测——未采用的尝试

[English](R033-layerwise-length-forecast-negative-result.md)

状态：已完成研究实现和 NPU 影子验证；未采用到正式调度。归类为负面／未确证收益的优化尝试，不代表否定原论文。

## 假设与范围

参考 *When Will the Tokens End? Graph-Based Forecasting for LLMs Output Length*（ACL SRW
2025，https://aclanthology.org/2025.acl-srw.61/），用层间 GCN 改善剩余 token
数预测，希望进一步支持排空／切换决策。它不同于 R004/R019 原有的启发式长尾估计。

原型在 NPU 上通过 HF eager 缓存生成采集隐藏状态，预测剩余 token 数，并非直接预测剩余秒数。只做影子预测，不改变生成、终止、权重发布或调度；没有接入正式
vLLM/RL bench。

## 实测结果

MAE 单位为 token，越小越好；低估比例按 token 预测采样点统计，不是独立答案数比例。

| Version               | Overall MAE | Short-answer MAE | Long-answer MAE | Long underprediction >128 tokens |
| --------------------- | ----------: | ---------------: | --------------: | -------------------------------: |
| Initial               |      129.84 |            26.60 |          329.02 |                           80.56% |
| First augmentation    |      128.55 |            27.10 |          328.77 |                           80.19% |
| Expanded long answers |      121.83 |            71.42 |          235.05 |                           55.31% |
| Balanced sampling     |      124.31 |            23.64 |          312.52 |                           72.22% |
| Weighted loss         |      126.37 |            23.71 |          316.50 |                           69.93% |

保持不变的原测试集仅11条答案，其中超过512 token的长答案只有1条。另一套影子测试集有24条答案，没有超过512
token的答案；其初版、扩充长答案、平衡采样和加权损失的 MAE
分别为30.96、111.86、33.50和32.59。扩充长答案改善长尾低估，却损害短答案；平衡训练减轻了损害，但未证明稳健泛化。采样方案按验证集 MAE
选择；留出文件完整性已核对，但反复开发比较、单模型版本／种子以及仅自然完成样本的选择偏差仍限制结论。

两轮相同输出的 NPU 推理对照中，不启用预测／启用GCN分别耗时84.364／91.756秒、89.911／90.209秒，即增加8.76%和0.33%。这是 HF
eager 影子预测开销，不是 RL 耗时，也不是调度收益。

## 未采用的原因与结论边界

不设为默认：预测精度有长短答案取舍，存在运行开销，且没有跨 coverage
场景的端到端净收益验证。此前共享策略取得的性能提升不能归因于本预测器。可作为失败尝试保留，但准确含义是“未达到采用标准／未证实收益”，不能写成“已经证明接入调度一定无效”。

本次核对时，研究工作树中的原型目录仍未跟踪；正式仓库为59c99126，没有该模块引用。加入本记录不等于合入算法。如未来重启，需要更大的独立长答案测试集、低开销 vLLM
接入、决策质量验证，以及包含退化项目的重复端到端对照；本记录不启动实验。

## Evidence on host 118

- Research implementation:
  `/mnt/nvme2/areal-development/length-forecast-paper/benchmark/length_forecast/`.
- Diagnostic root: `/root/areal-diagnostics/`.
- `length-forecast-paper-20261111/trained/report.json`
- `length-forecast-longtrain-20261111/comparison.json`
- `length-forecast-longtrain-expanded-20261111/comparison.json`
- `length-forecast-balanced-20261111/comparison_sampling.json`
- `length-forecast-balanced-20261111/comparison_weighted.json`
- `length-forecast-balanced-20261111/selection.json`
- `length-forecast-paired-20261111/comparison.json`

Documentation audit: 2026-11-27. No new training or benchmark was run for this record.

## Archive after repository cleanup (2026-11-27)

The prototype is preserved on host 118 under
`/root/areal-diagnostics/repo-cleanup-20261127/length-forecast-paper/untracked.tar.gz`
and Git ref `refs/archive/cleanup-20261127/length-forecast-paper`. The historical
worktree has been cleaned; the earlier implementation path describes its location at
experiment time, not an active default implementation.
