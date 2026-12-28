# 故障复盘 PM-2026-04：report-worker 批量导出未分页引发容器 OOMKilled 循环

## 1. 故障概览
- **影响服务**：`report-worker`
- **故障现象**：每日凌晨对账报表任务执行后，容器连续 6 次触发 `OOMKilled (Exit Code 137)` 并陷入 `CrashLoopBackOff`，错误日志记录 `ERR-5001`。

## 2. 根因分析
1. 报表导出接口一次性 `SELECT *` 拉取 30 天共 42 万条明细进入内存并组装 Excel Workbook，瞬时峰值内存达 2.8GB，超过容器 cgroup `memory.limits=2Gi`。
2. 消费端在进程被杀前未标记该任务为失败，重启后任务调度器重新派发同一超大数据任务，形成「拉取 -> OOM -> 重启 -> 再拉取」死循环。

## 3. 止血措施与长期整改
- **应急止血**：先暂停该超大报表任务 ID，随后通过 HITL 审批临时将 `report-worker` 内存配额由 2Gi 调整至 4Gi 完成历史积压补跑。
- **长期整改**：
  1. 改造导出逻辑为游标分页流式写入（单批上限 `5,000` 条，使用 SXSSF / 流式 CSV 写对象存储）；
  2. 引入毒丸任务保护：同一任务连续失败 2 次自动移入人工审查队列，阻断 OOM 重启循环；
  3. 容器统一配置 `requests == limits`（Guaranteed QoS）并限制 `ephemeral-storage <= 4Gi`。
