# 故障复盘 PM-2026-06：notification-consumer 反复 Rebalance 引发百万级消息积压

## 1. 故障概览
- **影响服务**：`notification-consumer`
- **故障现象**：营销短信推送高峰期间，消费组 lag 在 25 分钟内攀升至 110 万条，日志持续报 `ERR-6002`（CommitFailedException: poll interval exceeded）。

## 2. 根因分析
1. 消费参数 `max.poll.records` 默认值为 500，而第三方短信网关响应时间因限流从 40ms 涨至 900ms。
2. 单批 500 条消息顺序同步调用耗时约 450 秒，远超 `max.poll.interval.ms = 300000ms (300s)`，导致 Broker 判定消费者失联并触发全组 Rebalance；重平衡后消息被重新投递，形成恶性循环。

## 3. 止血措施与长期整改
- **应急止血**：将 `max.poll.records` 调降至 `50`，将 `notification-consumer` 副本数扩容至与分区数相等（12 分区 -> 12 实例），并在 18 分钟内消化完积压。
- **长期整改**：
  1. 消费逻辑改为单批 <= 50 条 + 异步并发投递，并对下游短信网关设置 2000ms 硬超时；
  2. 关闭自动提交（`enable.auto.commit=false`），处理成功后再手动提交位点；
  3. 连续失败 3 次的异常消息自动写入死信队列 `notification-dlq`，禁止阻塞主分区进度。
