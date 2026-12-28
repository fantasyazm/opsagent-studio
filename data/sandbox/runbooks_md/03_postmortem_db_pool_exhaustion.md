# 故障复盘 PM-2026-01：order-service 数据库连接池耗尽导致下单 P99 飙升

## 1. 故障概览
- **影响服务**：`order-service`（上游受影响：`api-gateway`）
- **故障现象**：下单与订单列表查询接口大量抛出 `ERR-2001`（HikariPool-1 Connection is not available, request timed out after 3000ms），P99 延迟从 140ms 飙升至 4,850ms，HTTP 5xx 率升至 18.4%。
- **持续时长**：17 分钟（触发 P0 告警后 4 分钟定位根因，13 分钟完成止血与恢复）。

## 2. 根因分析
1. 运营活动上线新增「按商户+时间窗+状态」组合筛选需求，对应 SQL 在 `orders` 表缺少 `(merchant_id, status, created_at)` 联合索引，导致单次查询扫描 180 万行，耗时达 6,200ms。
2. `order-service` 未设置合理的数据库 `statement_timeout`，且接口层将报表导出查询与核心下单交易共用同一个 HikariCP 连接池（`maximumPoolSize=32`）。
3. 活动流量涌入后，32 个连接在 20 秒内全部被慢查询占满，核心下单事务排队超过 `connectionTimeout=3000ms` 全面失败。

## 3. 止血措施与长期整改
- **应急止血**：在只读核查 `slow_queries` 确认罪魁 SQL 后，先对报表查询接口临时限流降级，并终止阻塞超过 10 秒的慢查询会话；同时对 `orders` 表使用 `CREATE INDEX CONCURRENTLY` 在线补建联合索引。
- **长期整改**：
  1. 将报表/后台筛选查询彻底拆分至只读从库独立连接池，与核心下单池物理隔离；
  2. 为所有业务库强制配置 `statement_timeout = 8000ms` 与 `idle_in_transaction_session_timeout = 30000ms`；
  3. 上线前将慢 SQL 扫描纳入 CI 门禁，禁止全表扫描 SQL 合入主干。
