"""高仿真脱敏运维沙盒数据生成器（幂等执行）。

运行方式：
    python -X utf8 -m opsagent.sandbox_seed

生成内容：
- data/sandbox/runbooks_pdf/      7 份真实 PDF 运维手册（其中 5 份含真实跨页无重复表头表格）
- data/sandbox/runbooks_md/       9 份 Markdown 故障复盘、SLA 与发布回滚 SOP
- data/sandbox/logs/app_incidents.jsonl  5,400 行仿真微服务结构化日志（覆盖 6 类生产故障）
- data/sandbox/metrics_seed.sql   SQLite 指标库初始化脚本
- data/runtime/ops_metrics.db     初始化完成的 SQLite 监控指标库
"""

from __future__ import annotations

import json
import random
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pymupdf as fitz  # PyMuPDF

from opsagent.config import Settings, get_settings

# ---------------------------------------------------------------------------
# 1. PDF 运维手册定义（5 份含真实跨页无表头延续表格 + 2 份综合 SOP）
# ---------------------------------------------------------------------------

PDF_SPECS: list[dict[str, Any]] = [
    {
        "filename": "01_microservice_error_codes.pdf",
        "title": "微服务全局错误码与故障处置规范手册（V3.2）",
        "intro": [
            "本手册定义核心交易、库存、支付、网关与异步消费链路的标准化错误码，供一线值班与自动化诊断系统快速定位根因。",
            "错误码采用分段编码规则：ERR-1xxx 属于接入与网关层，ERR-2xxx 属于关系型数据库与连接池层，ERR-3xxx 属于缓存层，ERR-4xxx 属于外部依赖与支付网关，ERR-5xxx 属于容器运行时与内存，ERR-6xxx 属于消息队列消费链路。",
            "所有 P0/P1 级别错误码触发后必须在 5 分钟内完成影响面评估；涉及高危写操作（重启、回滚、清缓存）须经人工审批确认。",
        ],
        "table_title": "表 1-1 微服务全局错误码与标准处置对照表",
        "headers": ["错误码", "所属模块", "级别", "重试策略", "典型根因与触发阈值", "标准处置动作"],
        "col_widths": [68, 92, 34, 68, 148, 140],
        "rows_page1": [
            ["ERR-1001", "api-gateway", "P1", "幂等重试2次", "上游建连超时超过 1500ms", "检查上游 Pod 就绪探针与负载均衡摘除状态"],
            ["ERR-1002", "api-gateway", "P2", "不重试", "请求体超过网关 10MB 限制", "指导调用方分片上传或切换对象存储直传"],
            ["ERR-1005", "api-gateway", "P0", "不重试", "配置中心路由权重漂移指向已下线节点引发 502", "比对路由快照版本并执行灰度配置回滚"],
            ["ERR-1008", "auth-service", "P1", "退避重试1次", "JWT 公钥缓存刷新失败导致验签报错", "核对密钥中心连通性并刷新本地 JWKS 缓存"],
            ["ERR-2001", "order-service", "P0", "不重试", "HikariCP 连接池活跃率 100% 且等待超 3000ms", "排查慢 SQL 持有长事务，必要时临时扩容连接上限"],
            ["ERR-2003", "order-service", "P1", "退避重试2次", "数据库行锁等待超过 lock_timeout 5000ms", "抓取 pg_locks 阻塞树并定位未提交大事务"],
            ["ERR-2006", "billing-db", "P1", "不重试", "主从复制延迟超过 10 秒触发读路由保护", "将核心强一致读请求临时切回主库并检查大批量写入"],
            ["ERR-2009", "order-service", "P2", "退避重试3次", "唯一索引冲突或乐观锁版本号过期", "确认客户端幂等键重放逻辑并按业务语义返回"],
        ],
        "rows_page2": [
            ["ERR-3001", "inventory-service", "P1", "不重试", "Redis 单节点内存使用率超过 90% 触发逐出", "扫描 BigKey 分布并临时调高只读副本分流比例"],
            ["ERR-3002", "inventory-service", "P0", "降级本地缓存", "热点 Key 过期瞬间并发穿透超 8000 QPS", "启用互斥锁重建缓存并下发本地二级缓存兜底"],
            ["ERR-3005", "session-cache", "P2", "重试1次", "Redis 主从切换窗口内出现 READONLY 报错", "等待哨兵 15 秒内完成选主并自动重连新主节点"],
            ["ERR-4001", "payment-gateway", "P1", "退避重试2次", "渠道验签失败或证书 7 天内过期", "核对商户证书指纹并切换至预置备用证书槽位"],
            ["ERR-4003", "payment-gateway", "P0", "熔断转异步", "下游银行通道 P99 超 4000ms 且错误率超 25%", "触发舱壁熔断并转入支付结果异步对账补偿队列"],
            ["ERR-5001", "report-worker", "P0", "不自动重试", "容器内存触及 cgroup limits 被 OOMKilled(137)", "限制单批导出条数上限至 5000 并留存 HeapDump"],
            ["ERR-6002", "notification-consumer", "P1", "人工确认重放", "单批消费超 max.poll.interval.ms 300s 触发 Rebalance", "调低 max.poll.records 至 50 并扩容消费组实例"],
            ["ERR-6004", "audit-consumer", "P2", "转入死信队列", "反序列化 Schema 版本不兼容连续失败 3 次", "隔离异常消息至 DLQ 并联系上游核对事件契约"],
        ],
        "footer_notes": [
            "附注 1：跨页表格第二页延续第一页全部 6 列语义，禁止人工拆分错误码与处置动作。",
            "附注 2：ERR-1005、ERR-2001、ERR-3002、ERR-4003、ERR-5001 均属于 P0 级核心告警，需 5 分钟内响应。",
        ],
    },
    {
        "filename": "02_db_connection_pool_tuning.pdf",
        "title": "数据库连接池与 PostgreSQL 慢查询治理参数手册",
        "intro": [
            "高并发微服务在流量突增或慢查询堆积时，最常见的级联故障是数据库连接池耗尽与事务长持有。",
            "本规范覆盖应用侧 HikariCP、代理层 PgBouncer 以及 PostgreSQL 服务端核心超时与内存参数，所有线上服务必须按标准区间配置。",
            "当 order-service 出现 db_pool_active 持续大于 90% 且等待队列飙升时，优先排查 slow_queries 表的未走索引查询与空闲长事务。",
        ],
        "table_title": "表 2-1 连接池与 PostgreSQL 核心调优参数基准表",
        "headers": ["参数名称", "所属组件", "生产推荐值", "告警红线", "过小/过大风险说明", "变更生效方式"],
        "col_widths": [134, 64, 72, 68, 132, 80],
        "rows_page1": [
            ["maximumPoolSize", "HikariCP", "32 (单实例)", "活跃 > 85%", "过大导致 DB 上下文切换剧增；过小易排队超时", "滚动重启生效"],
            ["minimumIdle", "HikariCP", "10", "空闲持续=0", "过小在突发流量时建连抖动明显", "滚动重启生效"],
            ["connectionTimeout", "HikariCP", "3000ms", "超时 > 5次/分", "过大拖垮 Tomcat 线程池，建议不超过 3 秒", "滚动重启生效"],
            ["leakDetectionThreshold", "HikariCP", "15000ms", "任意触发告警", "用于捕获归还泄漏连接，生产建议设为 15 秒", "热更新/重启"],
            ["idleTimeout", "HikariCP", "300000ms", "连接抖动频繁", "回收多余空闲连接，需小于 maxLifetime", "滚动重启生效"],
            ["maxLifetime", "HikariCP", "1800000ms", "建连报错突增", "须比数据库/防火墙空闲断连短至少 60 秒", "滚动重启生效"],
            ["default_pool_size", "PgBouncer", "40 (transaction)", "等待 > 20", "事务级复用核心值，单库总和勿超 DB 上限", "RELOAD 生效"],
        ],
        "rows_page2": [
            ["reserve_pool_size", "PgBouncer", "10", "被借用 > 30s", "应急缓冲池，持续被占用说明主池容量不足", "RELOAD 生效"],
            ["max_connections", "PostgreSQL", "500", "已用 > 80%", "单机连接上限，每连接约消耗 8-12MB 内存", "需重启主库"],
            ["statement_timeout", "PostgreSQL", "8000ms", "取消 > 10次/分", "强制终止失控慢 SQL，保护核心事务吞吐", "会话/库级生效"],
            ["lock_timeout", "PostgreSQL", "5000ms", "锁等待超时", "防止 DDL 或大更新长时间阻塞后续读写", "会话/库级生效"],
            ["idle_in_transaction_session_timeout", "PostgreSQL", "30000ms", "任意触发", "自动清理忘记提交的空闲事务，避免表膨胀", "RELOAD 生效"],
            ["work_mem", "PostgreSQL", "16MB", "临时文件激增", "单排序/哈希操作内存上限，设过大易引发 OOM", "RELOAD 生效"],
            ["shared_buffers", "PostgreSQL", "物理内存 25%", "缓存命中 < 95%", "核心共享页缓存，通常不超过系统内存 40%", "需重启主库"],
        ],
        "footer_notes": [
            "调优铁律：应用总连接数 = 实例数 x maximumPoolSize，经 PgBouncer 复用后不得超过 PostgreSQL max_connections 的 80%。",
            "紧急止血顺序：先定位并终止阻塞源会话（pg_terminate_backend），再补建缺失索引，最后评估扩容连接池。",
        ],
    },
    {
        "filename": "03_redis_eviction_and_ratelimit.pdf",
        "title": "Redis 内存淘汰、热点 Key 治理与限流规范手册",
        "intro": [
            "Redis 在系统中承担商品库存热点缓存、分布式锁与令牌桶限流三类职责。错误淘汰策略或大 Key 阻塞会直接引发缓存雪崩。",
            "库存缓存集群与分布式锁集群必须物理隔离：缓存集群允许使用 allkeys-lfu 淘汰，分布式锁集群严禁淘汰（必须为 noeviction）。",
            "排查缓存击穿时需结合慢日志 slowlog 与热点 Key QPS 采样，严禁在生产高峰期直接执行 KEYS * 命令，必须使用 SCAN 游标遍历。",
        ],
        "table_title": "表 3-1 Redis 内存治理与限流保护参数规范表",
        "headers": ["参数/策略项", "适用集群", "标准配置值", "触发红线", "核心作用与误配后果", "应急调整手段"],
        "col_widths": [126, 72, 74, 68, 130, 80],
        "rows_page1": [
            ["maxmemory-policy(缓存)", "cache-cluster", "allkeys-lfu", "淘汰 > 500/s", "优先淘汰低频访问键，比 LRU 更抗突发扫描", "CONFIG SET 热更"],
            ["maxmemory-policy(锁)", "lock-cluster", "noeviction", "内存 > 75%", "防止分布式锁被淘汰造成并发重复下单", "扩容分片内存"],
            ["hotkey_qps_threshold", "inventory-cache", "3000 QPS/key", "单键 > 5000", "识别秒杀热点键，超阈值自动下发本地二级缓存", "动态规则下发"],
            ["bigkey_size_limit", "全集群", "String <= 10KB", "单键 > 1MB", "大键序列化与删除阻塞单线程事件循环", "拆分为 Hash 分片"],
            ["slowlog-log-slower-than", "全集群", "5000us (5ms)", "慢查询 > 20/分", "捕获耗时命令，排查 KEYS/HGETALL/SMEMBERS", "CONFIG SET 热更"],
            ["lazyfree-lazy-eviction", "全集群", "yes", "主线程抖动", "异步线程释放大对象内存，降低 P99 尖刺", "CONFIG SET 热更"],
            ["client-output-buffer-limit", "全集群", "normal 0 0 0 / replica 256MB", "缓冲区 > 128MB", "防止慢客户端或全量同步耗尽服务端内存", "CONFIG SET 热更"],
        ],
        "rows_page2": [
            ["tcp-keepalive", "全集群", "60s", "死连接累积", "定期探测僵死 TCP 连接并回收文件描述符", "CONFIG SET 热更"],
            ["timeout", "全集群", "300s", "连接数 > 80%", "自动断开长期空闲客户端连接释放槽位", "CONFIG SET 热更"],
            ["hz", "全集群", "10 (默认)", "过期键堆积", "控制后台过期键采样频率，过高增加空闲 CPU", "CONFIG SET 热更"],
            ["activedefrag", "cache-cluster", "yes (碎片率>1.5)", "mem_frag > 1.8", "在线整理内存碎片，避免物理内存虚高", "CONFIG SET 热更"],
            ["token_bucket_burst", "api-gateway", "2000 req/s", "限流拒绝 > 5%", "令牌桶突发容量，吸收短时毛刺保护后端 DB", "配置中心灰度"],
            ["sliding_window_sec", "api-gateway", "60s", "单 IP > 600次", "滑动窗口精细防刷，防止固定窗口临界突发", "配置中心灰度"],
            ["circuit_breaker_error_rate", "inventory-service", "30% (10s窗)", "连续触发 3 窗", "Redis 不可用时快速降级只读兜底并限流回源", "配置中心热更"],
        ],
        "footer_notes": [
            "安全红线：分布式锁释放必须使用 Lua 原子脚本校验 value 归属后再 DEL，禁止无校验直接删除。",
            "扫描规范：运维诊断统一采用 SCAN count 200 分批迭代，严禁使用阻塞式 KEYS 命令。",
        ],
    },
    {
        "filename": "04_k8s_pod_oom_eviction_guide.pdf",
        "title": "Kubernetes Pod 驱逐、OOMKilled 与探针配置排障手册",
        "intro": [
            "容器化部署环境下，内存限制配置不当、临时存储打满或存活探针过于激进都会导致 Pod 频繁重启与服务不可用。",
            "Java 与 Python Worker 服务在容器内必须显式设置内存上限保护：JVM 需配置 -XX:MaxRAMPercentage=70.0，Python 批处理任务需限制单批处理记录数。",
            "遇到 OOMKilled (Exit Code 137) 时，应先核对 kubectl describe pod 的 Last State 与 cgroup memory.max，再结合指标库内存曲线判断是否为内存泄漏或瞬时大批量加载。",
        ],
        "table_title": "表 4-1 Kubernetes 容器异常状态与探针关键参数对照表",
        "headers": ["异常状态/参数项", "判定依据", "推荐基线值", "风险级别", "常见根因分析", "标准排查与修复步骤"],
        "col_widths": [128, 72, 74, 40, 118, 118],
        "rows_page1": [
            ["OOMKilled (Exit 137)", "cgroup 触发 OOM", "limits=requests", "P0", "JVM 堆外内存超限或批量导出一次性加载全表", "分页限流(<=5000条)并调优内存配额"],
            ["CrashLoopBackOff", "退避重启 10s-5m", "重启=0/小时", "P0", "启动配置缺失、依赖 DB 不通或初始化抛异常", "查看 --previous 日志定位首条堆栈"],
            ["Evicted(MemoryPressure)", "节点可用内存不足", "Guaranteed QoS", "P1", "Burstable Pod 超额占用触发 kubelet 驱逐", "核心服务设置 requests==limits"],
            ["Evicted(DiskPressure)", "节点磁盘 > 85%", "ephemeral <= 4Gi", "P1", "未轮转本地日志或临时导出文件未及时清理", "挂载 emptyDir 限额并接入标准输出采集"],
            ["ImagePullBackOff", "镜像拉取失败", "镜像仓库 SLA 99.9%", "P1", "镜像 Tag 不存在或 imagePullSecrets 过期", "核对发布单 Tag 与仓库凭证有效性"],
            ["CreateContainerConfigError", "挂载配置失败", "预检通过率 100%", "P1", "引用的 ConfigMap 或 Secret 键名拼写错误", "比对 Deployment 与命名空间内 ConfigMap"],
            ["NodeNotReady", "心跳超时 > 40s", "节点健康 100%", "P0", "宿主机网络抖动、kubelet 挂死或内核软锁", "隔离异常节点 cordon 并迁移有状态 Pod"],
        ],
        "rows_page2": [
            ["livenessProbe.failureThreshold", "连续失败触发重启", "3 次 (间隔 10s)", "P1", "过低会在 FullGC 抖动时误杀存活实例", "避免在 liveness 中检查外部 DB 依赖"],
            ["readinessProbe.periodSeconds", "摘除流量检测周期", "5s", "P1", "过长导致故障实例持续接收请求返回 502", "就绪检查可轻度校验本地连接池健康"],
            ["startupProbe.failureThreshold", "慢启动宽限次数", "18 次 (90s总窗)", "P2", "未配启动探针会导致慢启动服务被 liveness 误杀", "为 Java/大模型加载服务必配 startupProbe"],
            ["terminationGracePeriodSeconds", "优雅停机宽限期", "45s", "P1", "过短会强制 SIGKILL 正在执行的支付事务", "配合 preStop sleep 10s 等待网关摘流"],
            ["ephemeral-storage", "本地临时盘配额", "2Gi - 4Gi", "P2", "大文件导出写满容器可写层引发驱逐", "限制临时盘配额并改用流式上传对象存储"],
            ["pid.available", "节点进程数阈值", "< 10% 触发驱逐", "P2", "线程泄漏或子进程未回收耗尽宿主机 PID", "设置 podPidsLimit=2048 防止单 Pod 拖垮节点"],
            ["MaxUnavailable (PDB)", "滚动更新不可用上限", "25% (至少留2副本)", "P1", "配置过大导致维护窗口可用容量跌破峰值需求", "核心服务配置 PodDisruptionBudget 保护"],
        ],
        "footer_notes": [
            "关键原则：livenessProbe 严禁耦合外部数据库或下游 HTTP 探活，否则下游抖动会导致全集群 Pod 连锁自杀重启。",
            "优雅下线顺序：preStop 等待 10 秒让入口网关摘除 Endpoint -> 停止接收新请求 -> 等待在途事务结束 -> 进程退出。",
        ],
    },
    {
        "filename": "05_kafka_lag_rebalance_manual.pdf",
        "title": "Kafka 消费积压、分区再平衡与生产者参数调优手册",
        "intro": [
            "异步事件总线（订单通知、风控审计、对账补偿）高度依赖 Kafka 稳定消费。当单条消息处理耗时飙升时，最容易触发消费组频繁 Rebalance，进一步恶化积压。",
            "排查 notification-consumer 积压时，应同步核查单批拉取条数 max.poll.records、最大轮询间隔 max.poll.interval.ms 以及下游 HTTP 回调超时时间。",
            "生产集群关键交易 Topic 必须保障副本高可用：replication.factor >= 3、acks=all、min.insync.replicas=2，并关闭非干净选主。",
        ],
        "table_title": "表 5-1 Kafka Consumer 与 Producer 核心调优参数基准表",
        "headers": ["参数名称", "作用端", "生产推荐值", "常见故障表现", "调优原理说明", "排查与调整建议"],
        "col_widths": [130, 52, 72, 92, 108, 96],
        "rows_page1": [
            ["max.poll.interval.ms", "Consumer", "300000ms (5m)", "反复 Rebalance", "两次 poll 间隔超限会被踢出消费组", "需大于单批处理最坏耗时 2 倍"],
            ["max.poll.records", "Consumer", "50 - 100", "处理超时/积压", "单次拉取过多导致批内耗时超轮询上限", "耗时型消费(如发通知)降至 50"],
            ["session.timeout.ms", "Consumer", "30000ms", "误判消费者失联", "Broker 等待心跳超时判定节点宕机", "保持为 heartbeat 间隔的 3 倍"],
            ["heartbeat.interval.ms", "Consumer", "3000ms", "心跳频繁超时", "后台心跳线程向 Coordinator 报活周期", "建议设为 session.timeout 的 1/10"],
            ["fetch.max.bytes", "Consumer", "52428800 (50MB)", "单次拉取 OOM", "单次 fetch 返回最大字节数限制", "结合容器内存上限综合评估"],
            ["auto.offset.reset", "Consumer", "earliest (关键业务)", "新组漏消费数据", "无已提交位点时的起始消费策略", "审计与对账场景严禁设为 latest"],
            ["enable.auto.commit", "Consumer", "false", "消息丢失或重复", "自动定时提交会在未处理完时提前提交位点", "改用业务处理成功后手动提交位点"],
        ],
        "rows_page2": [
            ["acks", "Producer", "all (-1)", "宕机丢已确认消息", "等待所有 ISR 同步副本落盘才返回成功", "交易类 Topic 必须设为 all"],
            ["retries", "Producer", "5 (配合幂等)", "瞬时网络抖动失败", "可恢复错误自动重试次数，须开启幂等防乱序", "enable.idempotence 设为 true"],
            ["linger.ms", "Producer", "10 - 20ms", "吞吐低/小包过多", "攒批等待窗口，略微增加延迟换取更高吞吐", "低延迟通知设为 5ms，日志设为 20ms"],
            ["batch.size", "Producer", "65536 (64KB)", "频繁发起网络请求", "单分区批次缓冲区大小，需配合 linger.ms", "大消息吞吐场景可调至 128KB"],
            ["compression.type", "Producer", "lz4", "网卡带宽打满", "压缩批次降低网络与磁盘 IO，CPU 开销适中", "优先选 lz4，高压缩比选 zstd"],
            ["unclean.leader.election.enable", "Broker", "false", "主副本切换丢数据", "禁止非 ISR 落后副本竞选为分区 Leader", "所有金融交易 Topic 强制 false"],
            ["min.insync.replicas", "Broker", "2 (3副本)", "写入报 NotEnoughReplicas", "配合 acks=all 保证至少 2 副本落盘", "单 Broker 维护时注意保持 2 节点在线"],
        ],
        "footer_notes": [
            "积压止血三步法：1) 确认消费逻辑是否卡在下游同步超时；2) 调低 max.poll.records 并扩容至与分区数相等；3) 对毒丸消息隔离写入死信队列 DLQ。",
            "注意：消费者实例数量超过 Topic 分区数后，多余实例会处于空转状态，无法继续提升消费并发度。",
        ],
    },
    {
        "filename": "06_payment_gateway_resilience_sop.pdf",
        "title": "支付网关超时雪崩防御、熔断降级与异步对账 SOP",
        "intro": [
            "payment-gateway 是交易链路的核心外部依赖边界，下游渠道响应时间波动极易通过同步线程池向上游 order-service 传导引发全站雪崩。",
            "核心隔离指标：下游渠道连接超时固定 1000ms、读取超时固定 3500ms；独立线程池核心线程 32、最大 64、队列容量 100，严禁使用无界队列。",
            "熔断触发条件：在 10 秒滚动窗口内请求数不少于 50 且失败率（含超时与 5xx）超过 25% 时，断路器自动切换至 OPEN 状态持续 30 秒，期间直接快速失败返回 ERR-4003 并写入异步对账表。",
            "半开探测机制：30 秒冷却后进入 HALF_OPEN 状态，放行 10 个探测请求；若成功率达到 90% 以上自动闭合恢复，否则重新打开 30 秒。",
            "异步补偿流程：所有超时未知态订单统一标记为 PAYING_PENDING，由对账调度器按 10s / 30s / 120s / 300s 阶梯反查渠道最终状态，严禁直接对未知态订单自动重复扣款。",
            "人工介入条件：若主备两家支付渠道同时熔断超过 5 分钟，值班工程师须在 3 分钟内通知 P0 指挥群并按 SOP 切换静态降级提示页。",
        ],
        "table_title": "表 6-1 支付网关熔断与补偿关键阈值表",
        "headers": ["控制维度", "配置参数", "生产基线值", "超限动作"],
        "col_widths": [100, 140, 125, 185],
        "rows_page1": [
            ["超时控制", "connect / read timeout", "1000ms / 3500ms", "立即中断并计入熔断统计"],
            ["舱壁隔离", "bulkhead pool / queue", "core 32 / max 64 / q 100", "满队列直接拒绝保护上游线程"],
            ["熔断阈值", "window / minCalls / errRate", "10s / 50 / 25%", "切换 OPEN 30s 并返回 ERR-4003"],
            ["半开恢复", "halfOpenPermits / passRate", "10 req / >= 90%", "达标闭合恢复，否则续开 30s"],
            ["异步补偿", "reconcile backoff", "10s, 30s, 120s, 300s", "反查最终态后推进订单状态机"],
        ],
        "rows_page2": [],
        "footer_notes": [
            "资金安全红线：未知支付结果只能通过幂等反查确认，严禁自动重试发起二次扣款。",
        ],
    },
    {
        "filename": "07_config_center_drift_and_502_sop.pdf",
        "title": "配置中心漂移检测、网关 502/504 排障与紧急回滚手册",
        "intro": [
            "api-gateway 接入层出现大面积 HTTP 502 Bad Gateway 或 504 Gateway Timeout 时，常见原因包括：配置中心路由权重漂移指向已摘除实例、上游 keepalive_timeout 小于网关超时产生竞态断连、以及后端服务优雅下线未等待网关摘流。",
            "超时对齐黄金法则：入口网关上游读取超时（upstream_read_timeout = 10s）必须大于下游服务内部处理超时（8s）；上游服务 HTTP Keep-Alive 超时（75s）必须大于网关到上游的连接空闲超时（60s），避免复用已关闭的半开连接触发 502。",
            "配置中心漂移排查三步：1) 核对 deployments 变更表最近 30 分钟内的路由/权重变更记录；2) 比对网关内存生效快照哈希与配置中心基线版本；3) 若确认误推权重或指向失效分组，立即提交配置回滚审批（HIGH 级操作需人工审批）。",
            "回滚验证标准：执行配置回滚后 60 秒内，api-gateway 5xx 错误率应回落至 0.1% 以下，P99 延迟回落至 150ms 以下。",
        ],
        "table_title": "表 7-1 入口网关与上游超时对齐基线表",
        "headers": ["配置项", "网关侧基线", "上游侧基线", "错配引发的典型故障"],
        "col_widths": [135, 115, 115, 185],
        "rows_page1": [
            ["Keep-Alive 空闲超时", "60s", "75s", "上游先断连导致网关复用死连接报 502"],
            ["请求读取超时", "10000ms", "8000ms", "网关早于业务超时切断长尾请求报 504"],
            ["健康检查间隔/阈值", "5s / 失败2次摘除", "preStop sleep 10s", "停机未等待摘流导致 10 秒内流量打空报 502"],
            ["路由配置校验", "强校验非空分组", "实例数 >= 2", "权重漂移指向空分组直接引发全量 502"],
        ],
        "rows_page2": [],
        "footer_notes": [
            "配置变更守则：任何生产路由权重调整必须先在 5% 金丝雀流量观察 5 分钟且 5xx 增量 < 0.05% 后方可全量推进。",
        ],
    },
]

# ---------------------------------------------------------------------------
# 2. Markdown 故障复盘、SLA 与 SOP 文档定义（9 份）
# ---------------------------------------------------------------------------

MD_SPECS: dict[str, str] = {
    "01_sla_slo_governance.md": """# 核心微服务 SLA / SLO 与告警分级治理规范

## 1. 服务可用性目标（SLO）
| 服务名称 | 月度 SLA 目标 | P99 延迟 SLO | 5xx 错误率红线 | 错误预算（每月） |
| :--- | :--- | :--- | :--- | :--- |
| api-gateway | 99.99% | <= 120ms | < 0.05% | 4.32 分钟 |
| order-service | 99.95% | <= 250ms | < 0.10% | 21.6 分钟 |
| inventory-service | 99.95% | <= 150ms | < 0.10% | 21.6 分钟 |
| payment-gateway | 99.95% | <= 800ms | < 0.20% | 21.6 分钟 |
| notification-consumer | 99.90% | 端到端 <= 5s | 积压 < 5,000 | 43.2 分钟 |
| report-worker | 99.50% | 导出 <= 60s | 失败率 < 0.5% | 3.6 小时 |

## 2. 告警级别与响应时限
- **P0（灾难级）**：核心交易不可用、5xx 超过 5%、资金风险或全站 502。要求 **5 分钟内响应**、15 分钟内给出止血方案、30 分钟内恢复核心链路，并在 24 小时内输出故障复盘报告。
- **P1（严重级）**：单一非致命链路性能劣化（P99 翻倍超过 10 分钟）、数据库连接池使用率超 85%、消费积压超 20,000。要求 **15 分钟内响应**、1 小时内缓解。
- **P2（一般级）**：慢查询增多、单节点内存碎片率升高、DLQ 出现零星异常消息。要求 **2 小时内响应**，纳入当日值班清单处理。
- **P3（提示级）**：容量预警（磁盘超 70% 或连接池峰值超 70%），工作日内排期优化。

## 3. 错误预算耗尽冻结规则
当某一核心服务当月错误预算消耗超过 **80%** 时，自动触发「非应急发布冻结」：暂停所有非故障修复类功能上线，研发团队优先投入稳定性专项治理（慢 SQL、索引、限流、熔断与压测回归）。
""",
    "02_release_rollback_sop.md": """# 灰度发布、金丝雀校验与一键回滚 SOP

## 1. 标准发布阶段
1. **预检阶段**：确认目标镜像已通过 CI 单测与集成测试，检查 ConfigMap/Secret 键名完整性，确认数据库迁移脚本保持向前兼容（严禁在同一次发布中删除旧代码仍引用的列）。
2. **金丝雀阶段（5% 流量，观察 10 分钟）**：
   - 5xx 错误率绝对值必须低于 `0.10%` 且相对基线增幅不超过 `0.05%`；
   - P99 延迟增幅不超过基线的 `20%`；
   - 容器重启次数（Restarts）必须为 `0`，数据库连接池活跃率低于 `75%`。
3. **分批扩量阶段**：按 `5% -> 25% -> 50% -> 100%` 推进，每阶段至少停留 5 分钟并观察关键监控面板。

## 2. 自动与人工回滚触发条件
出现以下任意一条立即停止发布并启动回滚流程：
- 入口网关或目标服务 5xx 错误率在连续 2 分钟内突破 `1.0%`；
- 核心接口 P99 延迟较发布前基线飙升超过 `2 倍` 且持续 3 分钟；
- 出现 `OOMKilled`、`CrashLoopBackOff` 或 `ERR-1005`（路由漂移 502）。

## 3. 回滚执行与 HITL 审批边界
- **只读诊断（LOW 风险，自动放行）**：查日志、查指标库、比对发布历史 `deployments`、拉取路由配置差异。
- **版本回滚与重启（HIGH 风险，强制 HITL 人工审批）**：执行 `rollback_release`、`restart_service`、`scale_replicas` 前必须生成审批单，明确回滚目标版本 `prev_version`、受影响服务与预期恢复时间，经值班工程师批准后幂等执行。
- **回滚后验收**：观察 5 分钟确认 5xx < 0.1%、P99 恢复基线、日志无新增 ERROR 突刺，方可关闭故障单。
""",
    "03_postmortem_db_pool_exhaustion.md": """# 故障复盘 PM-2026-01：order-service 数据库连接池耗尽导致下单 P99 飙升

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
""",
    "04_postmortem_redis_hotkey_breakdown.md": """# 故障复盘 PM-2026-02：inventory-service 热点 Key 过期引发缓存击穿

## 1. 故障概览
- **影响服务**：`inventory-service`、`order-service`
- **故障现象**：促销整点开启后 8 秒内，`inventory-service` 抛出大量 `ERR-3002`，商品库存查询 P99 从 35ms 涨至 2,900ms，底层 `inventory-db` CPU 瞬间打满至 98%。

## 2. 根因分析
1. 主推爆款 SKU `sku:hot:9001` 的 Redis 缓存设置了固定 TTL（3600s），恰在整点并发高达 9,200 QPS 时到期失效。
2. 业务代码未加互斥重建锁（Mutex Lock），也未开启逻辑过期或本地二级缓存，导致数千个并发请求在同一毫秒直接穿透回源查询 PostgreSQL。
3. 回源查询引发数据库行锁与连接数暴涨，进而拖慢周边正常商品的库存扣减。

## 3. 止血措施与长期整改
- **应急止血**：通过配置中心紧急下发 `sku:hot:9001` 本地二级缓存（Caffeine，TTL 5 秒）并开启 `inventory-service` 回源限流保护，2 分钟内数据库 CPU 降至 35%。
- **长期整改**：
  1. 对所有缓存 TTL 增加 10%-20% 随机抖动，避免同批次 Key 同时失效；
  2. 热点 Key（QPS > 3,000）自动进入本地二级缓存 + 逻辑过期异步刷新模式；
  3. 回源重建路径统一加上 Redis 分布式互斥锁（`SET NX EX` + Lua 校验释放），单 Key 仅放行 1 个回源请求。
""",
    "05_postmortem_payment_timeout_cascade.md": """# 故障复盘 PM-2026-03：payment-gateway 下游超时未隔离引发全链路雪崩

## 1. 故障概览
- **影响服务**：`payment-gateway` -> `order-service` -> `api-gateway`
- **故障现象**：外部支付通道因网络抖动响应时间从 220ms 升至 12,000ms，导致 `payment-gateway` 报错 `ERR-4003`，上游 `order-service` 同步等待线程全部耗尽，连带非支付接口（订单详情、退款查询）大面积 504。

## 2. 根因分析
1. `payment-gateway` 对下游 HTTP 客户端未设置硬读取超时（原配置为 30 秒），且调用方 `order-service` 同步阻塞等待支付响应。
2. 未配置舱壁隔离（Bulkhead）与断路器（Circuit Breaker），慢请求占满了公共工作线程池。

## 3. 止血措施与长期整改
- **应急止血**：手工开启支付渠道降级开关切换备用通道，并将超时未知态订单转入异步对账补偿队列，8 分钟后全链路恢复。
- **长期整改**：
  1. 强制收敛支付通道超时为 `connect=1000ms / read=3500ms`；
  2. 引入独立舱壁线程池（`core=32 / max=64 / queue=100`）与 10 秒窗 25% 错误率熔断器；
  3. 严格执行未知态订单异步阶梯反查（10s/30s/120s/300s），杜绝重复扣款与同步线程阻塞。
""",
    "06_postmortem_worker_oom_loop.md": """# 故障复盘 PM-2026-04：report-worker 批量导出未分页引发容器 OOMKilled 循环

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
""",
    "07_postmortem_config_drift_502.md": """# 故障复盘 PM-2026-05：api-gateway 配置中心路由权重漂移引发 502

## 1. 故障概览
- **影响服务**：`api-gateway`
- **故障现象**：一次灰度发布操作后 1 分钟内，入口网关 502 Bad Gateway 比例飙升至 34%，日志高频出现 `ERR-1005`（upstream group `order-canary-v2` has no healthy endpoints）。

## 2. 根因分析
1. 发布脚本在清理旧灰度分组 `order-canary-v2` 的 Pod 后，未同步将配置中心中该分组的路由权重归零（仍残留 35% 权重）。
2. 网关热加载配置时缺少「目标分组健康实例数 >= 1」的前置拦截校验，导致 35% 生产流量持续被路由至空分组直接返回 502。

## 3. 止血措施与长期整改
- **应急止血**：通过 `deployments` 表定位最近路由变更，经人工审批执行 `rollback_release` 恢复上一版本路由快照，45 秒内 502 归零。
- **长期整改**：
  1. 在配置中心发布门禁新增「非空健康分组」硬校验，禁止向 0 实例分组分配非零权重；
  2. 对齐网关与上游 Keep-Alive 超时（网关 60s < 上游 75s）及 `preStop sleep 10s`；
  3. 将配置快照哈希漂移检测接入巡检探针，每 30 秒校验一次。
""",
    "08_postmortem_kafka_consumer_lag.md": """# 故障复盘 PM-2026-06：notification-consumer 反复 Rebalance 引发百万级消息积压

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
""",
    "09_oncall_escalation_and_hitl_policy.md": """# 值班响应与自动化运维 HITL 风险分级审批规范

## 1. 自动化操作风险分级矩阵
| 风险等级 | 典型工具/动作 | 是否需要人工审批（HITL） | 审计与幂等要求 |
| :--- | :--- | :--- | :--- |
| **LOW（只读观测）** | 日志检索、只读 SQL 查指标、服务健康探活、知识库 SOP 检索 | **否**（自动放行） | 记录 Trace Span 与参数摘要 |
| **MEDIUM（受控观测/低影响）** | 导出诊断报告、触发只读线程快照、刷新本地只读缓存 | **可选**（默认记录告警群） | 记录操作人与变更前后状态 |
| **HIGH（变更与修复）** | `restart_service`、`rollback_release`、`flush_redis_key`、`scale_replicas` | **是（强制 interrupt 挂起审批）** | 生成唯一 `approval_id`，严格幂等，重复审批不重复执行 |

## 2. 只读 SQL 安全边界
自动化诊断 Agent 访问监控数据库时，必须通过 SQL AST 静态白名单校验：
- 仅允许单条 `SELECT` 语句；
- 自动追加 `LIMIT 200` 防止全表扫描撑爆上下文；
- 严禁执行 `INSERT`、`UPDATE`、`DELETE`、`DROP`、`ALTER`、`PRAGMA`、`ATTACH` 及分号多语句注入。

## 3. Agent 步数与循环熔断规则
为防止故障排障 Agent 在异常环境下死循环消耗过多 Token：
- 单次诊断任务最大推理步数上限为 `8` 步，最大工具调用次数为 `10` 次；
- 若连续 2 次调用相同工具且入参完全一致并均报错，系统立即触发熔断保护并转交人工值班处理。
""",
}


# ---------------------------------------------------------------------------
# 3. PyMuPDF 真实跨页表格 PDF 绘制器
# ---------------------------------------------------------------------------

def _measure_row_height(
    col_widths: list[float],
    row: list[str],
    *,
    is_hdr: bool,
    fontname: str,
    fontsize: float,
) -> float:
    """用离屏临时页实测每格 insert_textbox 返回值，确保 100% 不裁切、不丢字。"""
    probe_doc = fitz.open()
    try:
        probe_page = probe_doc.new_page(width=620, height=300)
        row_h = 22.0 if is_hdr else 26.0
        for _ in range(12):
            all_fit = True
            for cell, width in zip(row, col_widths, strict=False):
                inner = fitz.Rect(0, 0, max(12.0, width - 6.0), max(10.0, row_h - 4.0))
                rc = probe_page.insert_textbox(
                    inner,
                    cell,
                    fontname=fontname,
                    fontsize=fontsize,
                    align=fitz.TEXT_ALIGN_LEFT,
                )
                if rc < 0:
                    all_fit = False
                    break
            if all_fit:
                return row_h
            row_h += 10.0
        return row_h
    finally:
        probe_doc.close()


def _draw_table_block(
    page: fitz.Page,
    x0: float,
    y: float,
    col_widths: list[float],
    rows: list[list[str]],
    *,
    is_header_first_row: bool,
    fontname: str = "china-ss",
    fontsize: float = 7.2,
) -> float:
    """在页面上绘制标准边框表格，确保 PyMuPDF page.find_tables() 可精确识别且零文字裁切。"""
    for r_idx, row in enumerate(rows):
        is_hdr = is_header_first_row and r_idx == 0
        row_h = _measure_row_height(
            col_widths,
            row,
            is_hdr=is_hdr,
            fontname=fontname,
            fontsize=fontsize,
        )

        cx = x0
        for cell, width in zip(row, col_widths, strict=False):
            rect = fitz.Rect(cx, y, cx + width, y + row_h)
            fill = (0.90, 0.94, 0.98) if is_hdr else None
            page.draw_rect(rect, color=(0.25, 0.30, 0.38), fill=fill, width=0.6)
            inner = fitz.Rect(cx + 3, y + 2.5, cx + width - 3, y + row_h - 1.5)
            page.insert_textbox(
                inner,
                cell,
                fontname=fontname,
                fontsize=fontsize,
                color=(0.08, 0.10, 0.14),
                align=fitz.TEXT_ALIGN_LEFT,
            )
            cx += width
        y += row_h
    return y


def _generate_single_pdf(output_path: Path, spec: dict[str, Any]) -> None:
    """生成单份高仿真 PDF 手册；若存在 rows_page2，则在第 2 页顶部生成无重复表头的跨页延续表格。"""
    doc = fitz.open()
    margin_x = 22.0
    page_w, page_h = 595.0, 842.0  # A4
    content_w = page_w - 2 * margin_x

    # -------- 第 1 页 --------
    p1 = doc.new_page(width=page_w, height=page_h)
    y = 40.0
    p1.insert_textbox(
        fitz.Rect(margin_x, y, margin_x + content_w, y + 30),
        spec["title"],
        fontname="china-ss",
        fontsize=14.0,
        color=(0.05, 0.15, 0.35),
    )
    y += 34.0
    p1.draw_line(fitz.Point(margin_x, y), fitz.Point(margin_x + content_w, y), color=(0.2, 0.4, 0.7), width=1.0)
    y += 12.0

    for para in spec["intro"]:
        lines = max(2, len(para) // 46 + 1)
        h = lines * 14.5 + 8.0
        p1.insert_textbox(
            fitz.Rect(margin_x, y, margin_x + content_w, y + h),
            para,
            fontname="china-ss",
            fontsize=9.5,
            color=(0.12, 0.12, 0.14),
        )
        y += h + 4.0

    y += 6.0
    p1.insert_textbox(
        fitz.Rect(margin_x, y, margin_x + content_w, y + 20),
        spec["table_title"],
        fontname="china-ss",
        fontsize=10.5,
        color=(0.08, 0.22, 0.45),
    )
    y += 22.0

    page1_table_rows = [spec["headers"], *spec["rows_page1"]]
    # 若有第 2 页延续行，刻意把第 1 页表格定位至页面中下部，模拟真实文档页尾截断
    if spec["rows_page2"]:
        y = max(y, 260.0)
    y = _draw_table_block(
        p1,
        margin_x,
        y,
        spec["col_widths"],
        page1_table_rows,
        is_header_first_row=True,
    )

    if not spec["rows_page2"]:
        y += 14.0
        for note in spec.get("footer_notes", []):
            h = max(22.0, (len(note) // 46 + 1) * 14.0 + 6.0)
            p1.insert_textbox(
                fitz.Rect(margin_x, y, margin_x + content_w, y + h),
                note,
                fontname="china-ss",
                fontsize=9.0,
                color=(0.20, 0.22, 0.28),
            )
            y += h + 4.0
    else:
        # -------- 第 2 页：顶部直接延续表格（故意不重复表头！） --------
        p2 = doc.new_page(width=page_w, height=page_h)
        y2 = 42.0
        y2 = _draw_table_block(
            p2,
            margin_x,
            y2,
            spec["col_widths"],
            spec["rows_page2"],
            is_header_first_row=False,
        )
        y2 += 16.0
        for note in spec.get("footer_notes", []):
            h = max(24.0, (len(note) // 46 + 1) * 14.5 + 8.0)
            p2.insert_textbox(
                fitz.Rect(margin_x, y2, margin_x + content_w, y2 + h),
                note,
                fontname="china-ss",
                fontsize=9.2,
                color=(0.16, 0.18, 0.22),
            )
            y2 += h + 6.0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path), garbage=3, deflate=True)
    doc.close()


# ---------------------------------------------------------------------------
# 4. 仿真微服务结构化日志生成器（5,400 行，覆盖 6 类故障）
# ---------------------------------------------------------------------------

def _generate_incident_logs(output_path: Path, total_lines: int = 5400) -> int:
    rng = random.Random(20260401)
    base_ts = datetime(2026, 4, 1, 8, 0, 0, tzinfo=timezone.utc)
    services = [
        ("api-gateway", ["gw-node-01", "gw-node-02", "gw-node-03"]),
        ("order-service", ["order-pod-a1", "order-pod-a2", "order-pod-a3"]),
        ("inventory-service", ["inv-pod-b1", "inv-pod-b2"]),
        ("payment-gateway", ["pay-pod-c1", "pay-pod-c2"]),
        ("report-worker", ["rpt-pod-d1", "rpt-pod-d2"]),
        ("notification-consumer", ["ntf-pod-e1", "ntf-pod-e2", "ntf-pod-e3"]),
    ]

    # 6 个典型故障时间窗（分钟偏移）
    incident_windows = [
        (30, 55, "order-service", "ERR-2001", "ERROR", "HikariPool-1 - Connection is not available, request timed out after 3000ms (active=32/32)", (3100, 6200)),
        (90, 110, "inventory-service", "ERR-3002", "ERROR", "Redis hotkey sku:hot:9001 cache miss storm (>8200 QPS), fallback DB lock contention", (1200, 3400)),
        (150, 175, "payment-gateway", "ERR-4003", "ERROR", "Downstream bank channel read timeout >3500ms, circuit breaker switched to OPEN", (3600, 8500)),
        (210, 230, "report-worker", "ERR-5001", "FATAL", "Container memory reached cgroup limit 2Gi during full export, OOMKilled (Exit 137)", (4500, 15000)),
        (270, 290, "api-gateway", "ERR-1005", "ERROR", "502 Bad Gateway: upstream group order-canary-v2 has 0 healthy endpoints (config drift)", (15, 180)),
        (330, 360, "notification-consumer", "ERR-6002", "WARN", "CommitFailedException: max.poll.interval.ms (300000ms) exceeded, triggering consumer group rebalance", (1800, 4200)),
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for i in range(total_lines):
            minute_offset = (i * 420.0) / total_lines
            ts = base_ts + timedelta(minutes=minute_offset, milliseconds=rng.randint(0, 999))
            trace_id = f"req_{i:06d}_{rng.randint(1000, 9999)}"

            # 判断是否处于某个故障窗内（约 45% 概率产出故障日志，其余为正常流量）
            matched_window = None
            for win in incident_windows:
                if win[0] <= minute_offset <= win[1]:
                    matched_window = win
                    break

            if matched_window and rng.random() < 0.48:
                _, _, svc, err_code, level, msg, lat_range = matched_window
                host = rng.choice(dict(services)[svc])
                latency = rng.randint(lat_range[0], lat_range[1])
                record = {
                    "timestamp": ts.isoformat(),
                    "service": svc,
                    "level": level,
                    "trace_id": trace_id,
                    "error_code": err_code,
                    "latency_ms": latency,
                    "message": msg,
                    "host": host,
                }
            else:
                svc, hosts = rng.choice(services)
                host = rng.choice(hosts)
                latency = rng.randint(8, 165)
                record = {
                    "timestamp": ts.isoformat(),
                    "service": svc,
                    "level": "INFO",
                    "trace_id": trace_id,
                    "error_code": "OK",
                    "latency_ms": latency,
                    "message": f"Handled request on {svc} successfully",
                    "host": host,
                }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return total_lines


# ---------------------------------------------------------------------------
# 5. SQLite 监控指标库 SQL 与初始化
# ---------------------------------------------------------------------------

def _build_metrics_sql() -> str:
    rng = random.Random(20260402)
    base_ts = datetime(2026, 4, 1, 8, 0, 0, tzinfo=timezone.utc)
    lines: list[str] = [
        "-- OpsAgent Studio 脱敏仿真监控指标库初始化脚本",
        "DROP TABLE IF EXISTS service_metrics;",
        "DROP TABLE IF EXISTS slow_queries;",
        "DROP TABLE IF EXISTS service_topology;",
        "DROP TABLE IF EXISTS deployments;",
        "",
        "CREATE TABLE service_metrics (",
        "    id INTEGER PRIMARY KEY AUTOINCREMENT,",
        "    ts TEXT NOT NULL,",
        "    service TEXT NOT NULL,",
        "    cpu_pct REAL NOT NULL,",
        "    mem_pct REAL NOT NULL,",
        "    gc_pause_ms REAL NOT NULL,",
        "    db_pool_active INTEGER NOT NULL,",
        "    db_pool_max INTEGER NOT NULL,",
        "    http_5xx_rate REAL NOT NULL,",
        "    p99_latency_ms REAL NOT NULL,",
        "    qps REAL NOT NULL",
        ");",
        "",
        "CREATE TABLE slow_queries (",
        "    id INTEGER PRIMARY KEY AUTOINCREMENT,",
        "    ts TEXT NOT NULL,",
        "    service TEXT NOT NULL,",
        "    db_name TEXT NOT NULL,",
        "    query_fingerprint TEXT NOT NULL,",
        "    exec_time_ms REAL NOT NULL,",
        "    rows_examined INTEGER NOT NULL,",
        "    lock_wait_ms REAL NOT NULL",
        ");",
        "",
        "CREATE TABLE service_topology (",
        "    id INTEGER PRIMARY KEY AUTOINCREMENT,",
        "    upstream_service TEXT NOT NULL,",
        "    downstream_service TEXT NOT NULL,",
        "    protocol TEXT NOT NULL,",
        "    timeout_ms INTEGER NOT NULL,",
        "    is_critical INTEGER NOT NULL",
        ");",
        "",
        "CREATE TABLE deployments (",
        "    id INTEGER PRIMARY KEY AUTOINCREMENT,",
        "    deployed_at TEXT NOT NULL,",
        "    service TEXT NOT NULL,",
        "    version TEXT NOT NULL,",
        "    prev_version TEXT NOT NULL,",
        "    operator TEXT NOT NULL,",
        "    change_summary TEXT NOT NULL,",
        "    status TEXT NOT NULL",
        ");",
        "",
        "BEGIN TRANSACTION;",
    ]

    # 拓扑表
    topologies = [
        ("api-gateway", "order-service", "HTTP/2", 10000, 1),
        ("api-gateway", "inventory-service", "HTTP/2", 5000, 1),
        ("order-service", "inventory-service", "gRPC", 2000, 1),
        ("order-service", "payment-gateway", "HTTP/1.1", 4500, 1),
        ("order-service", "order-db", "PostgreSQL", 3000, 1),
        ("inventory-service", "redis-cache", "RESP", 500, 1),
        ("inventory-service", "inventory-db", "PostgreSQL", 3000, 1),
        ("order-service", "kafka-broker", "Kafka", 3000, 0),
        ("kafka-broker", "notification-consumer", "Kafka", 300000, 0),
        ("report-worker", "order-db-ro", "PostgreSQL", 8000, 0),
    ]
    for up, down, proto, timeout_ms, crit in topologies:
        lines.append(
            f"INSERT INTO service_topology (upstream_service, downstream_service, protocol, timeout_ms, is_critical) "
            f"VALUES ('{up}', '{down}', '{proto}', {timeout_ms}, {crit});"
        )

    # 发布记录表
    deployments = [
        ("2026-04-01T08:22:00+00:00", "order-service", "v2.14.0", "v2.13.4", "release-bot", "新增商户多维组合筛选订单接口", "SUCCESS"),
        ("2026-04-01T09:15:00+00:00", "inventory-service", "v1.9.2", "v1.9.1", "ci-bot", "更新大促商品缓存预热任务", "SUCCESS"),
        ("2026-04-01T10:20:00+00:00", "payment-gateway", "v3.4.1", "v3.4.0", "release-bot", "接入新银行渠道证书配置", "SUCCESS"),
        ("2026-04-01T11:25:00+00:00", "report-worker", "v1.5.0", "v1.4.8", "ci-bot", "支持 30 天全量对账明细导出", "SUCCESS"),
        ("2026-04-01T12:28:00+00:00", "api-gateway", "v4.8.3", "v4.8.2", "oncall-eng-a", "下线 order-canary-v2 节点但未归零路由权重", "DRIFT_DETECTED"),
        ("2026-04-01T13:20:00+00:00", "notification-consumer", "v2.3.1", "v2.3.0", "release-bot", "接入营销短信批量推送模板", "SUCCESS"),
    ]
    for dep in deployments:
        lines.append(
            "INSERT INTO deployments (deployed_at, service, version, prev_version, operator, change_summary, status) "
            f"VALUES ('{dep[0]}', '{dep[1]}', '{dep[2]}', '{dep[3]}', '{dep[4]}', '{dep[5]}', '{dep[6]}');"
        )

    # 慢查询表
    slow_queries = [
        ("2026-04-01T08:33:12+00:00", "order-service", "order_db", "SELECT * FROM orders WHERE merchant_id=? AND status=? AND created_at>=? ORDER BY id DESC", 6240.5, 1842000, 410.0),
        ("2026-04-01T08:36:45+00:00", "order-service", "order_db", "SELECT * FROM orders WHERE merchant_id=? AND status=? AND created_at>=? ORDER BY id DESC", 5890.2, 1842500, 520.0),
        ("2026-04-01T09:34:05+00:00", "inventory-service", "inventory_db", "SELECT sku_id, stock FROM sku_inventory WHERE sku_id=? FOR UPDATE", 2410.8, 1, 2180.5),
        ("2026-04-01T09:35:19+00:00", "inventory-service", "inventory_db", "UPDATE sku_inventory SET stock=stock-1 WHERE sku_id=? AND stock>0", 2980.1, 1, 2760.0),
        ("2026-04-01T11:34:10+00:00", "report-worker", "order_db_ro", "SELECT * FROM order_items WHERE created_at BETWEEN ? AND ?", 11250.0, 421000, 12.0),
    ]
    for sq in slow_queries:
        lines.append(
            "INSERT INTO slow_queries (ts, service, db_name, query_fingerprint, exec_time_ms, rows_examined, lock_wait_ms) "
            f"VALUES ('{sq[0]}', '{sq[1]}', '{sq[2]}', '{sq[3]}', {sq[4]}, {sq[5]}, {sq[6]});"
        )

    # 时序指标表：每 5 分钟采样，共 84 个点 × 6 服务 = 504 行
    svc_names = [
        "api-gateway",
        "order-service",
        "inventory-service",
        "payment-gateway",
        "report-worker",
        "notification-consumer",
    ]
    for step in range(84):
        minute = step * 5
        ts = (base_ts + timedelta(minutes=minute)).isoformat()
        for svc in svc_names:
            cpu = round(rng.uniform(18.0, 38.0), 2)
            mem = round(rng.uniform(35.0, 56.0), 2)
            gc = round(rng.uniform(5.0, 22.0), 2)
            pool_max = 32 if svc in ("order-service", "inventory-service") else 16
            pool_act = rng.randint(4, max(6, pool_max // 3))
            err5xx = round(rng.uniform(0.0, 0.04), 4)
            p99 = round(rng.uniform(28.0, 125.0), 2)
            qps = round(rng.uniform(120.0, 480.0), 2)

            if svc == "order-service" and 30 <= minute <= 55:
                cpu, mem, pool_act, err5xx, p99 = 82.4, 71.2, 32, 0.184, 4850.0
            elif svc == "inventory-service" and 90 <= minute <= 110:
                cpu, mem, pool_act, err5xx, p99, qps = 94.5, 76.0, 30, 0.095, 2910.0, 9200.0
            elif svc == "payment-gateway" and 150 <= minute <= 175:
                cpu, mem, err5xx, p99 = 64.0, 68.5, 0.285, 6420.0
            elif svc == "report-worker" and 210 <= minute <= 230:
                cpu, mem, gc, err5xx, p99 = 78.0, 98.6, 890.0, 0.42, 12800.0
            elif svc == "api-gateway" and 270 <= minute <= 290:
                cpu, err5xx, p99 = 49.0, 0.34, 210.0
            elif svc == "notification-consumer" and 330 <= minute <= 360:
                cpu, mem, p99 = 61.5, 69.0, 3850.0

            lines.append(
                "INSERT INTO service_metrics (ts, service, cpu_pct, mem_pct, gc_pause_ms, db_pool_active, db_pool_max, http_5xx_rate, p99_latency_ms, qps) "
                f"VALUES ('{ts}', '{svc}', {cpu}, {mem}, {gc}, {pool_act}, {pool_max}, {err5xx}, {p99}, {qps});"
            )

    lines.append("COMMIT;")
    return "\n".join(lines) + "\n"


def seed_all(settings: Settings | None = None) -> dict[str, Any]:
    """幂等生成全部脱敏运维沙盒资产并返回统计摘要。"""
    cfg = settings or get_settings()
    cfg.runbooks_pdf_dir.mkdir(parents=True, exist_ok=True)
    cfg.runbooks_md_dir.mkdir(parents=True, exist_ok=True)
    cfg.logs_dir.mkdir(parents=True, exist_ok=True)
    cfg.runtime_dir.mkdir(parents=True, exist_ok=True)

    # 1. PDF 运维手册
    pdf_files: list[str] = []
    crosspage_pdfs = 0
    for spec in PDF_SPECS:
        out_pdf = cfg.runbooks_pdf_dir / spec["filename"]
        _generate_single_pdf(out_pdf, spec)
        pdf_files.append(spec["filename"])
        if spec["rows_page2"]:
            crosspage_pdfs += 1

    # 2. Markdown 故障复盘与 SOP
    md_files: list[str] = []
    for fname, content in MD_SPECS.items():
        out_md = cfg.runbooks_md_dir / fname
        out_md.write_text(content.strip() + "\n", encoding="utf-8")
        md_files.append(fname)

    # 3. 仿真日志 JSONL
    log_path = cfg.logs_dir / "app_incidents.jsonl"
    log_lines = _generate_incident_logs(log_path, total_lines=5400)

    # 4. SQLite 监控指标库
    sql_path = cfg.sandbox_dir / "metrics_seed.sql"
    sql_text = _build_metrics_sql()
    sql_path.write_text(sql_text, encoding="utf-8")

    db_path = cfg.metrics_db_path
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(sql_text)
        table_counts: dict[str, int] = {}
        for tbl in ("service_metrics", "slow_queries", "service_topology", "deployments"):
            cur = conn.execute(f"SELECT COUNT(*) FROM {tbl}")
            table_counts[tbl] = int(cur.fetchone()[0])
    finally:
        conn.close()

    return {
        "pdf_count": len(pdf_files),
        "crosspage_pdf_count": crosspage_pdfs,
        "md_count": len(md_files),
        "log_lines": log_lines,
        "sqlite_tables": table_counts,
        "sandbox_dir": str(cfg.sandbox_dir.relative_to(cfg.project_root)),
        "metrics_db": str(cfg.metrics_db_path.relative_to(cfg.project_root)),
    }


def main() -> None:
    stats = seed_all()
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
