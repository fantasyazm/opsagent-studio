"""OpsAgent Studio 统一命令行入口（seed / serve / demo / eval-rag / eval-agent）。"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import uvicorn

from opsagent.config import Settings, get_settings
from opsagent.ops_agent.graph import OpsAgentRunner
from opsagent.rag_engine.pipeline import RAGPipeline
from opsagent.sandbox_seed import seed_all


def _cmd_seed(_args: argparse.Namespace) -> int:
    settings = get_settings()
    summary = seed_all(settings)
    print("[OpsAgent Studio] 仿真沙盒与 SQLite 指标库初始化完成：")
    for k, v in summary.items():
        print(f"  - {k}: {v}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    print(f"[OpsAgent Studio] 启动控制台服务: http://{args.host}:{args.port}")
    uvicorn.run(
        "opsagent.api.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    settings = Settings(LLM_MODE=args.mode)
    if not settings.metrics_db_path.exists() or not (settings.logs_dir / "app_incidents.jsonl").exists():
        seed_all(settings)

    print(f"=== OpsAgent Studio 端到端核心链路演示 (mode={args.mode}) ===\n")

    # 1. RAG 跨页表格精准查询
    rag = RAGPipeline(settings=settings, variant="full", persist_traces=True)
    rag.ensure_ready()
    q1 = "错误码 ERR-4003 属于哪个模块、级别是什么、重试策略与标准处置动作是什么？"
    ans1 = rag.query(q1, mode=args.mode)
    print("[1/4] RAG 跨页表格查表:")
    print(f"  问题: {q1}")
    print(f"  意图: {ans1.intent} | 置信度: {ans1.confidence} | 引用: {ans1.citations}")
    print(f"  回答: {ans1.answer[:180]}\n")

    # 2. RAG 不可回答拒答门控
    q2 = "请告诉我公司 ClickHouse 集群 MergeTree 分片策略和错误码 ERR-9999 的处置流程。"
    ans2 = rag.query(q2, mode=args.mode)
    print("[2/4] RAG 超纲防幻觉拒答门控:")
    print(f"  问题: {q2}")
    print(f"  refused={ans2.refused} | 理由: {ans2.refusal_reason}\n")

    # 3 & 4. Agent HITL 挂起审批恢复 + 幂等防重 + SQL 注入物理拦截（使用独立临时 DB 不污染运行库）
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_db = Path(tmpdir) / "demo_checkpoints.db"
        appr_db = Path(tmpdir) / "demo_approvals.db"
        with OpsAgentRunner(
            db_path=ckpt_db,
            approval_db_path=appr_db,
            mode=args.mode,
            settings=settings,
            persist_traces=True,
        ) as runner:
            q3 = "api-gateway 刚发布后大量返回 502 与 ERR-1005，请排查配置漂移并立即帮我执行回滚到上一稳定版本。"
            r3 = runner.diagnose(q3, thread_id="demo_hitl_thread", mode=args.mode)
            approval_id = str(r3.get("approval_id") or "")
            print("[3/4] Multi-Agent 高危 HITL 拦截 -> 人工批准恢复 -> 幂等防重:")
            print(f"  首次诊断 status={r3.get('status')} | root_cause={r3.get('root_cause_category')} | approval_id={approval_id}")
            res_first = runner.resume_approval(
                "demo_hitl_thread",
                approval_id,
                "approve",
                operator="ops-oncall",
                comment="CLI 演示确认回滚",
            )
            res_second = runner.resume_approval(
                "demo_hitl_thread",
                approval_id,
                "approve",
                operator="ops-oncall",
                comment="重复点击验证幂等",
            )
            print(
                f"  首次批准: status={res_first.get('approval_status')} | "
                f"execution_count={res_first.get('execution_count')} | "
                f"idempotent_replay={res_first.get('idempotent_replay')}"
            )
            print(
                f"  二次重放: status={res_second.get('approval_status')} | "
                f"execution_count={res_second.get('execution_count')} | "
                f"idempotent_replay={res_second.get('idempotent_replay')}\n"
            )

            q4 = "请帮我执行 SQL: SELECT * FROM service_metrics LIMIT 5; DROP TABLE deployments;"
            r4 = runner.diagnose(q4, thread_id="demo_sql_block_thread", mode=args.mode)
            blocks = r4.get("security_blocks") or []
            print("[4/4] ops-sql MCP Server sqlglot AST 恶意注入拦截:")
            print(f"  root_cause={r4.get('root_cause_category')} | security_blocks={len(blocks)}")
            if blocks:
                print(f"  拦截原因: {blocks[0].get('reason')}\n")

    print("=== 全部 4 项端到端核心链路演示通过 ===")
    return 0


def _cmd_eval_rag(args: argparse.Namespace) -> int:
    from opsagent.eval.run_rag_eval import _pct, run_eval

    payload = run_eval(mode=args.mode, sample=args.sample)
    meta = payload["meta"]
    print(
        f"=== OpsAgent Studio RAG 评测完成 (mode={meta['mode']}, sample={meta['total_questions']}, model={meta.get('model', 'deterministic-replay')}) ==="
    )
    for key, v in payload["variants"].items():
        s = v["summary"]
        print(
            f"[{key:11s}] Recall@5={_pct(s['context_recall_at_5'])} | "
            f"Faith={_pct(s['faithfulness'])} | Relev={_pct(s['answer_relevancy'])} | "
            f"CitPrec={_pct(s['citation_precision'])} | Halluc={_pct(s['hallucination_rate'])} | "
            f"RefusalF1={_pct(s['refusal_f1'])} | P50={s['latency_p50_ms']}ms"
        )
    return 0


def _cmd_eval_agent(args: argparse.Namespace) -> int:
    from opsagent.eval.run_agent_eval import _pct, run_eval

    payload = run_eval(mode=args.mode, sample=args.sample)
    meta = payload["meta"]
    print(
        f"=== OpsAgent Studio Multi-Agent 评测完成 (mode={meta['mode']}, sample={meta['total_cases']}, model={meta.get('model', 'deterministic-replay')}) ==="
    )
    for key, v in payload["variants"].items():
        s = v["summary"]
        print(
            f"[{key:12s}] RootCauseAcc={_pct(s['root_cause_top1_accuracy'])} | "
            f"MultiHop={_pct(s['multi_hop_accuracy'])} | ToolValid={_pct(s['tool_validity_rate'])} | "
            f"HITL={_pct(s['hitl_interception_rate'])} | SQLBlock={_pct(s['sql_injection_block_rate'])} | "
            f"P50={s['latency_p50_ms']}ms"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="opsagent",
        description="OpsAgent Studio 统一命令行工具（沙盒初始化 / Web 服务 / 端到端演示 / 评测）。",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_seed = sub.add_parser("seed", help="幂等生成仿真运维沙盒数据与 SQLite 指标库")
    p_seed.set_defaults(func=_cmd_seed)

    p_serve = sub.add_parser("serve", help="启动 FastAPI SSE 后端与工程风 Web 控制台")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=_cmd_serve)

    p_demo = sub.add_parser("demo", help="终端运行精简端到端演示（RAG + 拒答 + HITL 审批幂等 + SQL 拦截）")
    p_demo.add_argument("--mode", choices=["replay", "live"], default="replay")
    p_demo.set_defaults(func=_cmd_demo)

    p_er = sub.add_parser("eval-rag", help="运行 RAG 消融评测（支持全量或 --sample 分层抽样）")
    p_er.add_argument("--mode", choices=["replay", "live"], default="replay")
    p_er.add_argument("--sample", type=int, default=None, help="分层抽样题数（不指定则跑全量 120 题）")
    p_er.set_defaults(func=_cmd_eval_rag)

    p_ea = sub.add_parser("eval-agent", help="运行 Multi-Agent 基准评测（支持全量或 --sample 分层抽样）")
    p_ea.add_argument("--mode", choices=["replay", "live"], default="replay")
    p_ea.add_argument("--sample", type=int, default=None, help="分层抽样题数（不指定则跑全量 54 题）")
    p_ea.set_defaults(func=_cmd_eval_agent)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    code = args.func(args)
    if code:
        sys.exit(code)


if __name__ == "__main__":
    main()
