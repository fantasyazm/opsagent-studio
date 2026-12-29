"""生成 v2.1 API vs Local 对比评测高清图表（纯英文清晰标注，零隐私泄露）。

用法：
    python -X utf8 -m opsagent.eval.generate_eval_charts
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": "#0F172A",
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#F8FAFC",
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
        }
    )


def generate_metrics_chart(payload: dict[str, Any], out_path: Path) -> None:
    """生成核心质量指标分组柱状对比图（Full System + Dense-Only 双面板）。"""
    _apply_style()
    meta = payload["meta"]
    ls = payload["groups"]["local_full"]["summary"]
    as_ = payload["groups"]["api_full"]["summary"]
    lds = payload["groups"]["local_dense_only"]["summary"]
    ads = payload["groups"]["api_dense_only"]["summary"]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(16.0, 6.5),
        gridspec_kw={"width_ratios": [2.6, 1.0], "wspace": 0.20},
    )

    # Panel 1: Full System Live (24q)
    labels_full = [
        "Recall@5",
        "MRR@5",
        "Faithfulness",
        "Relevancy",
        "Citation\nPrec.",
        "Refusal\nAcc.",
        "Refusal\nF1",
        "Halluc.\n(lower↓)",
    ]
    local_vals = [
        ls["context_recall_at_5"] * 100,
        ls["mrr"] * 100,
        ls["faithfulness"] * 100,
        ls["answer_relevancy"] * 100,
        ls["citation_precision"] * 100,
        ls["refusal_accuracy"] * 100,
        ls["refusal_f1"] * 100,
        ls["hallucination_rate"] * 100,
    ]
    api_vals = [
        as_["context_recall_at_5"] * 100,
        as_["mrr"] * 100,
        as_["faithfulness"] * 100,
        as_["answer_relevancy"] * 100,
        as_["citation_precision"] * 100,
        as_["refusal_accuracy"] * 100,
        as_["refusal_f1"] * 100,
        as_["hallucination_rate"] * 100,
    ]

    x = np.arange(len(labels_full))
    width = 0.37
    gap = 0.03
    c_local = "#64748B"
    c_api = "#0284C7"

    bars1 = ax1.bar(
        x - width / 2 - gap / 2,
        local_vals,
        width,
        label="Local Baseline (local-hash-512 + local-rerank)",
        color=c_local,
        edgecolor="#475569",
        linewidth=0.6,
        zorder=3,
    )
    bars2 = ax1.bar(
        x + width / 2 + gap / 2,
        api_vals,
        width,
        label=f"API Backend ({meta['api_embedding_model']} {meta['api_embedding_dim']}d + {meta['api_rerank_model']})",
        color=c_api,
        edgecolor="#0369A1",
        linewidth=0.6,
        zorder=3,
    )

    ax1.set_title("A. Full System Live End-to-End Quality (n=24)", pad=12)
    ax1.set_ylabel("Score (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_full, fontsize=9.2)
    ax1.set_ylim(0, 118)
    ax1.set_yticks(range(0, 101, 20))
    ax1.grid(axis="y", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for b in bars1:
        h = b.get_height()
        ax1.text(
            b.get_x() + b.get_width() / 2 - 0.02,
            h + 1.5,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#334155",
            rotation=0,
        )
    for b in bars2:
        h = b.get_height()
        ax1.text(
            b.get_x() + b.get_width() / 2 + 0.02,
            h + 1.5,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#0369A1",
            rotation=0,
        )

    # Panel 2: Dense-Only Retrieval Ablation (no BM25)
    labels_dense = ["Dense\nRecall@5", "Dense\nMRR@5"]
    ld_vals = [lds["context_recall_at_5"] * 100, lds["mrr"] * 100]
    ad_vals = [ads["context_recall_at_5"] * 100, ads["mrr"] * 100]
    x2 = np.arange(len(labels_dense))
    w2 = 0.34

    b2_1 = ax2.bar(
        x2 - w2 / 2,
        ld_vals,
        w2,
        color=c_local,
        edgecolor="#475569",
        linewidth=0.6,
        zorder=3,
    )
    b2_2 = ax2.bar(
        x2 + w2 / 2,
        ad_vals,
        w2,
        color="#0D9488",
        edgecolor="#0F766E",
        linewidth=0.6,
        label=f"API Dense ({meta['api_embedding_model']})",
        zorder=3,
    )
    ax2.set_title("B. Dense-Only Ablation (No BM25)", pad=12)
    ax2.set_ylabel("Retrieval Score (%)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_dense, fontsize=9.5)
    ax2.set_ylim(0, 118)
    ax2.set_yticks(range(0, 101, 20))
    ax2.grid(axis="y", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for b in b2_1:
        h = b.get_height()
        ax2.text(
            b.get_x() + b.get_width() / 2,
            h + 1.5,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#334155",
        )
    for b in b2_2:
        h = b.get_height()
        ax2.text(
            b.get_x() + b.get_width() / 2,
            h + 1.5,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#0F766E",
        )

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    fig.legend(
        handles1 + handles2,
        labels1 + labels2,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.915),
        ncol=3,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=8.8,
    )

    fig.suptitle(
        "OpsAgent Studio v2.1: RAG Quality Comparison — API vs Local Backends",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )
    fig.text(
        0.5,
        0.02,
        (
            f"LLM: {meta['llm_model']} | Sample: {meta['total_questions']} stratified queries "
            f"(18 answerable + 6 unanswerable) | Rerank Degraded: Local={ls['rerank_degraded_count']}, "
            f"API={as_['rerank_degraded_count']} | API Errors: {as_['api_errors']}"
        ),
        ha="center",
        fontsize=8.6,
        color="#475569",
    )

    fig.subplots_adjust(top=0.79, bottom=0.14, left=0.055, right=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def generate_latency_chart(payload: dict[str, Any], out_path: Path) -> None:
    """生成 P50/P95 延迟拆解与 24 题延迟分布对比图。"""
    _apply_style()
    meta = payload["meta"]
    local_grp = payload["groups"]["local_full"]
    api_grp = payload["groups"]["api_full"]
    ls = local_grp["summary"]
    as_ = api_grp["summary"]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(14.2, 6.0),
        gridspec_kw={"width_ratios": [1.3, 1.1], "wspace": 0.24},
    )

    # Panel 1: P50 / P95 Latency Breakdown
    stage_labels = [
        "Retrieval+\nRerank P50",
        "Retrieval+\nRerank P95",
        "End-to-End\nP50",
        "End-to-End\nP95",
    ]
    local_lat = [
        ls["retrieval_plus_rerank_p50_ms"],
        ls["retrieval_plus_rerank_p95_ms"],
        ls["latency_p50_ms"],
        ls["latency_p95_ms"],
    ]
    api_lat = [
        as_["retrieval_plus_rerank_p50_ms"],
        as_["retrieval_plus_rerank_p95_ms"],
        as_["latency_p50_ms"],
        as_["latency_p95_ms"],
    ]

    x = np.arange(len(stage_labels))
    w = 0.36
    b1 = ax1.bar(
        x - w / 2,
        local_lat,
        w,
        label="Local Baseline",
        color="#64748B",
        edgecolor="#475569",
        linewidth=0.6,
        zorder=3,
    )
    b2 = ax1.bar(
        x + w / 2,
        api_lat,
        w,
        label=f"API Backend ({meta['api_embedding_model']} + {meta['api_rerank_model']})",
        color="#0284C7",
        edgecolor="#0369A1",
        linewidth=0.6,
        zorder=3,
    )

    max_y1 = max(local_lat + api_lat + [1000.0]) * 1.18
    ax1.set_title("A. Stage & End-to-End Latency Percentiles (ms)", pad=12)
    ax1.set_ylabel("Latency (ms)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(stage_labels, fontsize=9.3)
    ax1.set_ylim(0, max_y1)
    ax1.grid(axis="y", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for b in b1:
        h = b.get_height()
        txt = f"{h:.1f}" if h < 100 else f"{h:.0f}"
        ax1.text(
            b.get_x() + b.get_width() / 2,
            h + max_y1 * 0.015,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.3,
            color="#334155",
        )
    for b in b2:
        h = b.get_height()
        txt = f"{h:.1f}" if h < 100 else f"{h:.0f}"
        ax1.text(
            b.get_x() + b.get_width() / 2,
            h + max_y1 * 0.015,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#0369A1",
        )

    # Panel 2: Per-Query End-to-End Latency Distribution (Boxplot + Jitter)
    local_recs = local_grp["records"]
    api_recs = api_grp["records"]
    local_all = [float(r["latency_ms"]) for r in local_recs]
    api_all = [float(r["latency_ms"]) for r in api_recs]

    bp = ax2.boxplot(
        [local_all, api_all],
        positions=[1, 2],
        widths=0.38,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#0F172A", "linewidth": 1.8},
        whiskerprops={"color": "#64748B", "linewidth": 1.1},
        capprops={"color": "#64748B", "linewidth": 1.1},
        zorder=2,
    )
    bp["boxes"][0].set(facecolor="#CBD5E1", edgecolor="#475569", alpha=0.75)
    bp["boxes"][1].set(facecolor="#BAE6FD", edgecolor="#0369A1", alpha=0.75)

    rng = np.random.default_rng(42)
    for pos, recs in ((1, local_recs), (2, api_recs)):
        ans_pts = [float(r["latency_ms"]) for r in recs if not r["refused"]]
        ref_pts = [float(r["latency_ms"]) for r in recs if r["refused"]]
        if ans_pts:
            jitter = rng.uniform(-0.11, 0.11, size=len(ans_pts))
            ax2.scatter(
                np.full(len(ans_pts), pos) + jitter,
                ans_pts,
                color="#0284C7",
                edgecolor="#FFFFFF",
                linewidth=0.5,
                s=34,
                alpha=0.9,
                label="Answered (LLM invoked)" if pos == 1 else None,
                zorder=4,
            )
        if ref_pts:
            jitter_r = rng.uniform(-0.11, 0.11, size=len(ref_pts))
            ax2.scatter(
                np.full(len(ref_pts), pos) + jitter_r,
                ref_pts,
                color="#D97706",
                marker="D",
                edgecolor="#FFFFFF",
                linewidth=0.5,
                s=34,
                alpha=0.92,
                label="Refused (short-circuit)" if pos == 1 else None,
                zorder=5,
            )

    max_y2 = max(local_all + api_all + [1000.0]) * 1.16
    ax2.set_title("B. Per-Query End-to-End Distribution (n=24)", pad=12)
    ax2.set_ylabel("End-to-End Latency (ms)")
    ax2.set_xticks([1, 2])
    ax2.set_xticklabels(["Local Baseline\n(Full System)", "API Backend\n(Full System)"], fontsize=9.5)
    ax2.set_ylim(-max_y2 * 0.03, max_y2)
    ax2.grid(axis="y", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.4)

    handles1, labels1 = ax1.get_legend_handles_labels()
    fig.legend(
        handles1,
        labels1,
        loc="upper center",
        bbox_to_anchor=(0.31, 0.91),
        ncol=2,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=8.8,
    )

    fig.suptitle(
        "OpsAgent Studio v2.1: RAG Latency Breakdown & Per-Query Distribution",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )
    fig.text(
        0.5,
        0.02,
        (
            f"LLM: {meta['llm_model']} | Index Build: Local={ls['index_build_ms']:.1f}ms vs "
            f"API={as_['index_build_ms']:.1f}ms (cached locally after ingest) | "
            f"Refused queries bypass LLM generation"
        ),
        ha="center",
        fontsize=8.6,
        color="#475569",
    )

    fig.subplots_adjust(top=0.79, bottom=0.14, left=0.065, right=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate HD API vs Local comparison charts.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("reports/eval_rag_api_vs_local.json"),
        help="输入评测结果 JSON 路径",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("docs/charts"),
        help="输出图表目录",
    )
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    metrics_path = args.out_dir / "rag_api_vs_local_metrics.png"
    latency_path = args.out_dir / "rag_api_vs_local_latency.png"
    generate_metrics_chart(payload, metrics_path)
    generate_latency_chart(payload, latency_path)
    print(f"Charts generated: {metrics_path.as_posix()}, {latency_path.as_posix()}")


if __name__ == "__main__":
    main()
