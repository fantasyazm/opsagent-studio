"""单元测试：验证 PyMuPDF 跨页表格自动检测、无重复表头延续合并、页码元数据保留及与朴素切块对比。"""

from __future__ import annotations

from pathlib import Path

import pymupdf as fitz
import pytest

from opsagent.config import get_settings
from opsagent.rag_engine.parser import (
    parse_markdown_document,
    parse_pdf_document,
    parse_pdf_naive,
)
from opsagent.sandbox_seed import seed_all


@pytest.fixture(scope="module")
def seeded_pdf_dir() -> Path:
    cfg = get_settings()
    seed_all(cfg)
    return cfg.runbooks_pdf_dir


def test_crosspage_table_merged_with_headers_and_page_span(seeded_pdf_dir: Path) -> None:
    """验证 01_microservice_error_codes.pdf 跨页表格被完整合并且第 2 页行保留表头语义。"""
    pdf_path = seeded_pdf_dir / "01_microservice_error_codes.pdf"
    chunks = parse_pdf_document(pdf_path, "runbooks_pdf/01_microservice_error_codes.pdf", merge_crosspage_tables=True)

    table_chunks = [c for c in chunks if c.is_table]
    assert len(table_chunks) >= 4

    merged_chunks = [c for c in table_chunks if c.metadata.get("merged_crosspage")]
    assert len(merged_chunks) >= 1, "应当识别并合并第 1 页至第 2 页的跨页连续表格"

    # 验证页码范围跨第 1 页到第 2 页
    sample = merged_chunks[0]
    assert sample.page_start == 1
    assert sample.page_end == 2
    assert 2 in sample.metadata.get("continuation_pages", [])

    # 验证第 2 页延续行（如 ERR-6002 / ERR-5001）所在子块中依然自动携带第 1 页完整表头
    err6002_chunks = [c for c in merged_chunks if "ERR-6002" in c.content]
    assert len(err6002_chunks) == 1
    child_md = err6002_chunks[0].content
    assert "错误码" in child_md
    assert "所属模块" in child_md
    assert "标准处置动作" in child_md
    assert "notification-consumer" in child_md

    # 父块包含第 1 页与第 2 页全量行
    parent_md = err6002_chunks[0].parent_content
    assert "ERR-1001" in parent_md
    assert "ERR-2001" in parent_md
    assert "ERR-6004" in parent_md


def test_multiple_sandbox_pdfs_contain_real_crosspage_tables(seeded_pdf_dir: Path) -> None:
    """验证沙盒中至少有 3 份以上 PDF 真实触发跨页表格合并。"""
    crosspage_docs: list[str] = []
    for pdf_path in sorted(seeded_pdf_dir.glob("*.pdf")):
        chunks = parse_pdf_document(pdf_path, f"runbooks_pdf/{pdf_path.name}", merge_crosspage_tables=True)
        if any(c.is_table and c.metadata.get("merged_crosspage") for c in chunks):
            crosspage_docs.append(pdf_path.name)

    assert len(crosspage_docs) >= 3, f"跨页表格 PDF 数量不足 3 份，实际：{crosspage_docs}"


def test_naive_page_split_loses_table_headers_on_page2(seeded_pdf_dir: Path) -> None:
    """对比朴素按页切分：第 2 页切块确实丢失第 1 页表头，而跨页合并解析器保留表头并还原长参数名。"""
    pdf_path = seeded_pdf_dir / "02_db_connection_pool_tuning.pdf"
    naive_chunks = parse_pdf_naive(pdf_path, "runbooks_pdf/02_db_connection_pool_tuning.pdf")
    page2_naive = [c for c in naive_chunks if c.page_start == 2 and "statement_timeout" in c.content]
    assert len(page2_naive) >= 1
    # 朴素按页切分的第 2 页不包含第 1 页表头“参数名称 / 生产推荐值 / 变更生效方式”
    assert "生产推荐值" not in page2_naive[0].content
    assert "变更生效方式" not in page2_naive[0].content

    enhanced_chunks = parse_pdf_document(
        pdf_path, "runbooks_pdf/02_db_connection_pool_tuning.pdf", merge_crosspage_tables=True
    )
    page2_enhanced = [
        c for c in enhanced_chunks if c.is_table and "idle_in_transaction_session_timeout" in c.content
    ]
    assert len(page2_enhanced) == 1
    assert page2_enhanced[0].page_start == 1
    assert page2_enhanced[0].page_end == 2
    assert "生产推荐值" in page2_enhanced[0].content
    assert "变更生效方式" in page2_enhanced[0].content


def _draw_simple_table(
    page: fitz.Page,
    *,
    x0: float,
    y0: float,
    col_widths: list[float],
    row_height: float,
    rows: list[list[str]],
) -> float:
    """在 PyMuPDF 页面绘制带完整网格线的合成表格，返回表格底边 y 坐标。"""
    total_w = sum(col_widths)
    total_h = row_height * len(rows)
    # 横线
    for r in range(len(rows) + 1):
        y = y0 + r * row_height
        page.draw_line((x0, y), (x0 + total_w, y), color=(0, 0, 0), width=0.8)
    # 竖线
    x = x0
    for cw in [*col_widths, 0.0]:
        page.draw_line((x, y0), (x, y0 + total_h), color=(0, 0, 0), width=0.8)
        x += cw
    # 单元格文本
    for r_idx, row in enumerate(rows):
        cx = x0
        for c_idx, cell in enumerate(row):
            rect = fitz.Rect(cx + 3, y0 + r_idx * row_height + 2, cx + col_widths[c_idx] - 3, y0 + (r_idx + 1) * row_height - 2)
            page.insert_textbox(rect, cell, fontsize=9, fontname="helv")
            cx += col_widths[c_idx]
    return y0 + total_h


def test_crosspage_bottom_edge_guard_prevents_false_merge(tmp_path: Path) -> None:
    """验证 Minor-4：第 1 页表格未触及页面下半区且下方存在正文时，不与第 2 页新表误合并。"""
    pdf_path = tmp_path / "non_crosspage_two_tables.pdf"
    doc = fitz.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((30, 50), "Service Timeout Guide", fontsize=13, fontname="helv")
    p1.insert_text((30, 72), "Table 1 Service A Parameters", fontsize=10, fontname="helv")
    y_end = _draw_simple_table(
        p1,
        x0=30,
        y0=85,
        col_widths=[160, 160, 160],
        row_height=26,
        rows=[
            ["Key", "Value", "Note"],
            ["connect_timeout", "1000ms", "gateway"],
            ["read_timeout", "3500ms", "gateway"],
        ],
    )
    # 第 1 页表格下方存在显著正文段落，且底边远未接近页面底边
    p1.insert_text((30, y_end + 36), "Additional explanatory paragraph after table 1 on page 1.", fontsize=10, fontname="helv")

    p2 = doc.new_page(width=595, height=842)
    _draw_simple_table(
        p2,
        x0=30,
        y0=48,
        col_widths=[160, 160, 160],
        row_height=26,
        rows=[
            ["worker_threads", "32", "batch"],
            ["queue_capacity", "200", "batch"],
        ],
    )
    doc.save(str(pdf_path))
    doc.close()

    chunks = parse_pdf_document(pdf_path, "runbooks_pdf/non_crosspage_two_tables.pdf", merge_crosspage_tables=True)
    table_chunks = [c for c in chunks if c.is_table]
    parent_ids = {c.parent_id for c in table_chunks}
    assert len(parent_ids) == 2, "两张无关表格不应被错误合并为跨页表"
    assert all(not c.metadata.get("merged_crosspage") for c in table_chunks)


def test_same_page_multiple_tables_bind_nearest_caption(tmp_path: Path) -> None:
    """验证 Minor-4：同页存在多张表格时，每张表格各自就近绑定其上方表题而非统一覆盖为最后一个表题。"""
    pdf_path = tmp_path / "same_page_multi_table.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((30, 45), "Resilience Spec", fontsize=13, fontname="helv")
    page.insert_text((30, 78), "Table 1-1 Gateway Timeouts", fontsize=10, fontname="helv")
    y1 = _draw_simple_table(
        page,
        x0=30,
        y0=92,
        col_widths=[160, 160, 160],
        row_height=26,
        rows=[
            ["Item", "Default", "Scope"],
            ["keepalive", "60s", "ingress"],
            ["upstream_read", "3500ms", "ingress"],
        ],
    )
    page.insert_text((30, y1 + 36), "Table 1-2 Retry Policy", fontsize=10, fontname="helv")
    _draw_simple_table(
        page,
        x0=30,
        y0=y1 + 50,
        col_widths=[160, 160, 160],
        row_height=26,
        rows=[
            ["Code", "Retry", "Action"],
            ["ERR-1001", "2", "backoff"],
            ["ERR-1005", "0", "rollback"],
        ],
    )
    doc.save(str(pdf_path))
    doc.close()

    chunks = parse_pdf_document(pdf_path, "runbooks_pdf/same_page_multi_table.pdf", merge_crosspage_tables=True)
    tbl_chunks = [c for c in chunks if c.is_table]
    t1 = [c for c in tbl_chunks if "keepalive" in c.content]
    t2 = [c for c in tbl_chunks if "ERR-1005" in c.content]
    assert len(t1) == 1 and len(t2) == 1
    assert t1[0].section == "Table 1-1 Gateway Timeouts"
    assert t2[0].section == "Table 1-2 Retry Policy"


def test_markdown_table_section_retains_prose_child_chunks_and_multiple_tables(tmp_path: Path) -> None:
    """验证 Minor-4：Markdown 表格节同时产出表格子块与非表格正文子块，且正确拆分同节多张表格。"""
    md_path = tmp_path / "mixed_table_prose.md"
    md_path.write_text(
        "# 混合表格与正文规范\n\n"
        "## 故障分级与限流策略\n"
        "前置说明：发生 P0 告警后须在 5 分钟内拉起应急通道，核心写操作必须走审批门禁。\n\n"
        "| 级别 | 响应 SLA | 升级规则 |\n"
        "| :--- | :--- | :--- |\n"
        "| P0 | 5min | 立即电话通知值班负责人 |\n"
        "| P1 | 15min | 群内告警并创建跟进单 |\n\n"
        "补充约束：回滚完成 60 秒内需核对 5xx 错误率降至 0.1% 以下，并保留现场诊断日志。\n\n"
        "| 动作 | 风险等级 | 审批要求 |\n"
        "| --- | --- | --- |\n"
        "| rollback_release | HIGH | 必须 HITL 审批 |\n"
        "| scale_replicas | MEDIUM | 需值班确认 |\n",
        encoding="utf-8",
    )

    chunks = parse_markdown_document(md_path, "runbooks_md/mixed_table_prose.md", parent_child=True)
    table_chunks = [c for c in chunks if c.is_table]
    prose_chunks = [c for c in chunks if not c.is_table]

    assert len(table_chunks) >= 2
    assert any("P0" in c.content and "响应 SLA" in c.content for c in table_chunks)
    assert any("rollback_release" in c.content and "审批要求" in c.content for c in table_chunks)
    # 确认两张表没有混并到同一个表头下
    assert all(not ("响应 SLA" in c.content and "rollback_release" in c.content) for c in table_chunks)

    # 确认非表格正文说明被完整切分为 md_text 子块而未被 continue 丢弃
    assert len(prose_chunks) >= 1
    joined_prose = "\n".join(c.content for c in prose_chunks)
    assert "5 分钟内拉起应急通道" in joined_prose
    assert "5xx 错误率降至 0.1% 以下" in joined_prose
    assert all(c.metadata.get("chunk_type") == "md_text" for c in prose_chunks)
