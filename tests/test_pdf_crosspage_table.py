"""单元测试：验证 PyMuPDF 跨页表格自动检测、无重复表头延续合并、页码元数据保留及与朴素切块对比。"""

from __future__ import annotations

from pathlib import Path

import pytest

from opsagent.config import get_settings
from opsagent.rag_engine.parser import parse_pdf_document, parse_pdf_naive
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
