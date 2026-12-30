"""PDF 跨页表格合并解析器 + Markdown 解析器 + Parent-Child 父子分块器。"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import pymupdf as fitz  # PyMuPDF

from opsagent.core.schemas import DocumentChunk

HEADER_HINT_KEYWORDS = (
    "错误码", "参数名称", "参数/策略项", "异常状态", "控制维度", "配置项",
    "所属模块", "所属组件", "适用集群", "判定依据", "作用端", "服务名称",
    "风险等级", "级别", "推荐", "标准处置", "标准配置", "触发红线",
)

PAGE_CHROME_RE = re.compile(
    r"^(?:第\s*\d+\s*(?:/\s*\d+\s*)?页|page\s*\d+(?:\s*(?:of|/)\s*\d+)?|[-–—]?\s*\d+(?:\s*/\s*\d+)?\s*[-–—]?)$",
    re.IGNORECASE,
)
TABLE_CAPTION_RE = re.compile(
    r"^(?:表\s*\d+(?:[-.\u2014]\d+)*|表\s+\S+|表[\u4e00-\u9fff]|Table\s+\d+)",
    re.IGNORECASE,
)
MD_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")
_BROKEN_IDENT_RE = re.compile(r"([A-Za-z0-9_\-\.])\n+([A-Za-z0-9_\-\.])")
_MULTI_WS_RE = re.compile(r"\s+")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_MD_H1_RE = re.compile(r"^#\s+(.+)$", flags=re.MULTILINE)
_MD_H2_RE = re.compile(r"^##\s+(.+)$")
_MD_H2_PREFIX_RE = re.compile(r"^##\s+")


def _is_page_chrome(text: str) -> bool:
    return bool(PAGE_CHROME_RE.match((text or "").strip()))


def _is_table_caption(text: str) -> bool:
    return bool(TABLE_CAPTION_RE.match((text or "").strip()))


def _split_md_tables_and_prose(
    sec_body: str,
) -> tuple[list[tuple[str, str, list[str]]], list[str]]:
    """从 Markdown 节中分离连续表格块与非表格正文行，避免表格节丢弃说明正文或混并多表。"""
    lines = sec_body.splitlines()
    tables: list[tuple[str, str, list[str]]] = []
    prose_lines: list[str] = []

    i = 0
    n = len(lines)
    while i < n:
        cur = lines[i].strip()
        if (
            i + 1 < n
            and "|" in cur
            and MD_TABLE_SEP_RE.match(lines[i + 1].strip())
        ):
            hdr_line = lines[i].strip()
            sep_line = lines[i + 1].strip()
            j = i + 2
            data_lines: list[str] = []
            while j < n and lines[j].strip().startswith("|"):
                data_lines.append(lines[j].strip())
                j += 1
            tables.append((hdr_line, sep_line, data_lines))
            i = j
            continue
        prose_lines.append(lines[i])
        i += 1
    return tables, prose_lines


def _clean_cell(val: Any) -> str:
    if val is None:
        return ""
    text = str(val).replace("\r", "")
    # 修复 PDF 窄列折行把英文标识/错误码/参数名拆断的问题（如 ERR-600\n2 -> ERR-6002）
    text = _BROKEN_IDENT_RE.sub(r"\1\2", text)
    text = text.replace("\n", " ")
    return _MULTI_WS_RE.sub(" ", text).strip()


def _normalize_table_rows(raw_rows: list[list[Any]]) -> list[list[str]]:
    cleaned: list[list[str]] = []
    for row in raw_rows:
        cells = [_clean_cell(c) for c in row]
        if any(cells):
            cleaned.append(cells)
    return cleaned


def _looks_like_header_row(row: list[str]) -> bool:
    joined = " ".join(row)
    hits = sum(1 for kw in HEADER_HINT_KEYWORDS if kw in joined)
    return hits >= 2


def _rows_to_markdown(headers: list[str], data_rows: list[list[str]]) -> str:
    col_n = len(headers)
    norm_rows = []
    for r in data_rows:
        padded = list(r[:col_n]) + [""] * max(0, col_n - len(r))
        norm_rows.append(padded)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * col_n) + " |",
    ]
    for r in norm_rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _make_id(prefix: str, key: str) -> str:
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
    return f"{prefix}_{digest}"


def _rects_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0)


def _split_text_windows(text: str, chunk_size: int = 260, overlap: int = 45) -> list[str]:
    clean = _MULTI_NL_RE.sub("\n\n", text).strip()
    if not clean:
        return []
    if len(clean) <= chunk_size:
        return [clean]
    parts: list[str] = []
    start = 0
    while start < len(clean):
        end = min(len(clean), start + chunk_size)
        # 尝试在换行或句号处自然断开
        if end < len(clean):
            for sep in ("\n", "。", "；", " "):
                pos = clean.rfind(sep, start + chunk_size // 2, end)
                if pos > start:
                    end = pos + 1
                    break
        segment = clean[start:end].strip()
        if segment:
            parts.append(segment)
        if end >= len(clean):
            break
        start = max(end - overlap, start + 1)
    return parts


def parse_pdf_document(
    pdf_path: Path,
    source_file: str,
    *,
    merge_crosspage_tables: bool = True,
    child_rows_per_chunk: int = 2,
) -> list[DocumentChunk]:
    """解析 PDF 文档：PyMuPDF `find_tables()` 检测表格，自动合并跨页无重复表头表格，并生成 Parent-Child 分块。"""
    doc = fitz.open(str(pdf_path))
    doc_id = pdf_path.stem
    doc_title = doc_id

    page_text_records: list[dict[str, Any]] = []
    merged_tables: list[dict[str, Any]] = []
    pending_table: dict[str, Any] | None = None

    try:
        for p_idx in range(len(doc)):
            page = doc[p_idx]
            page_num = p_idx + 1
            page_h = float(page.rect.height)

            finder = page.find_tables()
            tables = list(getattr(finder, "tables", []) or [])
            tables.sort(key=lambda t: t.bbox[1])
            table_bboxes = [tuple(float(v) for v in t.bbox) for t in tables]

            # 抽取非表格正文块（保留 y0/y1 坐标用于同页多表标题就近关联与跨页底边/顶边判定）
            raw_blocks = page.get_text("blocks")
            non_table_blocks: list[tuple[float, float, str]] = []
            for blk in raw_blocks:
                bx0, by0, bx1, by1, btext = blk[0], blk[1], blk[2], blk[3], blk[4]
                if not isinstance(btext, str) or not btext.strip():
                    continue
                if any(_rects_overlap((bx0, by0, bx1, by1), tb) for tb in table_bboxes):
                    continue
                btext_fixed = _BROKEN_IDENT_RE.sub(r"\1\2", btext.replace("\r", ""))
                clean_txt = _MULTI_WS_RE.sub(" ", btext_fixed).strip()
                if clean_txt:
                    non_table_blocks.append((float(by0), float(by1), clean_txt))
            non_table_blocks.sort(key=lambda x: x[0])

            if page_num == 1 and non_table_blocks:
                doc_title = non_table_blocks[0][2]

            if non_table_blocks:
                page_text_records.append(
                    {
                        "page": page_num,
                        "section": doc_title if page_num == 1 else f"{doc_title}（第 {page_num} 页说明）",
                        "text": "\n".join(txt for _, _, txt in non_table_blocks),
                    }
                )

            # 处理表格及跨页延续检测
            for t_idx, tbl in enumerate(tables):
                rows = _normalize_table_rows(tbl.extract() or [])
                if not rows:
                    continue
                bbox = tuple(float(v) for v in tbl.bbox)
                col_count = len(rows[0])
                prev_tbl_bottom = float(tables[t_idx - 1].bbox[3]) if t_idx > 0 else 0.0

                # 同页多表标题就近关联：仅在上一张表底边与当前表顶边之间选取最靠近当前表的表题
                caption_candidates = [
                    (ly0, txt)
                    for ly0, _ly1, txt in non_table_blocks
                    if prev_tbl_bottom - 2.0 <= ly0 <= bbox[1] + 2.0 and _is_table_caption(txt)
                ]
                if caption_candidates:
                    table_title_hint = caption_candidates[-1][1]
                elif len(tables) > 1:
                    table_title_hint = f"{doc_title} - 表格 {t_idx + 1}"
                else:
                    table_title_hint = f"{doc_title} - 表格"

                # 检查当前表上方是否存在非页眉/页码正文或新表题（若有则说明不是跨页无缝延续表）
                has_leading_body_text = any(
                    not _is_page_chrome(txt)
                    for _ly0, ly1, txt in non_table_blocks
                    if ly1 <= bbox[1] + 2.0
                )
                # 检查当前表下方是否存在非页脚/页码正文或同页后续表格（用于下一张表的底边判定）
                has_trailing_body_text = (t_idx < len(tables) - 1) or any(
                    not _is_page_chrome(txt)
                    for ly0, _ly1, txt in non_table_blocks
                    if ly0 >= bbox[3] - 2.0
                )

                is_near_top = bbox[1] < page_h * 0.35
                prev_reached_lower_half = (
                    pending_table is not None
                    and pending_table["last_bbox"][3] >= pending_table["last_page_height"] * 0.50
                )
                prev_no_trailing_text = (
                    pending_table is not None and not pending_table["has_trailing_text"]
                )
                can_merge = (
                    merge_crosspage_tables
                    and pending_table is not None
                    and t_idx == 0
                    and page_num == pending_table["page_end"] + 1
                    and is_near_top
                    and prev_reached_lower_half
                    and prev_no_trailing_text
                    and not has_leading_body_text
                    and col_count == len(pending_table["headers"])
                )

                if can_merge:
                    # 若第 2 页重复了相同表头则去重，否则整段作为数据延续行直接拼接
                    if rows[0] == pending_table["headers"]:
                        append_rows = rows[1:]
                    elif _looks_like_header_row(rows[0]):
                        # 看起来是一张全新表格而非延续表
                        can_merge = False
                        append_rows = []
                    else:
                        append_rows = rows

                    if can_merge:
                        pending_table["rows"].extend(append_rows)
                        pending_table["page_end"] = page_num
                        pending_table["merged_crosspage"] = True
                        pending_table["continuation_pages"].append(page_num)
                        pending_table["last_bbox"] = bbox
                        pending_table["last_page_height"] = page_h
                        pending_table["has_trailing_text"] = has_trailing_body_text
                        continue

                # 若不能与上一张表合并，先收口上一张 pending_table
                if pending_table is not None:
                    merged_tables.append(pending_table)
                    pending_table = None

                headers = rows[0]
                data_rows = rows[1:] if len(rows) > 1 else []
                pending_table = {
                    "doc_title": doc_title,
                    "section": table_title_hint,
                    "headers": headers,
                    "rows": data_rows,
                    "page_start": page_num,
                    "page_end": page_num,
                    "merged_crosspage": False,
                    "continuation_pages": [],
                    "has_header": _looks_like_header_row(headers),
                    "last_bbox": bbox,
                    "last_page_height": page_h,
                    "has_trailing_text": has_trailing_body_text,
                }

            # 如果本页压根没有表格，收口之前的 pending_table
            if not tables and pending_table is not None:
                merged_tables.append(pending_table)
                pending_table = None

        if pending_table is not None:
            merged_tables.append(pending_table)
    finally:
        doc.close()

    chunks: list[DocumentChunk] = []

    # 1) 生成正文 Parent-Child 分块
    for rec in page_text_records:
        parent_text = rec["text"]
        parent_id = _make_id(f"{doc_id}_p{rec['page']}_txt", parent_text[:120])
        sub_windows = _split_text_windows(parent_text, chunk_size=260, overlap=45)
        for idx, sub in enumerate(sub_windows):
            cid = _make_id(f"{doc_id}_p{rec['page']}_c{idx}", f"{parent_id}:{idx}:{sub[:60]}")
            chunks.append(
                DocumentChunk(
                    chunk_id=cid,
                    parent_id=parent_id,
                    doc_id=doc_id,
                    source_file=source_file,
                    page_start=rec["page"],
                    page_end=rec["page"],
                    section=rec["section"],
                    content=sub,
                    parent_content=parent_text,
                    is_table=False,
                    metadata={"doc_title": doc_title, "chunk_type": "pdf_text"},
                )
            )

    # 2) 生成表格 Parent-Child 分块（Parent 为完整跨页合并表，Child 带表头切行以提升检索精度）
    for t_idx, tbl in enumerate(merged_tables):
        headers = tbl["headers"]
        data_rows = tbl["rows"]
        full_md = f"{tbl['section']}\n" + _rows_to_markdown(headers, data_rows)
        parent_id = _make_id(
            f"{doc_id}_tbl{t_idx}_p{tbl['page_start']}to{tbl['page_end']}",
            full_md[:160],
        )

        step = max(1, child_rows_per_chunk)
        if not data_rows:
            cid = _make_id(f"{doc_id}_tbl{t_idx}_c0", parent_id)
            chunks.append(
                DocumentChunk(
                    chunk_id=cid,
                    parent_id=parent_id,
                    doc_id=doc_id,
                    source_file=source_file,
                    page_start=tbl["page_start"],
                    page_end=tbl["page_end"],
                    section=tbl["section"],
                    content=full_md,
                    parent_content=full_md,
                    is_table=True,
                    metadata={
                        "doc_title": tbl["doc_title"],
                        "merged_crosspage": tbl["merged_crosspage"],
                        "headers": headers,
                        "row_count": 0,
                        "has_header": tbl["has_header"],
                    },
                )
            )
            continue

        for start_r in range(0, len(data_rows), step):
            row_slice = data_rows[start_r : start_r + step]
            child_md = f"{tbl['section']}\n" + _rows_to_markdown(headers, row_slice)
            cid = _make_id(
                f"{doc_id}_tbl{t_idx}_r{start_r}",
                f"{parent_id}:{start_r}:{child_md[:80]}",
            )
            chunks.append(
                DocumentChunk(
                    chunk_id=cid,
                    parent_id=parent_id,
                    doc_id=doc_id,
                    source_file=source_file,
                    page_start=tbl["page_start"],
                    page_end=tbl["page_end"],
                    section=tbl["section"],
                    content=child_md,
                    parent_content=full_md,
                    is_table=True,
                    metadata={
                        "doc_title": tbl["doc_title"],
                        "merged_crosspage": tbl["merged_crosspage"],
                        "continuation_pages": tbl["continuation_pages"],
                        "headers": headers,
                        "row_count": len(data_rows),
                        "slice_row_start": start_r,
                        "slice_row_end": start_r + len(row_slice) - 1,
                        "has_header": tbl["has_header"],
                    },
                )
            )

    return chunks


def parse_pdf_naive(
    pdf_path: Path,
    source_file: str,
    *,
    chunk_size: int = 240,
    overlap: int = 25,
) -> list[DocumentChunk]:
    """朴素按页纯文本切块器（用于 Baseline 1 消融对比：不做跨页表格合并与父子扩展）。"""
    doc = fitz.open(str(pdf_path))
    doc_id = pdf_path.stem
    chunks: list[DocumentChunk] = []
    try:
        for p_idx in range(len(doc)):
            page_num = p_idx + 1
            raw_text = doc[p_idx].get_text("text").strip()
            if not raw_text:
                continue
            windows = _split_text_windows(raw_text, chunk_size=chunk_size, overlap=overlap)
            for w_idx, win in enumerate(windows):
                cid = _make_id(f"naive_{doc_id}_p{page_num}_c{w_idx}", f"{source_file}:{page_num}:{w_idx}:{win[:40]}")
                chunks.append(
                    DocumentChunk(
                        chunk_id=cid,
                        parent_id=cid,
                        doc_id=doc_id,
                        source_file=source_file,
                        page_start=page_num,
                        page_end=page_num,
                        section=f"{doc_id} 第 {page_num} 页",
                        content=win,
                        parent_content=win,
                        is_table=False,
                        metadata={"chunk_type": "naive_pdf"},
                    )
                )
    finally:
        doc.close()
    return chunks


def parse_markdown_document(
    md_path: Path,
    source_file: str,
    *,
    parent_child: bool = True,
) -> list[DocumentChunk]:
    """解析 Markdown 文档：保留标题层级、识别内嵌表格并生成 Parent-Child 分块。"""
    text = md_path.read_text(encoding="utf-8").strip()
    doc_id = md_path.stem
    if not text:
        return []

    title_match = _MD_H1_RE.search(text)
    doc_title = title_match.group(1).strip() if title_match else doc_id

    # 按二级标题切分父块
    sections: list[tuple[str, str]] = []
    current_sec = doc_title
    current_lines: list[str] = []
    for line in text.splitlines():
        m2 = _MD_H2_RE.match(line)
        if m2:
            if current_lines:
                sections.append((current_sec, "\n".join(current_lines).strip()))
            current_sec = f"{doc_title} / {m2.group(1).strip()}"
            current_lines = [line]
        else:
            current_lines.append(line)
    if current_lines:
        sections.append((current_sec, "\n".join(current_lines).strip()))

    chunks: list[DocumentChunk] = []
    for s_idx, (sec_name, sec_body) in enumerate(sections):
        if not sec_body:
            continue
        md_tables, prose_lines = _split_md_tables_and_prose(sec_body)
        is_tbl = bool(md_tables)
        parent_content = f"{sec_name}\n{sec_body}"
        parent_id = _make_id(f"{doc_id}_s{s_idx}", parent_content[:120])

        if not parent_child:
            windows = _split_text_windows(sec_body, chunk_size=240, overlap=25)
            for w_idx, win in enumerate(windows):
                cid = _make_id(f"naive_{doc_id}_s{s_idx}_c{w_idx}", f"{sec_name}:{w_idx}:{win[:40]}")
                chunks.append(
                    DocumentChunk(
                        chunk_id=cid,
                        parent_id=cid,
                        doc_id=doc_id,
                        source_file=source_file,
                        page_start=1,
                        page_end=1,
                        section=sec_name,
                        content=win,
                        parent_content=win,
                        is_table=is_tbl,
                        metadata={"chunk_type": "naive_md"},
                    )
                )
            continue

        if md_tables:
            # 1) 每个 Markdown 表格块分别按行切子块并保留表头
            for t_idx, (hdr_line, sep_line, data_lines) in enumerate(md_tables):
                if data_lines:
                    for r_idx in range(0, len(data_lines), 2):
                        sub = "\n".join([sec_name, hdr_line, sep_line, *data_lines[r_idx : r_idx + 2]])
                        cid = _make_id(
                            f"{doc_id}_s{s_idx}_t{t_idx}_r{r_idx}",
                            f"{parent_id}:{t_idx}:{r_idx}:{sub[:60]}",
                        )
                        chunks.append(
                            DocumentChunk(
                                chunk_id=cid,
                                parent_id=parent_id,
                                doc_id=doc_id,
                                source_file=source_file,
                                page_start=1,
                                page_end=1,
                                section=sec_name,
                                content=sub,
                                parent_content=parent_content,
                                is_table=True,
                                metadata={
                                    "doc_title": doc_title,
                                    "chunk_type": "md_table",
                                    "table_index": t_idx,
                                },
                            )
                        )
                else:
                    sub = "\n".join([sec_name, hdr_line, sep_line])
                    cid = _make_id(f"{doc_id}_s{s_idx}_t{t_idx}_hdr", f"{parent_id}:{t_idx}:{sub[:60]}")
                    chunks.append(
                        DocumentChunk(
                            chunk_id=cid,
                            parent_id=parent_id,
                            doc_id=doc_id,
                            source_file=source_file,
                            page_start=1,
                            page_end=1,
                            section=sec_name,
                            content=sub,
                            parent_content=parent_content,
                            is_table=True,
                            metadata={
                                "doc_title": doc_title,
                                "chunk_type": "md_table",
                                "table_index": t_idx,
                            },
                        )
                    )

            # 2) 同步切分该表格节内的非表格正文说明（排除孤立的 ## 标题行），防止丢弃说明段落
            substantive_prose = [
                ln for ln in prose_lines if ln.strip() and not _MD_H2_PREFIX_RE.match(ln.strip())
            ]
            if substantive_prose:
                prose_text = f"{sec_name}\n" + "\n".join(substantive_prose)
                prose_windows = _split_text_windows(prose_text, chunk_size=280, overlap=50)
                for w_idx, win in enumerate(prose_windows):
                    cid = _make_id(
                        f"{doc_id}_s{s_idx}_p{w_idx}",
                        f"{parent_id}:prose:{w_idx}:{win[:60]}",
                    )
                    chunks.append(
                        DocumentChunk(
                            chunk_id=cid,
                            parent_id=parent_id,
                            doc_id=doc_id,
                            source_file=source_file,
                            page_start=1,
                            page_end=1,
                            section=sec_name,
                            content=win,
                            parent_content=parent_content,
                            is_table=False,
                            metadata={"doc_title": doc_title, "chunk_type": "md_text"},
                        )
                    )
            continue

        windows = _split_text_windows(parent_content, chunk_size=280, overlap=50)
        for w_idx, win in enumerate(windows):
            cid = _make_id(f"{doc_id}_s{s_idx}_c{w_idx}", f"{parent_id}:{w_idx}:{win[:60]}")
            chunks.append(
                DocumentChunk(
                    chunk_id=cid,
                    parent_id=parent_id,
                    doc_id=doc_id,
                    source_file=source_file,
                    page_start=1,
                    page_end=1,
                    section=sec_name,
                    content=win,
                    parent_content=parent_content,
                    is_table=False,
                    metadata={"doc_title": doc_title, "chunk_type": "md_text"},
                )
            )

    return chunks


def load_corpus(
    sandbox_dir: Path,
    *,
    mode: str = "enhanced",
) -> list[DocumentChunk]:
    """扫描 `runbooks_pdf/` 与 `runbooks_md/` 构建全量分块语料。"""
    chunks: list[DocumentChunk] = []
    pdf_dir = sandbox_dir / "runbooks_pdf"
    md_dir = sandbox_dir / "runbooks_md"

    if pdf_dir.exists():
        for pdf_file in sorted(pdf_dir.glob("*.pdf")):
            rel_name = f"runbooks_pdf/{pdf_file.name}"
            if mode == "naive":
                chunks.extend(parse_pdf_naive(pdf_file, rel_name))
            else:
                chunks.extend(parse_pdf_document(pdf_file, rel_name, merge_crosspage_tables=True))

    if md_dir.exists():
        for md_file in sorted(md_dir.glob("*.md")):
            rel_name = f"runbooks_md/{md_file.name}"
            chunks.extend(parse_markdown_document(md_file, rel_name, parent_child=(mode != "naive")))

    return chunks
