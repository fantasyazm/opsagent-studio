"""单元测试：覆盖 Trace 只读回放 API（.json/.jsonl、路径穿越防护、脱敏输出）、内置示例 Trace 与前端 XSS/HITL 契约。"""

from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi.testclient import TestClient

from opsagent.api.main import WEB_DIR, create_app
from opsagent.config import Settings


def test_builtin_sample_traces_loadable_out_of_box(tmp_path: Path) -> None:
    """验证仓库内置 2 份脱敏示例 Trace（.json 与 .jsonl）开箱可读且无敏感泄露。"""
    settings = Settings(LLM_MODE="replay")
    app = create_app(
        settings=settings,
        runtime_dir=tmp_path / "runtime",
        traces_dir=settings.traces_dir,
        reports_dir=settings.reports_dir,
    )
    with TestClient(app) as client:
        res = client.get("/api/v1/traces")
        assert res.status_code == 200
        items = res.json()["items"]
        ids = {it["trace_id"] for it in items}
        assert "sample_rag_crosspage_err4003" in ids
        assert "sample_agent_hitl_config_drift" in ids

        # 1) 验证 .json RAG 示例 Trace（含引用来源片段）
        r_rag = client.get("/api/v1/traces/sample_rag_crosspage_err4003")
        assert r_rag.status_code == 200
        d_rag = r_rag.json()
        assert d_rag["span_count"] >= 5
        assert len(d_rag["citations"]) >= 1
        assert len(d_rag["evidence_snippets"]) >= 1
        assert any(sn["cited"] for sn in d_rag["evidence_snippets"])

        # 2) 验证 .jsonl Agent 示例 Trace（含工具调用 I/O 摘要与引用来源片段）
        r_ag = client.get("/api/v1/traces/sample_agent_hitl_config_drift")
        assert r_ag.status_code == 200
        d_ag = r_ag.json()
        assert d_ag["status"] == "interrupted"
        assert len(d_ag["tool_calls"]) >= 4
        assert any(tc["tool_name"] == "query_readonly_sql" for tc in d_ag["tool_calls"])
        assert len(d_ag["evidence_snippets"]) >= 1

        # 确认内置示例不含绝对路径或密钥
        serialized = json.dumps([d_rag, d_ag], ensure_ascii=False)
        assert ("sk" + "-") not in serialized
        assert ("C:" + "\\") not in serialized and ("D:" + "\\") not in serialized


def test_trace_api_reads_only_json_jsonl_blocks_traversal_and_redacts_secrets(
    tmp_path: Path,
) -> None:
    """验证仅读取 data/traces/ 下的 .json/.jsonl、严防路径穿越并脱敏密钥与本机路径。"""
    traces_dir = tmp_path / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    # 在父目录放一个敏感文件，验证路径穿越绝对无法读取
    (tmp_path / "outside_secret.json").write_text('{"spans": []}', encoding="utf-8")
    # 在 traces 目录放非法后缀文件，验证列表接口忽略
    (traces_dir / "ignored_notes.txt").write_text("should not be listed", encoding="utf-8")
    fake_env_key = "sk" + "-mock1234567890"
    (traces_dir / "bad.env").write_text(f"API_KEY={fake_env_key}", encoding="utf-8")

    # 写入一份包含敏感字段、密钥、本机绝对路径与 XSS 载荷的 .json Trace
    fake_api_key = "sk" + "-mock-secret-abcdef123456"
    fake_inline_key = "sk" + "-inline987654321"
    fake_win_path = "Z:" + "\\" + "sandbox_home" + "\\" + "demo.env"
    fake_unix_path = "/" + "home" + "/dev/private.pem"
    sensitive_trace = {
        "trace_id": "tr_security_check_01",
        "spans": [
            {
                "trace_id": "tr_security_check_01",
                "span_id": "sp_root",
                "parent_id": None,
                "name": "mcp:query_runbook_rag <script>alert(1)</script>",
                "component": "mcp_tool",
                "start_time": "2026-12-29T07:00:00+00:00",
                "end_time": "2026-12-29T07:00:00.050000+00:00",
                "latency_ms": 50.0,
                "tokens_in": 120,
                "tokens_out": 40,
                "status": "ok",
                "attributes": {
                    "tool_name": "query_runbook_rag",
                    "server": "ops-kb",
                    "api_key": fake_api_key,
                    "authorization": "Bearer eyJhbGciOiJIUzI1NiJ9.secret",
                    "token_used": 160,
                    "input_summary": f"query=ERR-4003 path={fake_win_path} key={fake_inline_key}",
                    "output_summary": f"<img src=x onerror=alert(1)> path={fake_unix_path}",
                    "citations": ["chk_xss_1"],
                    "evidence_snippets": [
                        {
                            "chunk_id": "chk_xss_1",
                            "source_file": "runbooks_md/01_sla.md",
                            "page_start": 1,
                            "page_end": 1,
                            "section": "<b>SLA</b>",
                            "rerank_score": 0.91,
                            "excerpt": "Bearer secret_token_xyz999 <script>evil()</script>",
                        }
                    ],
                },
            }
        ],
    }
    (traces_dir / "tr_security_check_01.json").write_text(
        json.dumps(sensitive_trace, ensure_ascii=False), encoding="utf-8"
    )

    settings = Settings(LLM_MODE="replay")
    app = create_app(
        settings=settings,
        runtime_dir=tmp_path / "runtime",
        traces_dir=traces_dir,
        reports_dir=settings.reports_dir,
    )
    with TestClient(app) as client:
        # 1) 列表仅包含 .json/.jsonl，不包含 .txt/.env
        lst = client.get("/api/v1/traces")
        assert lst.status_code == 200
        items = lst.json()["items"]
        assert [it["trace_id"] for it in items] == ["tr_security_check_01"]
        assert items[0]["format"] == "json"

        # 2) 搜索与状态过滤
        assert len(client.get("/api/v1/traces?status=ok").json()["items"]) == 1
        assert len(client.get("/api/v1/traces?status=error").json()["items"]) == 0
        assert len(client.get("/api/v1/traces?q=security_check").json()["items"]) == 1
        assert len(client.get("/api/v1/traces?q=nonexistent_kw").json()["items"]) == 0

        # 3) 路径穿越拦截
        for bad_path in (
            "/api/v1/traces/..%2Foutside_secret",
            "/api/v1/traces/..%5Coutside_secret",
            "/api/v1/traces/tr_bad.json",
            "/api/v1/traces/tr$bad",
        ):
            resp = client.get(bad_path)
            assert resp.status_code in (400, 404), f"路径穿越未被阻断: {bad_path}"

        # 4) 脱敏校验：密钥、Bearer、本机路径全部替换，但数值型 token_used 保留
        det = client.get("/api/v1/traces/tr_security_check_01")
        assert det.status_code == 200
        assert det.headers["content-type"].startswith("application/json")
        body = det.json()
        raw_out = json.dumps(body, ensure_ascii=False)
        assert fake_api_key not in raw_out
        assert fake_inline_key not in raw_out
        assert "eyJhbGciOiJIUzI1NiJ9" not in raw_out
        assert "secret_token_xyz999" not in raw_out
        assert "sandbox_home" not in raw_out
        assert fake_unix_path not in raw_out
        assert "[REDACTED]" in raw_out
        assert "[REDACTED_PATH]" in raw_out

        attrs = body["spans"][0]["attributes"]
        assert attrs["api_key"] == "[REDACTED]"
        assert attrs["authorization"] == "[REDACTED]"
        assert attrs["token_used"] == 160
        assert len(body["tool_calls"]) == 1
        assert len(body["evidence_snippets"]) == 1


def test_web_ui_trace_tab_xss_escaping_and_hitl_banner_contract() -> None:
    """验证 Web UI 具备独立 Trace 回放 Tab、无外链隐私、严格 XSS 转义与动态 HITL 横幅状态更新。"""
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    js = (WEB_DIR / "app.js").read_text(encoding="utf-8")

    # 1) 独立 Trace 回放 Tab 与关键展示容器存在
    assert 'data-tab="traces"' in html
    assert 'id="panel-traces"' in html
    assert 'id="traceList"' in html
    assert 'id="traceWaterfall"' in html
    assert 'id="traceToolSummaryList"' in html
    assert 'id="traceEvidenceList"' in html
    assert 'id="btnTracePlay"' in html

    # 2) 无外链 CDN / 隐私追踪脚本或样式
    assert not re.search(r'<script[^>]+src=["\']https?://', html, re.IGNORECASE)
    assert not re.search(r'<link[^>]+href=["\']https?://', html, re.IGNORECASE)

    # 3) Minor-2：HITL 顶部横幅与输入框状态提示均随 EXECUTED/REJECTED 动态更新
    assert 'id="hitlBannerBadge"' in html
    assert 'id="hitlBannerText"' in html
    assert "function updateHitlBanner" in js
    assert "HITL EXECUTED" in js
    assert "HITL REJECTED" in js
    assert "审批已通过并恢复执行" in js
    assert "审批已拒绝，高危变更已安全中止" in js

    # 4) XSS 防护：所有 Trace 回放渲染使用 esc() 与 CSS 类名白名单，不含未转义插值
    assert "SAFE_COMP_CLASSES" in js
    assert "SAFE_STATUS_CLASSES" in js
    assert "safeCompClass(sp.component)" in js
    assert "safeStatusClass(sp.status)" in js
    assert "${esc(tc.input_summary" in js
    assert "${esc(tc.output_summary" in js
    assert "${esc(sn.excerpt" in js
    assert "${esc(sp.name)}" in js


def test_corrupted_trace_files_skipped_in_list_and_return_400_in_detail(
    tmp_path: Path,
) -> None:
    """回归验证：字段类型损坏（非数字 latency_ms/字符串 status_code/NaN/Inf/缺必填键）的 .json/.jsonl 列表返 200 跳过，详情返 400。"""
    traces_dir = tmp_path / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    base_span = {
        "trace_id": "tr_valid_good_01",
        "span_id": "sp_root",
        "parent_id": None,
        "name": "rag_query_stream",
        "component": "rag_pipeline",
        "start_time": "2026-12-30T08:00:00+00:00",
        "end_time": "2026-12-30T08:00:00.020000+00:00",
        "latency_ms": 20.0,
        "tokens_in": 100,
        "tokens_out": 50,
        "status": "ok",
        "attributes": {"mode": "replay"},
    }
    # 合法 .json 与 .jsonl 基准文件
    (traces_dir / "tr_valid_good_01.json").write_text(
        json.dumps({"trace_id": "tr_valid_good_01", "spans": [base_span]}, ensure_ascii=False),
        encoding="utf-8",
    )
    valid_jsonl_span = {**base_span, "trace_id": "tr_valid_good_02"}
    (traces_dir / "tr_valid_good_02.jsonl").write_text(
        json.dumps(valid_jsonl_span, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # 损坏场景（同时覆盖 .json 与 .jsonl）
    corrupted_raw_files: dict[str, str] = {
        # 1) 非数字 latency_ms
        "tr_bad_lat_jsonl.jsonl": json.dumps(
            {**base_span, "trace_id": "tr_bad_lat_jsonl", "latency_ms": "not_a_float"},
            ensure_ascii=False,
        )
        + "\n",
        "tr_bad_lat_json.json": json.dumps(
            {
                "trace_id": "tr_bad_lat_json",
                "spans": [{**base_span, "trace_id": "tr_bad_lat_json", "latency_ms": "not_a_float"}],
            },
            ensure_ascii=False,
        ),
        # 2) 字符串 status_code / 非数字 tokens_in / 非法 status 枚举
        "tr_bad_sc_json.json": json.dumps(
            {
                "trace_id": "tr_bad_sc_json",
                "spans": [{**base_span, "trace_id": "tr_bad_sc_json", "status_code": "200"}],
            },
            ensure_ascii=False,
        ),
        "tr_bad_sc_jsonl.jsonl": json.dumps(
            {**base_span, "trace_id": "tr_bad_sc_jsonl", "status_code": "bad_code"},
            ensure_ascii=False,
        )
        + "\n",
        "tr_bad_tokens_jsonl.jsonl": json.dumps(
            {**base_span, "trace_id": "tr_bad_tokens_jsonl", "tokens_in": "not_an_int"},
            ensure_ascii=False,
        )
        + "\n",
        "tr_bad_status_json.json": json.dumps(
            {
                "trace_id": "tr_bad_status_json",
                "spans": [{**base_span, "trace_id": "tr_bad_status_json", "status": "unknown_status"}],
            },
            ensure_ascii=False,
        ),
        # 3) NaN / Inf（覆盖 JSON 非有限字面量与字符串）
        "tr_bad_nan_jsonl.jsonl": (
            '{"trace_id":"tr_bad_nan_jsonl","span_id":"sp1","name":"root",'
            '"component":"rag","latency_ms":NaN,"status":"ok"}\n'
        ),
        "tr_bad_inf_json.json": (
            '{"trace_id":"tr_bad_inf_json","spans":[{"trace_id":"tr_bad_inf_json",'
            '"span_id":"sp1","name":"root","component":"rag","latency_ms":Infinity,"status":"ok"}]}'
        ),
        "tr_bad_inf_str_jsonl.jsonl": json.dumps(
            {**base_span, "trace_id": "tr_bad_inf_str_jsonl", "latency_ms": "-Inf"},
            ensure_ascii=False,
        )
        + "\n",
        "tr_bad_attr_nan_json.json": (
            '{"trace_id":"tr_bad_attr_nan_json","spans":[{"trace_id":"tr_bad_attr_nan_json",'
            '"span_id":"sp1","name":"root","component":"rag","latency_ms":10.0,'
            '"status":"ok","attributes":{"metric":NaN}}]}'
        ),
        # 4) 缺失必填字段
        "tr_missing_jsonl.jsonl": '{"foo":"bar"}\n',
        "tr_missing_json.json": '{"trace_id":"tr_missing_json","spans":[{"foo":"bar"}]}',
    }
    for filename, content in corrupted_raw_files.items():
        (traces_dir / filename).write_text(content, encoding="utf-8")

    settings = Settings(LLM_MODE="replay")
    app = create_app(
        settings=settings,
        runtime_dir=tmp_path / "runtime",
        traces_dir=traces_dir,
        reports_dir=settings.reports_dir,
    )
    with TestClient(app) as client:
        # 列表接口必须返回 200，且仅保留合法 trace（全部损坏文件均被安全跳过）
        lst = client.get("/api/v1/traces")
        assert lst.status_code == 200
        returned_ids = {item["trace_id"] for item in lst.json()["items"]}
        assert returned_ids == {"tr_valid_good_01", "tr_valid_good_02"}

        # 合法 trace 详情仍返回 200
        for good_id in ("tr_valid_good_01", "tr_valid_good_02"):
            ok_resp = client.get(f"/api/v1/traces/{good_id}")
            assert ok_resp.status_code == 200

        # 每个损坏 trace 详情均应返回规范 400（绝不返回 500 或空壳 200）
        for filename in corrupted_raw_files:
            bad_id = filename.rsplit(".", 1)[0]
            bad_resp = client.get(f"/api/v1/traces/{bad_id}")
            assert bad_resp.status_code == 400, f"{bad_id} 应返回 400，实际 {bad_resp.status_code}"


def test_corrupted_evidence_snippet_fields_return_400_in_detail(tmp_path: Path) -> None:
    """回归验证：evidence_snippets 中的非数字页码或非有限分值在详情接口返回 400 而非 500。"""
    traces_dir = tmp_path / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    bad_page_trace = {
        "trace_id": "tr_bad_snippet_page",
        "spans": [
            {
                "trace_id": "tr_bad_snippet_page",
                "span_id": "sp_root",
                "parent_id": None,
                "name": "citation_validation",
                "component": "guardrails",
                "start_time": "2026-12-30T08:00:00+00:00",
                "latency_ms": 5.0,
                "status": "ok",
                "attributes": {
                    "evidence_snippets": [
                        {
                            "chunk_id": "chk_1",
                            "source_file": "doc.md",
                            "page_start": "not_a_page",
                            "rerank_score": 0.8,
                        }
                    ]
                },
            }
        ],
    }
    bad_score_span = {
        "trace_id": "tr_bad_snippet_score",
        "span_id": "sp_root",
        "parent_id": None,
        "name": "citation_validation",
        "component": "guardrails",
        "start_time": "2026-12-30T08:00:00+00:00",
        "latency_ms": 5.0,
        "status": "ok",
        "attributes": {
            "evidence_snippets": [
                {
                    "chunk_id": "chk_2",
                    "source_file": "doc.md",
                    "page_start": 1,
                    "rerank_score": "NaN",
                }
            ]
        },
    }
    (traces_dir / "tr_bad_snippet_page.json").write_text(
        json.dumps(bad_page_trace, ensure_ascii=False), encoding="utf-8"
    )
    (traces_dir / "tr_bad_snippet_score.jsonl").write_text(
        json.dumps(bad_score_span, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    settings = Settings(LLM_MODE="replay")
    app = create_app(
        settings=settings,
        runtime_dir=tmp_path / "runtime",
        traces_dir=traces_dir,
        reports_dir=settings.reports_dir,
    )
    with TestClient(app) as client:
        assert client.get("/api/v1/traces").status_code == 200
        assert client.get("/api/v1/traces/tr_bad_snippet_page").status_code == 400
        assert client.get("/api/v1/traces/tr_bad_snippet_score").status_code == 400
