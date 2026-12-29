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
