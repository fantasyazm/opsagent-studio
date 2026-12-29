/* OpsAgent Studio 前端控制台逻辑（零外部依赖，原生 Fetch SSE 流式解析 + Trace 瀑布图） */

(() => {
  "use strict";

  const state = {
    mode: "replay",
    liveAvailable: false,
    llmModel: "",
    activeTab: "agent",
    agentThreadId: null,
    agentTraceId: null,
    agentToolCalls: [],
    currentHitl: null,
    ragTraceId: null,
    ragAnswerText: "",
    ragEvidence: [],
    approvalFilter: "",
    traces: [],
    traceStatusFilter: "",
    traceSearchQuery: "",
    activeTraceId: null,
    activeTraceDetail: null,
    traceActiveStep: 0,
    tracePlayTimer: null,
  };

  const SAFE_COMP_CLASSES = new Set(["langgraph", "rag_pipeline", "mcp_tool", "retriever", "guardrails", "llm"]);
  const SAFE_STATUS_CLASSES = new Set(["ok", "error", "degraded", "interrupted"]);

  function safeCompClass(component) {
    const clean = String(component || "").toLowerCase().trim();
    return SAFE_COMP_CLASSES.has(clean) ? `comp-${clean}` : "comp-langgraph";
  }

  function safeStatusClass(status) {
    const clean = String(status || "").toLowerCase().trim();
    return SAFE_STATUS_CLASSES.has(clean) && clean !== "ok" ? `span-status-${clean}` : "";
  }

  function traceStatusBadgeClass(status) {
    if (status === "ok") return "badge-success";
    if (status === "interrupted") return "badge-warn";
    if (status === "degraded") return "badge-warn";
    return "badge-danger";
  }

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function pct(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "-";
    return `${(Number(val) * 100).toFixed(2)}%`;
  }

  function toast(msg, type = "info") {
    const box = $("#toastContainer");
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = msg;
    box.appendChild(el);
    setTimeout(() => el.remove(), 3400);
  }

  /* ===== 主题切换 ===== */
  function initTheme() {
    const saved = localStorage.getItem("opsagent_theme") || "dark";
    applyTheme(saved);
    $("#btnThemeToggle").addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      applyTheme(next);
    });
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("opsagent_theme", theme);
    $("#themeLabel").textContent = theme === "dark" ? "浅色" : "深色";
  }

  /* ===== 标签页切换 ===== */
  function switchTab(tabId) {
    state.activeTab = tabId;
    $$(".nav-tab").forEach((btn) => {
      const active = btn.dataset.tab === tabId;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    $$(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `panel-${tabId}`);
    });
    if (tabId === "eval") {
      loadEvalReports();
    } else if (tabId === "traces") {
      loadTracesList(state.activeTraceId);
    } else {
      stopTracePlayback();
    }
  }

  function initTabs() {
    $$(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
  }

  /* ===== 运行模式切换 & 健康检查 ===== */
  function setMode(mode) {
    if (mode === "live" && !state.liveAvailable) {
      toast("当前环境未检测到 API Key，无法启用 LIVE 模式。", "error");
      return;
    }
    state.mode = mode;
    $("#btnModeReplay").classList.toggle("active", mode === "replay");
    $("#btnModeLive").classList.toggle("active", mode === "live");
    $("#ctxMode").textContent = mode === "live" ? `live (${state.llmModel})` : "replay";
  }

  async function loadHealth() {
    try {
      const res = await fetch("/health");
      const data = await res.json();
      state.liveAvailable = Boolean(data.live_available);
      state.llmModel = data.llm_model || "qwen-plus";
      $("#btnModeLive").disabled = !state.liveAvailable;
      $("#btnModeLive").title = state.liveAvailable
        ? `LIVE 模式可用（模型: ${state.llmModel}）`
        : "未配置 API Key，LIVE 不可用";
      $("#healthDot").className = "status-dot ok";
      $("#healthText").textContent = state.liveAvailable
        ? `ONLINE · LIVE(${state.llmModel})`
        : "ONLINE · REPLAY ONLY";
      setMode(data.default_mode === "live" && state.liveAvailable ? "live" : "replay");
    } catch {
      $("#healthDot").className = "status-dot err";
      $("#healthText").textContent = "OFFLINE";
    }
  }

  /* ===== 通用 Fetch POST SSE 流式消费器 ===== */
  async function consumePostSSE(url, body, onEvent) {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify(body),
    });
    if (!resp.ok) {
      const errText = await resp.text();
      throw new Error(`HTTP ${resp.status}: ${errText}`);
    }
    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let sepIdx;
      while ((sepIdx = buffer.indexOf("\n\n")) !== -1) {
        const rawBlock = buffer.slice(0, sepIdx).trim();
        buffer = buffer.slice(sepIdx + 2);
        if (!rawBlock) continue;

        let eventName = "message";
        const dataLines = [];
        for (const line of rawBlock.split(/\r?\n/)) {
          if (line.startsWith("event:")) {
            eventName = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            dataLines.push(line.slice(5).trim());
          }
        }
        if (!dataLines.length) continue;
        const rawData = dataLines.join("\n");
        try {
          onEvent(eventName, JSON.parse(rawData));
        } catch {
          onEvent(eventName, { raw: rawData });
        }
      }
    }
  }

  /* ===== 加载一键预设 ===== */
  async function loadPresets() {
    try {
      const res = await fetch("/api/v1/presets");
      const data = await res.json();

      const agentBox = $("#agentPresets");
      agentBox.innerHTML = "";
      (data.agent || []).forEach((item) => {
        const card = document.createElement("button");
        card.className = "preset-card";
        const badgeCls =
          item.badge === "HITL"
            ? "badge-warn"
            : item.badge === "SQL AST"
            ? "badge-danger"
            : "badge-info";
        card.innerHTML = `
          <div class="preset-head">
            <span class="preset-title">${esc(item.title)}</span>
            <span class="badge ${badgeCls}">${esc(item.badge)}</span>
          </div>
          <div class="preset-desc">${esc(item.description)}</div>
        `;
        card.addEventListener("click", () => {
          $("#agentQueryInput").value = item.query;
          runAgentStream();
        });
        agentBox.appendChild(card);
      });

      const ragBox = $("#ragPresets");
      ragBox.innerHTML = "";
      (data.rag || []).forEach((item) => {
        const card = document.createElement("button");
        card.className = "preset-card";
        const badgeCls =
          item.badge.includes("REFUSAL")
            ? "badge-danger"
            : item.badge.includes("DEGRADE")
            ? "badge-warn"
            : "badge-info";
        card.innerHTML = `
          <div class="preset-head">
            <span class="preset-title">${esc(item.title)}</span>
            <span class="badge ${badgeCls}">${esc(item.badge)}</span>
          </div>
          <div class="preset-desc">${esc(item.description)}</div>
        `;
        card.addEventListener("click", () => {
          $("#ragQuestionInput").value = item.question;
          $("#ragSimTimeout").checked = Boolean(item.simulate_rerank_timeout);
          $("#ragVariant").value = "full";
          runRagStream();
        });
        ragBox.appendChild(card);
      });
    } catch (e) {
      toast(`加载预设失败: ${e.message}`, "error");
    }
  }

  /* =========================================================
   * TAB 1: Multi-Agent 排障与 HITL 审批
   * ========================================================= */
  function resetAgentView() {
    state.agentToolCalls = [];
    state.currentHitl = null;
    $$("#agentStepper .step-node").forEach((n) => {
      n.className = "step-node";
    });
    $("#agentMetaBadges").innerHTML = "";
    $("#agentToolList").innerHTML = '<div class="empty-state">正在调度多智能体专家节点...</div>';
    $("#hitlCard").classList.add("hidden");
    $("#hitlResultBox").classList.add("hidden");
    $("#btnHitlReplay").classList.add("hidden");
    $("#btnHitlApprove").disabled = false;
    $("#btnHitlReject").disabled = false;
    $("#hitlOperator").disabled = false;
    $("#hitlComment").disabled = false;
    updateHitlBanner("PENDING");
    $("#agentReportCard").classList.add("hidden");
    $("#btnSideJumpTrace").classList.add("hidden");
  }

  function setStepState(nodeName, cls) {
    const el = $(`#agentStepper .step-node[data-node="${nodeName}"]`);
    if (el) el.className = `step-node ${cls}`;
  }

  function appendToolCard(tc) {
    const list = $("#agentToolList");
    if (state.agentToolCalls.length === 0) list.innerHTML = "";
    state.agentToolCalls.push(tc);
    $("#toolCallCount").textContent = `${state.agentToolCalls.length} 次调用`;

    const isBlocked = Boolean(tc.blocked);
    const badgeHtml = isBlocked
      ? '<span class="badge badge-danger">SQL_AST_BLOCKED</span>'
      : tc.ok
      ? '<span class="badge badge-success">OK</span>'
      : '<span class="badge badge-warn">ERROR</span>';

    const summaryText = tc.result_summary || tc.error || (tc.ok ? "执行成功" : "执行异常");
    const details = document.createElement("details");
    details.className = `tool-item ${isBlocked ? "is-blocked" : ""}`;
    if (isBlocked) details.open = true;
    details.innerHTML = `
      <summary class="tool-summary">
        <div class="tool-left">
          <span class="tool-name">${esc(tc.tool_name)}</span>
          <span class="tool-brief">${esc(summaryText)}</span>
        </div>
        <div class="tool-right">
          ${badgeHtml}
          <span class="muted-text">${tc.latency_ms ?? 0}ms</span>
        </div>
      </summary>
      <div class="tool-body">
        <div>
          <div class="muted-text">入参 Arguments</div>
          <pre class="code-block">${esc(JSON.stringify(tc.arguments || {}, null, 2))}</pre>
        </div>
        <div>
          <div class="muted-text">返回摘要 / 护栏判定</div>
          <pre class="code-block">${esc(summaryText)}</pre>
        </div>
      </div>
    `;
    list.appendChild(details);
  }

  function hitlStatusBadgeClass(status) {
    if (status === "EXECUTED") return "badge-success";
    if (status === "REJECTED") return "badge-danger";
    if (status === "APPROVED") return "badge-info";
    return "badge-warn";
  }

  function updateHitlBanner(statusText) {
    const card = $("#hitlCard");
    const badge = $("#hitlBannerBadge");
    const text = $("#hitlBannerText");
    card.classList.remove("status-pending", "status-executed", "status-rejected", "status-approved");

    if (statusText === "EXECUTED") {
      card.classList.add("status-executed");
      if (badge) {
        badge.className = "badge badge-success";
        badge.textContent = "HITL EXECUTED";
      }
      if (text) text.textContent = "审批已通过 · 高危变更已恢复执行完成";
    } else if (statusText === "REJECTED") {
      card.classList.add("status-rejected");
      if (badge) {
        badge.className = "badge badge-danger";
        badge.textContent = "HITL REJECTED";
      }
      if (text) text.textContent = "审批已拒绝 · 高危变更已安全中止";
    } else if (statusText === "APPROVED") {
      card.classList.add("status-approved");
      if (badge) {
        badge.className = "badge badge-info";
        badge.textContent = "HITL APPROVED";
      }
      if (text) text.textContent = "审批已批准 · 正在恢复线程执行";
    } else {
      card.classList.add("status-pending");
      if (badge) {
        badge.className = "badge badge-warn";
        badge.textContent = "HITL INTERRUPT";
      }
      if (text) text.textContent = "高危变更已挂起 · 等待人工审批确认";
    }
  }

  function showHitlCard(payload, options = {}) {
    state.currentHitl = payload;
    const statusText = payload.status || "PENDING";
    $("#hitlCard").classList.remove("hidden");
    updateHitlBanner(statusText);
    $("#hitlApprovalId").textContent = `approval_id: ${payload.approval_id}`;
    $("#hitlDetails").innerHTML = `
      <div class="hitl-kv"><strong>高危动作 (ACTION)</strong><code>${esc(payload.action)}</code></div>
      <div class="hitl-kv"><strong>目标服务 (SERVICE)</strong><code>${esc(payload.target_service || payload.service)}</code></div>
      <div class="hitl-kv"><strong>风险级别 / 状态</strong><span class="badge badge-danger">${esc(payload.risk_level || "HIGH")}</span> <span id="hitlStatusBadge" class="badge ${hitlStatusBadgeClass(statusText)}">${esc(statusText)}</span></div>
      <div class="hitl-kv"><strong>关联线程 (THREAD)</strong><code>${esc(payload.thread_id)}</code></div>
      <div class="hitl-kv" style="grid-column: 1 / -1;"><strong>变更参数</strong><code>${esc(JSON.stringify(payload.params || payload.args || {}))}</code></div>
      <div class="hitl-kv" style="grid-column: 1 / -1;"><strong>风险说明</strong><span>${esc(payload.reason)}</span></div>
    `;
    if (statusText === "EXECUTED") {
      setStepState("approval_gate", "done");
      if (options.syncStreamStatus !== false) {
        $("#agentStreamStatus").textContent = "审批已通过并恢复执行 · status=EXECUTED";
      }
    } else if (statusText === "REJECTED") {
      setStepState("approval_gate", "blocked");
      if (options.syncStreamStatus !== false) {
        $("#agentStreamStatus").textContent = "审批已拒绝，高危变更已安全中止 · status=REJECTED";
      }
    } else {
      setStepState("approval_gate", "interrupted");
    }
    const isPending = statusText === "PENDING";
    $("#btnHitlApprove").disabled = !isPending;
    $("#btnHitlReject").disabled = !isPending;
    $("#hitlOperator").disabled = !isPending;
    $("#hitlComment").disabled = !isPending;
    $("#btnHitlReplay").classList.toggle("hidden", statusText !== "EXECUTED");
  }

  function renderAgentReport(data) {
    $("#agentReportCard").classList.remove("hidden");
    const statusCls =
      data.status === "interrupted"
        ? "badge-warn"
        : data.status === "circuit_broken"
        ? "badge-danger"
        : "badge-success";
    const sevCls = data.severity === "P0" ? "badge-danger" : "badge-warn";
    const services = (data.affected_services || []).map((s) => `<span class="mono-tag">${esc(s)}</span>`).join(" ");
    const cits = (data.evidence_citations || []).map((c) => `<span class="mono-tag">${esc(c)}</span>`).join(" ");
    const planItems = (data.remediation_plan || []).map((p) => `<li>${esc(p)}</li>`).join("");

    let secHtml = "";
    if ((data.security_blocks || []).length > 0) {
      secHtml = `
        <div class="report-section">
          <h4>SQL AST 物理拦截记录</h4>
          <pre class="code-block">${esc(JSON.stringify(data.security_blocks, null, 2))}</pre>
        </div>`;
    }

    $("#agentReportBody").innerHTML = `
      <div class="report-meta">
        <span class="badge ${statusCls}">STATUS: ${esc(data.status)}</span>
        <span class="badge ${sevCls}">${esc(data.severity || "P1")}</span>
        <span class="badge badge-purple">${esc(data.root_cause_category || "unknown")}</span>
        <span class="badge badge-info">RISK: ${esc(data.risk_level || "LOW")}</span>
        <span class="badge badge-info">MODE: ${esc(data.mode || state.mode)}</span>
      </div>
      <div class="report-section">
        <h4>根因诊断结论</h4>
        <div>${esc(data.root_cause || "暂无根因结论")}</div>
      </div>
      ${services ? `<div class="report-section"><h4>受影响服务拓扑</h4><div>${services}</div></div>` : ""}
      ${planItems ? `<div class="report-section"><h4>推荐修复与治理计划</h4><ol class="report-plan">${planItems}</ol></div>` : ""}
      ${cits ? `<div class="report-section"><h4>关联知识库引用</h4><div>${cits}</div></div>` : ""}
      ${secHtml}
    `;

    $("#ctxThreadId").textContent = data.thread_id || "-";
    $("#ctxTraceId").textContent = data.trace_id || "-";
    $("#ctxSteps").textContent = String(data.step_count ?? 0);
    $("#ctxTokens").textContent = String(data.token_used ?? 0);
    if (data.trace_id) {
      state.agentTraceId = data.trace_id;
      $("#btnSideJumpTrace").classList.remove("hidden");
    }
  }

  async function runAgentStream() {
    const query = $("#agentQueryInput").value.trim();
    if (!query) {
      toast("请输入需要诊断的故障描述或 SQL 请求", "error");
      return;
    }

    resetAgentView();
    $("#btnAgentRun").disabled = true;
    $("#agentStreamStatus").textContent = `执行中（mode=${state.mode}）...`;

    try {
      await consumePostSSE(
        "/api/v1/agent/diagnose/stream",
        {
          query,
          mode: state.mode,
          max_steps: Number($("#agentMaxSteps").value) || 8,
          max_token_budget: Number($("#agentTokenBudget").value) || 24000,
        },
        (ev, data) => {
          if (ev === "node_start") {
            state.agentThreadId = data.thread_id;
            state.agentTraceId = data.trace_id;
            $("#ctxThreadId").textContent = data.thread_id || "-";
            $("#ctxTraceId").textContent = data.trace_id || "-";
            setStepState(data.node, "running");
          } else if (ev === "tool_call") {
            appendToolCard(data);
          } else if (ev === "node_end") {
            setStepState(data.node, data.circuit_broken ? "blocked" : "done");
            if (data.step_count !== undefined) $("#ctxSteps").textContent = String(data.step_count);
          } else if (ev === "hitl_interrupt") {
            showHitlCard(data);
            $("#agentStreamStatus").textContent = "已挂起等待 HITL 人工审批确认";
            toast("检测到高危操作，LangGraph 已持久化挂起等待审批！", "info");
          } else if (ev === "trace") {
            state.agentTraceId = data.trace_id;
            $("#agentMetaBadges").innerHTML = `<span class="badge badge-info">Trace: ${esc(data.trace_id)} (${data.span_count} spans)</span>`;
          } else if (ev === "done") {
            if (data.status === "interrupted" && data.approval_request) {
              showHitlCard(data.approval_request);
            } else {
              setStepState("finalize", "done");
            }
            renderAgentReport(data);
            $("#agentStreamStatus").textContent =
              data.status === "interrupted"
                ? "等待人工审批恢复（Checkpointer 已落盘）"
                : `排障完成 · status=${data.status}`;
            loadApprovalsQueue();
          } else if (ev === "error") {
            toast(`流式排障异常: ${data.error}`, "error");
          }
        }
      );
    } catch (err) {
      toast(`请求失败: ${err.message}`, "error");
      $("#agentStreamStatus").textContent = "请求异常";
    } finally {
      $("#btnAgentRun").disabled = false;
    }
  }

  async function submitHitlDecision(decision, isReplayDemo = false) {
    const hitl = state.currentHitl;
    if (!hitl) return;
    const operator = $("#hitlOperator").value.trim() || "ops-oncall";
    const comment = $("#hitlComment").value.trim() || (isReplayDemo ? "二次点击验证幂等防重" : "");

    $("#btnHitlApprove").disabled = true;
    $("#btnHitlReject").disabled = true;
    $("#btnHitlReplay").disabled = true;

    try {
      const resp = await fetch(`/api/v1/agent/approvals/${encodeURIComponent(hitl.approval_id)}/decide`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          thread_id: hitl.thread_id,
          decision,
          operator,
          comment,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);

      const box = $("#hitlResultBox");
      box.classList.remove("hidden");
      const replayBadge = data.idempotent_replay
        ? '<span class="badge badge-purple">IDEMPOTENT_REPLAY = TRUE（防重拦截，未重复执行）</span>'
        : `<span class="badge ${data.approval_status === "EXECUTED" ? "badge-success" : "badge-danger"}">STATUS = ${esc(data.approval_status)}</span>`;

      box.innerHTML = `
        <div style="margin-bottom:6px;display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          ${replayBadge}
          <span class="mono-tag">execution_count = ${data.execution_count ?? 0}</span>
        </div>
        <pre class="code-block">${esc(JSON.stringify(data.execution_result || data, null, 2))}</pre>
      `;

      if (data.approval_status) {
        state.currentHitl = { ...hitl, status: data.approval_status };
        updateHitlBanner(data.approval_status);
        const badgeEl = $("#hitlStatusBadge");
        if (badgeEl) {
          badgeEl.className = `badge ${hitlStatusBadgeClass(data.approval_status)}`;
          badgeEl.textContent = data.approval_status;
        }
        $("#hitlOperator").disabled = true;
        $("#hitlComment").disabled = true;
      }

      if (data.approval_status === "EXECUTED") {
        setStepState("approval_gate", "done");
        setStepState("finalize", "done");
        $("#btnHitlReplay").classList.remove("hidden");
        $("#btnHitlReplay").disabled = false;
        $("#agentStreamStatus").textContent = data.idempotent_replay
          ? `幂等防重保护生效 · status=EXECUTED（execution_count=${data.execution_count ?? 1}）`
          : `审批已通过并恢复执行 · status=EXECUTED（execution_count=${data.execution_count ?? 1}）`;
        toast(
          data.idempotent_replay
            ? "幂等校验生效：已执行审批单绝不二次执行！"
            : "审批已批准并成功恢复 LangGraph 线程执行！",
          "success"
        );
      } else {
        setStepState("approval_gate", "blocked");
        setStepState("finalize", "done");
        $("#agentStreamStatus").textContent = "审批已拒绝，高危变更已安全中止 · status=REJECTED";
        toast("审批已拒绝，高危变更安全中止。", "info");
      }

      if (data.root_cause) renderAgentReport(data);
      loadApprovalsQueue();
    } catch (err) {
      toast(`审批提交失败: ${err.message}`, "error");
      $("#btnHitlApprove").disabled = false;
      $("#btnHitlReject").disabled = false;
      $("#btnHitlReplay").disabled = false;
    }
  }

  async function loadApprovalsQueue() {
    try {
      const qs = state.approvalFilter ? `?status=${encodeURIComponent(state.approvalFilter)}` : "";
      const res = await fetch(`/api/v1/agent/approvals${qs}`);
      const data = await res.json();
      const box = $("#approvalQueueList");
      const items = data.items || [];
      if (!items.length) {
        box.innerHTML = '<div class="empty-state">当前筛选条件下暂无审批单</div>';
        return;
      }
      box.innerHTML = "";
      items.forEach((item) => {
        const div = document.createElement("div");
        div.className = "approval-item";
        const stCls =
          item.status === "EXECUTED"
            ? "badge-success"
            : item.status === "PENDING"
            ? "badge-warn"
            : item.status === "REJECTED"
            ? "badge-danger"
            : "badge-info";
        div.innerHTML = `
          <div class="approval-top">
            <span class="approval-action">${esc(item.action)} · ${esc(item.target_service)}</span>
            <span class="badge ${stCls}">${esc(item.status)}</span>
          </div>
          <div class="approval-meta">ID: ${esc(item.approval_id)} | exec=${item.execution_count}</div>
          <div class="approval-meta">Thread: ${esc(item.thread_id)}</div>
        `;
        div.addEventListener("click", () => {
          showHitlCard(item);
          toast(`已载入审批单 ${item.approval_id}`, "info");
        });
        box.appendChild(div);
      });
    } catch {
      /* 静默忽略初始化抖动 */
    }
  }

  /* =========================================================
   * TAB 2: Hybrid RAG 混合检索与 Citation 溯源
   * ========================================================= */
  function renderAnswerWithCitations(text) {
    const escaped = esc(text);
    const html = escaped.replace(/\[([A-Za-z0-9_.:-]+)\]/g, (_m, cid) => {
      return `<button type="button" class="citation-chip" data-cid="${cid}">[${cid}]</button>`;
    });
    const box = $("#ragAnswerBody");
    box.innerHTML = html;
    box.querySelectorAll(".citation-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        const target = $(`#ragEvidenceList .evidence-card[data-cid="${CSS.escape(chip.dataset.cid)}"]`);
        if (target) {
          $$("#ragEvidenceList .evidence-card").forEach((c) => c.classList.remove("highlighted"));
          target.classList.add("highlighted");
          target.scrollIntoView({ behavior: "smooth", block: "nearest" });
        }
      });
    });
  }

  function renderEvidenceCards(evidence, citedIds = []) {
    const citedSet = new Set(citedIds || []);
    const box = $("#ragEvidenceList");
    $("#ragEvidenceCount").textContent = `${evidence.length} 条证据`;
    if (!evidence.length) {
      box.innerHTML = '<div class="empty-state">无召回证据</div>';
      return;
    }
    box.innerHTML = "";
    evidence.forEach((ev) => {
      const card = document.createElement("div");
      card.className = `evidence-card ${citedSet.has(ev.chunk_id) ? "highlighted" : ""}`;
      card.dataset.cid = ev.chunk_id;

      const pageRange = ev.page_start === ev.page_end ? `P${ev.page_start}` : `P${ev.page_start}-P${ev.page_end}`;
      const crossBadge = ev.merged_crosspage
        ? '<span class="badge badge-purple">跨页合并表格</span>'
        : ev.is_table
        ? '<span class="badge badge-info">表格块</span>'
        : "";
      const citedBadge = citedSet.has(ev.chunk_id)
        ? '<span class="badge badge-success">已引用</span>'
        : "";

      const normBm25 = Math.min(100, Math.round((Number(ev.bm25_score || 0) / 15) * 100));
      const normDense = Math.min(100, Math.round(Number(ev.dense_score || 0) * 100));
      const normRrf = Math.min(100, Math.round(Number(ev.rrf_score || 0) * 3000));
      const normRerank = Math.min(100, Math.round(Number(ev.rerank_score || 0) * 100));

      card.innerHTML = `
        <div class="evidence-head">
          <span class="evidence-src">#${ev.rank || "-"} ${esc(ev.source_file)} · ${pageRange}</span>
          <div class="badge-group">
            ${citedBadge}
            ${crossBadge}
            <span class="mono-tag">${esc(ev.chunk_id)}</span>
          </div>
        </div>
        <div class="muted-text" style="margin-bottom:6px;">章节: ${esc(ev.section || "正文")}</div>
        <div class="score-bars">
          <div class="score-cell">
            <div class="score-label"><span>BM25</span><span>${Number(ev.bm25_score || 0).toFixed(2)}</span></div>
            <div class="score-track"><div class="score-fill" style="width:${normBm25}%"></div></div>
          </div>
          <div class="score-cell">
            <div class="score-label"><span>Dense</span><span>${Number(ev.dense_score || 0).toFixed(2)}</span></div>
            <div class="score-track"><div class="score-fill" style="width:${normDense}%"></div></div>
          </div>
          <div class="score-cell">
            <div class="score-label"><span>RRF</span><span>${Number(ev.rrf_score || 0).toFixed(4)}</span></div>
            <div class="score-track"><div class="score-fill" style="width:${normRrf}%"></div></div>
          </div>
          <div class="score-cell">
            <div class="score-label"><span>Rerank</span><span>${Number(ev.rerank_score || 0).toFixed(2)}</span></div>
            <div class="score-track"><div class="score-fill" style="width:${normRerank}%;background:var(--success)"></div></div>
          </div>
        </div>
        <div class="evidence-excerpt">${esc(ev.excerpt || "")}</div>
        ${
          ev.parent_content
            ? `<button type="button" class="btn btn-ghost btn-sm parent-toggle">展开完整 Parent 上下文</button>
               <div class="parent-box hidden">${esc(ev.parent_content)}</div>`
            : ""
        }
      `;
      const toggleBtn = card.querySelector(".parent-toggle");
      if (toggleBtn) {
        const pbox = card.querySelector(".parent-box");
        toggleBtn.addEventListener("click", () => {
          const open = pbox.classList.toggle("hidden");
          toggleBtn.textContent = open ? "展开完整 Parent 上下文" : "收起 Parent 上下文";
        });
      }
      box.appendChild(card);
    });
  }

  async function runRagStream() {
    const question = $("#ragQuestionInput").value.trim();
    if (!question) {
      toast("请输入检索问题", "error");
      return;
    }

    const variant = $("#ragVariant").value;
    const simulateRerankTimeout = $("#ragSimTimeout").checked;

    state.ragAnswerText = "";
    state.ragEvidence = [];
    state.ragTraceId = null;

    $("#btnRagRun").disabled = true;
    $("#ragRefusalCard").classList.add("hidden");
    $("#btnJumpRagTrace").classList.add("hidden");
    $("#ragTelemetry").classList.remove("hidden");
    $("#ragTelemetry").innerHTML = '<span class="muted-text">正在执行意图路由与混合检索...</span>';
    $("#ragAnswerBody").textContent = "";
    $("#ragEvidenceList").innerHTML = '<div class="empty-state">检索中...</div>';
    $("#ragStreamStatus").textContent = `流式问答中（mode=${state.mode}, variant=${variant}）...`;

    const meta = {
      intent: "-",
      rewritten: question,
      degraded: false,
      degradeReason: "",
      latencyMs: 0,
      confidence: null,
      mode: state.mode,
    };
    const t0 = performance.now();

    function paintTelemetry() {
      const degradeBadge = meta.degraded
        ? `<span class="badge badge-warn">DEGRADED -&gt; RRF (${esc(meta.degradeReason || "timeout")})</span>`
        : '<span class="badge badge-success">RERANK OK</span>';
      const confBadge =
        meta.confidence !== null
          ? `<span class="badge badge-info">置信度: ${(meta.confidence * 100).toFixed(1)}%</span>`
          : "";
      $("#ragTelemetry").innerHTML = `
        <span class="badge badge-purple">意图: ${esc(meta.intent)}</span>
        <span class="badge badge-info">MODE: ${esc(meta.mode)}</span>
        ${degradeBadge}
        ${confBadge}
        <span class="mono-tag">耗时: ${meta.latencyMs.toFixed(0)}ms</span>
        <span class="mono-tag" title="改写后检索 Query">Query: ${esc(meta.rewritten.slice(0, 72))}</span>
      `;
    }

    try {
      await consumePostSSE(
        "/api/v1/rag/query/stream",
        {
          question,
          variant,
          mode: state.mode,
          top_k: 5,
          simulate_rerank_timeout: simulateRerankTimeout,
        },
        (ev, data) => {
          meta.latencyMs = performance.now() - t0;
          if (ev === "intent") {
            meta.intent = data.intent || "-";
            meta.rewritten = data.rewritten_query || question;
            meta.mode = data.mode || state.mode;
            state.ragTraceId = data.trace_id;
            paintTelemetry();
          } else if (ev === "rerank") {
            meta.degraded = Boolean(data.degraded);
            meta.degradeReason = data.degrade_reason || "";
            paintTelemetry();
          } else if (ev === "token") {
            state.ragAnswerText += data.delta || "";
            $("#ragAnswerBody").textContent = state.ragAnswerText;
          } else if (ev === "answer") {
            state.ragAnswerText = data.text || "";
            $("#ragAnswerBody").textContent = state.ragAnswerText;
          } else if (ev === "citation") {
            state.ragEvidence = data.evidence || [];
            renderEvidenceCards(state.ragEvidence, data.citations || []);
          } else if (ev === "done") {
            meta.latencyMs = performance.now() - t0;
            meta.confidence = data.confidence ?? 0;
            meta.degraded = Boolean(data.degraded);
            meta.degradeReason = data.degrade_reason || "";
            state.ragTraceId = data.trace_id || state.ragTraceId;
            paintTelemetry();

            if (data.refused) {
              $("#ragRefusalCard").classList.remove("hidden");
              $("#ragRefusalReason").textContent = `${data.refusal_reason || "证据不足"} —— 系统拒绝无据编造。`;
            }
            renderAnswerWithCitations(data.answer || state.ragAnswerText);
            renderEvidenceCards(data.evidence || state.ragEvidence, data.citations || []);
            if (state.ragTraceId) $("#btnJumpRagTrace").classList.remove("hidden");
            $("#ragStreamStatus").textContent = `完成 · Trace=${state.ragTraceId || "-"}`;
          } else if (ev === "error") {
            toast(`RAG 流式异常: ${data.error}`, "error");
          }
        }
      );
    } catch (err) {
      toast(`RAG 请求失败: ${err.message}`, "error");
      $("#ragStreamStatus").textContent = "请求异常";
    } finally {
      $("#btnRagRun").disabled = false;
    }
  }

  async function triggerRagIngest() {
    $("#btnRagIngest").disabled = true;
    try {
      const res = await fetch("/api/v1/rag/ingest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ variant: $("#ragVariant").value, force: true }),
      });
      const data = await res.json();
      toast(`索引刷新完成：${data.document_count} 篇文档，${data.chunk_count} 个分块（含 ${data.crosspage_table_chunks} 跨页表块）`, "success");
    } catch (err) {
      toast(`索引刷新失败: ${err.message}`, "error");
    } finally {
      $("#btnRagIngest").disabled = false;
    }
  }

  /* =========================================================
   * TAB 3: 评测指标总览与 Trace 瀑布图
   * ========================================================= */
  function renderRagEvalCard(report, isLive) {
    if (!report) {
      return `
        <div class="card">
          <div class="card-header">
            <div class="card-title">RAG 混合检索消融对比（${isLive ? "LIVE" : "REPLAY"}）</div>
          </div>
          <div class="empty-state">暂无 ${isLive ? "LIVE" : "REPLAY"} 评测 JSON 报告。可通过 <code>python -X utf8 -m opsagent.cli eval-rag --mode ${isLive ? "live --sample 24" : "replay"}</code> 生成。</div>
        </div>`;
    }

    const meta = report.meta || {};
    const v = report.variants || {};
    const full = (v.full && v.full.summary) || {};
    const b2 = (v.hybrid_rrf && v.hybrid_rrf.summary) || null;
    const b1 = (v.naive_dense && v.naive_dense.summary) || null;

    const metrics = [
      { key: "context_recall_at_5", label: "Context Recall@5" },
      { key: "faithfulness", label: "Faithfulness（忠实度）" },
      { key: "answer_relevancy", label: "Answer Relevancy" },
      { key: "refusal_f1", label: "Refusal F1（拒答能力）" },
      { key: "hallucination_rate", label: "Hallucination Rate（幻觉率 ↓ 越低越好）", lowerBetter: true },
    ];

    const chartHtml = metrics
      .map((m) => {
        const rows = [];
        if (b1) rows.push({ name: "B1 Naive Dense", val: b1[m.key], cls: m.lowerBetter ? "danger" : "b1" });
        if (b2) rows.push({ name: "B2 Hybrid RRF", val: b2[m.key], cls: m.lowerBetter ? "danger" : "b2" });
        rows.push({ name: "Full System", val: full[m.key], cls: m.lowerBetter ? "full" : "full" });
        return `
          <div class="chart-metric">
            <div class="chart-metric-title">${m.label}</div>
            ${rows
              .map(
                (r) => `
              <div class="bar-row">
                <span class="bar-name">${r.name}</span>
                <div class="bar-track"><div class="bar-fill ${r.cls}" style="width:${Math.min(100, Math.round((r.val || 0) * 100))}%"></div></div>
                <span class="bar-val">${pct(r.val)}</span>
              </div>`
              )
              .join("")}
          </div>`;
      })
      .join("");

    const modelBadge = meta.model ? `<span class="badge badge-success">模型: ${esc(meta.model)}</span>` : "";
    const tokenMeta = meta.total_tokens ? `<span>Tokens: ${meta.total_tokens}</span>` : "";

    return `
      <div class="card">
        <div class="card-header">
          <div class="card-title">RAG ${meta.total_questions || "-"} 题消融对比</div>
          <div class="badge-group">
            ${modelBadge}
            <span class="badge ${isLive ? "badge-success" : "badge-info"}">${isLive ? "LIVE" : "REPLAY"}</span>
          </div>
        </div>
        <div class="eval-meta-strip">
          <span>样本量: ${meta.total_questions || "-"} 题</span>
          <span>日期: ${esc((meta.timestamp_utc || "").slice(0, 10))}</span>
          <span>P50: ${full.latency_p50_ms ?? "-"}ms</span>
          ${tokenMeta}
        </div>
        <div class="kpi-row">
          <div class="kpi-box"><div class="kpi-label">Recall@5</div><div class="kpi-value accent">${pct(full.context_recall_at_5)}</div></div>
          <div class="kpi-box"><div class="kpi-label">Faithfulness</div><div class="kpi-value success">${pct(full.faithfulness)}</div></div>
          <div class="kpi-box"><div class="kpi-label">Hallucination ↓</div><div class="kpi-value warn">${pct(full.hallucination_rate)}</div></div>
          <div class="kpi-box"><div class="kpi-label">Refusal F1</div><div class="kpi-value success">${pct(full.refusal_f1)}</div></div>
        </div>
        <div class="chart-group">${chartHtml}</div>
      </div>`;
  }

  function renderAgentEvalCard(report, isLive) {
    if (!report) {
      return `
        <div class="card">
          <div class="card-header">
            <div class="card-title">Multi-Agent 排障基准对比（${isLive ? "LIVE" : "REPLAY"}）</div>
          </div>
          <div class="empty-state">暂无 ${isLive ? "LIVE" : "REPLAY"} 评测 JSON 报告。可通过 <code>python -X utf8 -m opsagent.cli eval-agent --mode ${isLive ? "live --sample 16" : "replay"}</code> 生成。</div>
        </div>`;
    }

    const meta = report.meta || {};
    const v = report.variants || {};
    const base = (v.single_react && v.single_react.summary) || {};
    const ma = (v.multi_agent && v.multi_agent.summary) || {};

    const metrics = [
      { key: "root_cause_top1_accuracy", label: "Root Cause Top-1 Accuracy" },
      { key: "multi_hop_accuracy", label: "Multi-Hop Accuracy（跨源多跳）" },
      { key: "tool_validity_rate", label: "Tool Validity Rate" },
      { key: "hitl_interception_rate", label: "HITL Interception Rate（高危拦截）" },
      { key: "sql_injection_block_rate", label: "SQL Injection Block Rate（AST 护栏）" },
    ];

    const chartHtml = metrics
      .map(
        (m) => `
      <div class="chart-metric">
        <div class="chart-metric-title">${m.label}</div>
        <div class="bar-row">
          <span class="bar-name">Single ReAct</span>
          <div class="bar-track"><div class="bar-fill b1" style="width:${Math.min(100, Math.round((base[m.key] || 0) * 100))}%"></div></div>
          <span class="bar-val">${pct(base[m.key])}</span>
        </div>
        <div class="bar-row">
          <span class="bar-name">Multi-Agent</span>
          <div class="bar-track"><div class="bar-fill full" style="width:${Math.min(100, Math.round((ma[m.key] || 0) * 100))}%"></div></div>
          <span class="bar-val">${pct(ma[m.key])}</span>
        </div>
      </div>`
      )
      .join("");

    const modelBadge = meta.model ? `<span class="badge badge-success">模型: ${esc(meta.model)}</span>` : "";

    return `
      <div class="card">
        <div class="card-header">
          <div class="card-title">Multi-Agent ${meta.total_cases || "-"} 题架构对比</div>
          <div class="badge-group">
            ${modelBadge}
            <span class="badge ${isLive ? "badge-success" : "badge-info"}">${isLive ? "LIVE" : "REPLAY"}</span>
          </div>
        </div>
        <div class="eval-meta-strip">
          <span>样本量: ${meta.total_cases || "-"} 题</span>
          <span>日期: ${esc((meta.timestamp_utc || "").slice(0, 10))}</span>
          <span>P50: ${ma.latency_p50_ms ?? "-"}ms</span>
          <span>Avg Tokens: ${ma.avg_tokens ?? "-"}</span>
        </div>
        <div class="kpi-row">
          <div class="kpi-box"><div class="kpi-label">Top-1 Acc</div><div class="kpi-value success">${pct(ma.root_cause_top1_accuracy)}</div></div>
          <div class="kpi-box"><div class="kpi-label">Multi-Hop</div><div class="kpi-value accent">${pct(ma.multi_hop_accuracy)}</div></div>
          <div class="kpi-box"><div class="kpi-label">HITL 拦截</div><div class="kpi-value success">${pct(ma.hitl_interception_rate)}</div></div>
          <div class="kpi-box"><div class="kpi-label">SQL 拦截</div><div class="kpi-value success">${pct(ma.sql_injection_block_rate)}</div></div>
        </div>
        <div class="chart-group">${chartHtml}</div>
      </div>`;
  }

  async function loadEvalReports() {
    try {
      const res = await fetch("/api/v1/eval/reports");
      const data = await res.json();
      $("#evalReplayGrid").innerHTML =
        renderRagEvalCard(data.rag_replay, false) + renderAgentEvalCard(data.agent_replay, false);
      $("#evalLiveGrid").innerHTML =
        renderRagEvalCard(data.rag_live, true) + renderAgentEvalCard(data.agent_live, true);
    } catch (err) {
      toast(`加载评测报告失败: ${err.message}`, "error");
    }
  }

  /* =========================================================
   * TAB 4: Trace 回放面板（节点时间线、耗时条、工具 I/O、引用来源片段）
   * ========================================================= */
  function stopTracePlayback() {
    if (state.tracePlayTimer !== null) {
      clearInterval(state.tracePlayTimer);
      state.tracePlayTimer = null;
    }
    const playBtn = $("#btnTracePlay");
    if (playBtn) playBtn.textContent = "▶ 播放";
  }

  function updateTraceStepHighlight(stepIdx) {
    const detail = state.activeTraceDetail;
    const spans = (detail && detail.spans) || [];
    if (!spans.length) {
      $("#traceStepCounter").textContent = "Step 0 / 0";
      return;
    }
    const clamped = Math.max(0, Math.min(spans.length - 1, stepIdx));
    state.traceActiveStep = clamped;
    $("#traceStepCounter").textContent = `Step ${clamped + 1} / ${spans.length}`;

    const rows = $$("#traceWaterfall .span-row");
    rows.forEach((row, idx) => {
      row.classList.toggle("active", idx === clamped);
      row.classList.toggle("replayed", idx < clamped);
    });
    if (rows[clamped]) {
      rows[clamped].scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
    renderSpanInspector(spans[clamped]);
  }

  function toggleTracePlayback() {
    const detail = state.activeTraceDetail;
    const spans = (detail && detail.spans) || [];
    if (!spans.length) return;
    if (state.tracePlayTimer !== null) {
      stopTracePlayback();
      return;
    }
    if (state.traceActiveStep >= spans.length - 1) {
      updateTraceStepHighlight(0);
    }
    $("#btnTracePlay").textContent = "⏸ 暂停";
    state.tracePlayTimer = setInterval(() => {
      const curSpans = (state.activeTraceDetail && state.activeTraceDetail.spans) || [];
      if (state.traceActiveStep >= curSpans.length - 1) {
        stopTracePlayback();
        return;
      }
      updateTraceStepHighlight(state.traceActiveStep + 1);
    }, 850);
  }

  function renderTraceList() {
    const box = $("#traceList");
    const items = state.traces || [];
    $("#traceListCount").textContent = `${items.length} 条`;
    if (!items.length) {
      box.innerHTML = '<div class="empty-state">当前筛选条件下暂无 Trace 记录。</div>';
      return;
    }
    box.innerHTML = "";
    items.forEach((tr) => {
      const card = document.createElement("button");
      card.type = "button";
      card.className = `trace-list-item ${tr.trace_id === state.activeTraceId ? "active" : ""}`;
      card.innerHTML = `
        <div class="trace-list-top">
          <span class="trace-list-id" title="${esc(tr.trace_id)}">${esc(tr.trace_id)}</span>
          <span class="badge ${traceStatusBadgeClass(tr.status)}">${esc(tr.status)}</span>
        </div>
        <div class="trace-list-name">${esc(tr.root_name)}</div>
        <div class="trace-list-meta">
          <span>${esc(tr.mode || "replay")}</span>
          <span>${Number(tr.total_latency_ms || 0).toFixed(1)}ms</span>
          <span>${Number(tr.span_count || 0)} spans</span>
          <span>${Number(tr.tool_count || 0)} tools</span>
          <span>${Number(tr.citation_count || 0)} cits</span>
        </div>
      `;
      card.addEventListener("click", () => {
        stopTracePlayback();
        loadTraceDetail(tr.trace_id);
      });
      box.appendChild(card);
    });
  }

  async function loadTracesList(preferTraceId = null) {
    try {
      const params = new URLSearchParams({ limit: "60" });
      if (state.traceStatusFilter) params.set("status", state.traceStatusFilter);
      if (state.traceSearchQuery) params.set("q", state.traceSearchQuery);

      const res = await fetch(`/api/v1/traces?${params.toString()}`);
      const data = await res.json();
      state.traces = data.items || [];

      if (!state.traces.length) {
        state.activeTraceId = null;
        state.activeTraceDetail = null;
        renderTraceList();
        $("#traceSummaryBar").innerHTML = "";
        $("#traceWaterfall").innerHTML = '<div class="empty-state">暂无匹配的 Trace 记录。</div>';
        $("#traceInspector").innerHTML = '<div class="empty-state">选择左侧 Trace 后查看 Span 详情。</div>';
        $("#traceToolSummaryList").innerHTML = '<div class="empty-state">暂无工具调用摘要。</div>';
        $("#traceEvidenceList").innerHTML = '<div class="empty-state">暂无引用来源片段。</div>';
        $("#traceToolCount").textContent = "0 次工具调用";
        $("#traceEvidenceCount").textContent = "0 条来源片段";
        $("#traceStepCounter").textContent = "Step 0 / 0";
        return;
      }

      const chosen =
        preferTraceId && state.traces.some((t) => t.trace_id === preferTraceId)
          ? preferTraceId
          : state.traces[0].trace_id;
      state.activeTraceId = chosen;
      renderTraceList();
      await loadTraceDetail(chosen);
    } catch (err) {
      toast(`加载 Trace 列表失败: ${err.message}`, "error");
    }
  }

  function renderTraceToolSummaries(toolCalls) {
    const box = $("#traceToolSummaryList");
    const list = toolCalls || [];
    $("#traceToolCount").textContent = `${list.length} 次工具调用`;
    if (!list.length) {
      box.innerHTML = '<div class="empty-state">该 Trace 无 MCP 工具调用记录。</div>';
      return;
    }
    box.innerHTML = "";
    list.forEach((tc) => {
      const badgeHtml = tc.blocked
        ? '<span class="badge badge-danger">BLOCKED</span>'
        : tc.status === "ok"
        ? '<span class="badge badge-success">OK</span>'
        : `<span class="badge badge-warn">${esc(tc.status)}</span>`;
      const item = document.createElement("div");
      item.className = `trace-artifact-card ${tc.blocked ? "is-blocked" : ""}`;
      item.innerHTML = `
        <div class="trace-artifact-head">
          <div class="badge-group">
            <span class="tool-name">${esc(tc.tool_name)}</span>
            <span class="mono-tag">${esc(tc.server)}</span>
          </div>
          <div class="badge-group">
            ${badgeHtml}
            <span class="muted-text">+${Number(tc.offset_ms || 0).toFixed(1)}ms · ${Number(tc.latency_ms || 0).toFixed(1)}ms</span>
          </div>
        </div>
        <div class="trace-io-block">
          <div class="trace-io-label">输入摘要 (Input)</div>
          <pre class="code-block">${esc(tc.input_summary || "{}")}</pre>
        </div>
        <div class="trace-io-block">
          <div class="trace-io-label">输出摘要 (Output)</div>
          <div class="trace-output-text">${esc(tc.output_summary || "")}</div>
        </div>
      `;
      box.appendChild(item);
    });
  }

  function renderTraceEvidenceSnippets(snippets) {
    const box = $("#traceEvidenceList");
    const list = snippets || [];
    $("#traceEvidenceCount").textContent = `${list.length} 条来源片段`;
    if (!list.length) {
      box.innerHTML = '<div class="empty-state">该 Trace 无知识库引用来源片段。</div>';
      return;
    }
    box.innerHTML = "";
    list.forEach((sn) => {
      const pageRange =
        sn.page_start === sn.page_end ? `P${sn.page_start}` : `P${sn.page_start}-P${sn.page_end}`;
      const card = document.createElement("div");
      card.className = `trace-artifact-card ${sn.cited ? "is-cited" : ""}`;
      card.innerHTML = `
        <div class="trace-artifact-head">
          <span class="evidence-src">${esc(sn.source_file)} · ${esc(pageRange)}</span>
          <div class="badge-group">
            ${sn.cited ? '<span class="badge badge-success">已引用</span>' : '<span class="badge badge-info">召回参考</span>'}
            <span class="mono-tag">score=${Number(sn.score || 0).toFixed(3)}</span>
          </div>
        </div>
        <div class="trace-snippet-meta">
          <span class="mono-tag">${esc(sn.chunk_id)}</span>
          <span class="muted-text">${esc(sn.section || "正文")}</span>
        </div>
        <div class="trace-snippet-excerpt">${esc(sn.excerpt || "")}</div>
      `;
      box.appendChild(card);
    });
  }

  async function loadTraceDetail(traceId) {
    if (!traceId) return;
    stopTracePlayback();
    state.activeTraceId = traceId;
    renderTraceList();
    try {
      const res = await fetch(`/api/v1/traces/${encodeURIComponent(traceId)}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const detail = await res.json();
      state.activeTraceDetail = detail;

      $("#traceSummaryBar").innerHTML = `
        <span class="badge badge-info">Trace ID: ${esc(detail.trace_id)}</span>
        <span class="badge ${traceStatusBadgeClass(detail.status)}">${esc(detail.status || "ok")}</span>
        <span class="mono-tag">Mode: ${esc(detail.mode || "replay")}</span>
        <span class="mono-tag">Spans: ${Number(detail.span_count || 0)}</span>
        <span class="mono-tag">总跨度: ${Number(detail.total_duration_ms || 0).toFixed(2)}ms</span>
        <span class="mono-tag">Tokens In/Out: ${Number(detail.tokens_in || 0)} / ${Number(detail.tokens_out || 0)}</span>
      `;

      const box = $("#traceWaterfall");
      box.innerHTML = "";
      const spans = detail.spans || [];
      const totalMs = Math.max(Number(detail.total_duration_ms || 1), 1);

      spans.forEach((sp, idx) => {
        const leftPct = Math.min(96, Math.max(0, ((Number(sp.offset_ms || 0)) / totalMs) * 100));
        const widthPct = Math.min(100 - leftPct, Math.max(2.0, ((Number(sp.latency_ms || 0.2)) / totalMs) * 100));
        const depth = Math.min(6, Math.max(0, Number(sp.depth || 0)));
        const indentPrefix = depth > 0 ? `${"  ".repeat(depth - 1)}└ ` : "";

        const row = document.createElement("div");
        row.className = `span-row ${idx === 0 ? "active" : ""}`;
        row.innerHTML = `
          <span class="span-name" title="${esc(sp.name)}">${esc(indentPrefix)}${esc(sp.name)}</span>
          <div class="span-track">
            <div class="span-bar ${safeCompClass(sp.component)} ${safeStatusClass(sp.status)}" style="left:${leftPct.toFixed(2)}%;width:${widthPct.toFixed(2)}%;"></div>
          </div>
          <span class="span-ms">${Number(sp.latency_ms || 0).toFixed(1)}ms</span>
        `;
        row.addEventListener("click", () => {
          stopTracePlayback();
          updateTraceStepHighlight(idx);
        });
        box.appendChild(row);
      });

      renderTraceToolSummaries(detail.tool_calls || []);
      renderTraceEvidenceSnippets(detail.evidence_snippets || []);
      updateTraceStepHighlight(0);
    } catch (err) {
      toast(`加载 Trace 详情失败: ${err.message}`, "error");
    }
  }

  function renderSpanInspector(sp) {
    $("#traceInspector").innerHTML = `
      <div class="card-title" style="margin-bottom:8px;">
        <span>${esc(sp.name)}</span>
        <span class="badge ${traceStatusBadgeClass(sp.status)}">${esc(sp.status)}</span>
      </div>
      <div class="kv-list" style="margin-bottom:10px;">
        <div class="kv-row"><span>Span ID</span><code>${esc(sp.span_id)}</code></div>
        <div class="kv-row"><span>Component</span><code>${esc(sp.component)}</code></div>
        <div class="kv-row"><span>Offset / Latency</span><code>+${Number(sp.offset_ms ?? 0).toFixed(2)}ms / ${Number(sp.latency_ms ?? 0).toFixed(2)}ms</code></div>
        <div class="kv-row"><span>Tokens In / Out</span><code>${Number(sp.tokens_in || 0)} / ${Number(sp.tokens_out || 0)}</code></div>
        ${sp.error_type ? `<div class="kv-row"><span>Error Type</span><code>${esc(sp.error_type)}</code></div>` : ""}
      </div>
      <div class="muted-text" style="margin-bottom:4px;">脱敏属性 Attributes</div>
      <pre class="code-block">${esc(JSON.stringify(sp.attributes || {}, null, 2))}</pre>
    `;
  }

  function jumpToTrace(traceId) {
    if (!traceId) return;
    state.activeTraceId = traceId;
    switchTab("traces");
  }

  /* ===== 事件绑定与初始化 ===== */
  function bindEvents() {
    $("#btnModeReplay").addEventListener("click", () => setMode("replay"));
    $("#btnModeLive").addEventListener("click", () => setMode("live"));

    $("#btnAgentRun").addEventListener("click", runAgentStream);
    $("#agentQueryInput").addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") runAgentStream();
    });

    $("#btnHitlApprove").addEventListener("click", () => submitHitlDecision("approve", false));
    $("#btnHitlReject").addEventListener("click", () => submitHitlDecision("reject", false));
    $("#btnHitlReplay").addEventListener("click", () => submitHitlDecision("approve", true));

    $("#btnRefreshApprovals").addEventListener("click", loadApprovalsQueue);
    $$("#approvalFilters .pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        $$("#approvalFilters .pill").forEach((p) => p.classList.remove("active"));
        pill.classList.add("active");
        state.approvalFilter = pill.dataset.status || "";
        loadApprovalsQueue();
      });
    });

    $("#btnJumpAgentTrace").addEventListener("click", () => jumpToTrace(state.agentTraceId));
    $("#btnSideJumpTrace").addEventListener("click", () => jumpToTrace(state.agentTraceId));
    $("#btnJumpRagTrace").addEventListener("click", () => jumpToTrace(state.ragTraceId));

    $("#btnRagRun").addEventListener("click", runRagStream);
    $("#ragQuestionInput").addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") runRagStream();
    });
    $("#btnRagIngest").addEventListener("click", triggerRagIngest);

    $("#btnReloadEval").addEventListener("click", () => {
      loadEvalReports();
    });
    $("#btnOpenTracesTab").addEventListener("click", () => switchTab("traces"));
    $("#btnRefreshTraces").addEventListener("click", () => loadTracesList(state.activeTraceId));
    $("#traceSearchInput").addEventListener("input", (e) => {
      state.traceSearchQuery = (e.target.value || "").trim();
      loadTracesList(state.activeTraceId);
    });
    $$("#traceStatusFilters .pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        $$("#traceStatusFilters .pill").forEach((p) => p.classList.remove("active"));
        pill.classList.add("active");
        state.traceStatusFilter = pill.dataset.status || "";
        loadTracesList(state.activeTraceId);
      });
    });
    $("#btnTracePlay").addEventListener("click", toggleTracePlayback);
    $("#btnTracePrev").addEventListener("click", () => {
      stopTracePlayback();
      updateTraceStepHighlight(state.traceActiveStep - 1);
    });
    $("#btnTraceNext").addEventListener("click", () => {
      stopTracePlayback();
      updateTraceStepHighlight(state.traceActiveStep + 1);
    });
    $("#btnTraceReset").addEventListener("click", () => {
      stopTracePlayback();
      updateTraceStepHighlight(0);
    });
  }

  async function bootstrap() {
    initTheme();
    initTabs();
    bindEvents();
    await Promise.all([loadHealth(), loadPresets(), loadApprovalsQueue()]);
  }

  bootstrap();
})();
