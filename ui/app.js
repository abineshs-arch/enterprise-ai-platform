// Enterprise AI Platform UI - chat (SSE streaming), search, agent with HITL approvals.
// All API text is inserted with textContent, never innerHTML.
const $ = (id) => document.getElementById(id);
const saved = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* storage unavailable */ } },
};
let API = saved.get("apiUrl") || "http://localhost:8000";
let KEY = saved.get("apiKey") || "";
$("apiUrl").value = API;
$("apiKey").value = KEY;

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function pretty(value, max = 900) {
  // JSON.stringify(undefined) returns undefined, so always fall back to a string
  const s = value === undefined ? "" : JSON.stringify(value, null, 1);
  return (s || "").slice(0, max);
}

async function api(path, opts = {}) {
  const res = await fetch(API + path, {
    ...opts, headers: { "Content-Type": "application/json", "x-api-key": KEY },
  });
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch { /* not JSON */ }
    throw new Error(`HTTP ${res.status}: ${typeof detail === "string" ? detail : JSON.stringify(detail)}`);
  }
  return res;
}

async function checkHealth() {
  try {
    const j = await (await fetch(API + "/health")).json();
    $("health").textContent = `API online - ${j.rag_chunks} chunks - ${j.model}`;
    $("health").className = "pill ok";
  } catch {
    $("health").textContent = "API offline";
    $("health").className = "pill bad";
  }
}

$("saveKey").onclick = () => {
  API = $("apiUrl").value.trim().replace(/\/$/, "");
  KEY = $("apiKey").value.trim();
  saved.set("apiUrl", API);
  saved.set("apiKey", KEY);
  checkHealth();
};

document.querySelectorAll(".tab").forEach((b) => {
  b.onclick = () => {
    document.querySelectorAll(".tab, .panel").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    $(b.dataset.tab).classList.add("active");
  };
});

// ---------- Chat: Server-Sent Events read from a fetch stream ----------
function addMsg(role, text) {
  const m = el("div", `msg ${role}`);
  m.append(el("div", "body", text));
  $("messages").append(m);
  $("messages").scrollTop = $("messages").scrollHeight;
  return m;
}

$("newChat").onclick = () => {
  $("sessionId").value = "ui-" + Date.now();
  $("messages").replaceChildren();
};

$("chatForm").onsubmit = async (e) => {
  e.preventDefault();
  const text = $("chatInput").value.trim();
  if (!text) return;
  $("chatInput").value = "";
  addMsg("user", text);
  const bot = addMsg("bot", "");
  const body = bot.querySelector(".body");
  body.classList.add("typing");
  try {
    const res = await api("/chat", {
      method: "POST", body: JSON.stringify({ session_id: $("sessionId").value, message: text }),
    });
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const events = buffer.split("\n\n");
      buffer = events.pop();
      for (const raw of events) {
        if (!raw.startsWith("data: ")) continue;
        const ev = JSON.parse(raw.slice(6));
        if (ev.type === "token") body.textContent += ev.text;
        if (ev.type === "sources" && ev.sources.length) {
          const s = el("div", "sources");
          ev.sources.forEach((x) => s.append(el("span", "chip", `${x.file} - p${x.page}`)));
          bot.append(s);
        }
        if (ev.type === "done") bot.append(el("div", "meta", `${ev.tokens} tokens - $${ev.cost_usd}`));
        if (ev.type === "error") { body.textContent += `\n[error] ${ev.detail}`; bot.classList.add("error"); }
      }
      $("messages").scrollTop = $("messages").scrollHeight;
    }
  } catch (err) {
    body.textContent = err.message;
    bot.classList.add("error");
  }
  body.classList.remove("typing");
};

// ---------- Search ----------
$("searchForm").onsubmit = async (e) => {
  e.preventDefault();
  const q = $("searchInput").value.trim();
  if (!q) return;
  $("results").replaceChildren();
  $("searchMeta").textContent = "Searching...";
  try {
    const j = await (await api("/search", {
      method: "POST", body: JSON.stringify({ query: q, top_k: Number($("topK").value) }),
    })).json();
    $("searchMeta").textContent = `${j.results.length} results in ${j.seconds}s - query rewrites: ${(j.rewrites || []).join(" | ")}`;
    j.results.forEach((r) => {
      const card = el("article", "card");
      const head = el("div", "card-head");
      head.append(el("strong", null, `${r.file} - page ${r.page}`), el("span", "pill", `score ${r.score}`));
      card.append(head, el("div", "meta", `Section: ${r.section} - Date: ${r.date}`), el("p", null, r.text));
      $("results").append(card);
    });
  } catch (err) {
    $("searchMeta").textContent = err.message;
  }
};

// ---------- Agent with HITL approvals ----------
function busy(on, msg) {
  $("runBtn").disabled = on;
  document.querySelectorAll("#pending button").forEach((b) => { b.disabled = on; });
  if (msg) $("agentStatus").textContent = msg;
}

function renderRun(r) {
  $("agentStatus").textContent = `Run ${r.run_id} - status: ${r.status} - ${r.tokens} tokens - $${r.cost_usd}`;
  $("agentStatus").className = `meta status-${r.status}`;
  $("final").textContent = r.final_answer ? `Final answer: ${r.final_answer}` : "";

  // pending approvals first, so a later problem can never leave a stale card
  const pending = $("pending");
  pending.replaceChildren();
  (r.pending_actions || []).forEach((p) => {
    const card = el("div", "approval");
    const approve = el("button", null, "Approve");
    const reject = el("button", "danger", "Reject");
    approve.onclick = () => decide(p.action_id, true);
    reject.onclick = () => decide(p.action_id, false);
    card.append(el("strong", null, `Human approval needed: ${p.tool} (risk: ${p.risk})`),
      el("pre", null, pretty(p.args)),
      el("div", "meta", `Agent's reason: ${p.reason || "-"}`), approve, reject);
    pending.append(card);
  });

  const ol = $("steps");
  ol.replaceChildren();
  (r.steps || []).forEach((s) => {
    const li = el("li", "step");
    const t = el("div");
    t.append(el("span", "label", "Thought"), document.createTextNode(s.thought || ""));
    const a = el("div");
    a.append(el("span", "label", "Action"),
      document.createTextNode(`${s.action || ""} ${pretty(s.args || {}, 400)}`));
    li.append(t, a);
    if (s.observation !== undefined) li.append(el("pre", null, pretty(s.observation)));
    ol.append(li);
  });
  loadAudit(r.run_id);
}

async function loadAudit(runId) {
  try {
    const rows = await (await api(`/agent/runs/${runId}/audit`)).json();
    $("audit").replaceChildren(...rows.map((x) => el("li", null, `${String(x.ts).slice(11, 19)}  ${x.event}`)));
  } catch { /* audit is optional in the view */ }
}

async function decide(actionId, approved) {
  busy(true, approved ? "Approved - agent is continuing..." : "Rejected - agent is continuing...");
  try {
    const r = await (await api(`/agent/approve/${actionId}`, {
      method: "POST", body: JSON.stringify({ approved, reviewer: $("reviewer").value || "human" }),
    })).json();
    renderRun(r);
  } catch (err) {
    $("agentStatus").textContent = err.message;
  }
  busy(false);
}

$("agentForm").onsubmit = async (e) => {
  e.preventDefault();
  $("steps").replaceChildren();
  $("pending").replaceChildren();
  $("final").textContent = "";
  busy(true, "Agent is working... (this can take a minute)");
  try {
    const r = await (await api("/agent/run", {
      method: "POST", body: JSON.stringify({ goal: $("goal").value }),
    })).json();
    renderRun(r);
  } catch (err) {
    $("agentStatus").textContent = err.message;
  }
  busy(false);
};

checkHealth();