const $  = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
const esc = (s) => String(s ?? "").replace(/[&<>"']/g,
  c => ({ "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;" }[c]));

let history = [];      // [{role, content}] sent with every request
let mode = "direct";
let busy = false;

/* ── status pill ─────────────────────────────────────────────────────── */
async function checkHealth() {
  const el = $("#status");
  try {
    const h = await (await fetch("/api/health")).json(), c = h.capabilities;
    if (h.warm === "warming" || h.warm === "cold") {
      el.className = "status part";
      el.innerHTML = `<span class="dot"></span>warming up (first run downloads ~90 MB)`;
      return setTimeout(checkHealth, 3000);
    }
    el.className = "status " + (c.router && c.llm ? "ok" : "part");
    el.innerHTML = `<span class="dot"></span>` + (c.router && c.llm
      ? `all engines ready · ${esc(h.model)} · UI v${esc(h.version)}`
      : `router ${c.router ? "on" : "offline"} · LLM ${c.llm ? "on" : "no API key"}`);
    el.title = (c.reason || []).join("\n");
  } catch {
    el.className = "status err"; el.innerHTML = `<span class="dot"></span>server unreachable`;
  }
}

/* ── small, safe Markdown renderer (escapes first) ───────────────────── */
function md(src, sources = []) {
  const blocks = [];
  let h = esc(src).replace(/```[\w-]*\n?([\s\S]*?)```/g, (_, c) => {
    blocks.push(`<pre><code>${c.replace(/\n$/, "")}</code></pre>`); return `\u0000${blocks.length - 1}\u0000`;
  });
  h = h.replace(/`([^`\n]+)`/g, "<code>$1</code>")
       .replace(/\*\*([^*\n]+)\*\*/g, "<b>$1</b>")
       .replace(/\[(\d+)\]/g, (m, n) => {
         const u = sources[n - 1]?.url;
         return u && /^https?:/.test(u)
           ? `<a class="cite" href="${u}" target="_blank" rel="noopener">${n}</a>` : m;
       });
  return h.split(/\n{2,}/).map(b => {
    const L = b.split("\n");
    if (L.every(l => /^\s*[-*•] /.test(l))) return "<ul>" + L.map(l => `<li>${l.replace(/^\s*[-*•] /, "")}</li>`).join("") + "</ul>";
    if (L.every(l => /^\s*\d+[.)] /.test(l))) return "<ol>" + L.map(l => `<li>${l.replace(/^\s*\d+[.)] /, "")}</li>`).join("") + "</ol>";
    const hd = b.match(/^#{1,4} (.*)$/);
    return hd ? `<h3>${hd[1]}</h3>` : b.startsWith("\u0000") ? b : `<p>${L.join("<br>")}</p>`;
  }).join("").replace(/\u0000(\d+)\u0000/g, (_, i) => blocks[i]);
}

/* ── thread ──────────────────────────────────────────────────────────── */
function addMsg(cls, html) {
  $("#empty")?.remove();
  const el = document.createElement("div");
  el.className = "msg " + cls; el.innerHTML = html;
  $("#thread").appendChild(el);
  el.scrollIntoView({ behavior: "smooth", block: "end" });
  return el;
}

function alertBox(kind, html) {
  $("#alerts").insertAdjacentHTML("beforeend", `<div class="alert ${kind}">${html}</div>`);
}

function traceHtml(d) {
  const r = d.engines.router, c = d.engines.content, k = d.engines.combat;
  const max = Math.max(0.0001, ...r.ranking.map(x => Math.abs(x.score)));
  const take = (x, txt) => `<div class="take"><div class="who">${esc(x.name)} <small>${x.ms} ms</small></div>
    ${x.error ? `<p class="err">${esc(x.error)}</p>` : `<p>${esc(txt)}</p>`}</div>`;
  return `<details class="trace"><summary>How this was answered · ${esc(d.mode_used)} · ${d.total_ms} ms</summary>
    <div class="rank"><b class="lbl">Router (${esc(r.mode)}, threshold ${r.threshold.toFixed(2)})</b>${r.ranking.map(x => {
      const hit = d.mode_used === "panel" && r.selected.some(s => s.bot_id === x.bot_id);
      return `<div class="row ${hit ? "hit" : ""}"><span class="nm" title="${esc(x.description)}">${esc(x.name)}</span>
        <span class="bar"><i style="width:${(Math.max(0, x.score) / max * 100).toFixed(1)}%"></i></span>
        <span class="sc">${x.score.toFixed(3)}</span></div>`;}).join("")}</div>
    ${c.takes.length ? `<b class="lbl">Persona drafts</b>${c.takes.map(t => take(t, t.answer)).join("")}` : ""}
    ${k.replies.length ? `<b class="lbl">Thread-RAG replies</b>${k.replies.map(x => take(x, x.reply)).join("")}` : ""}
    <div class="evidence"><b>Evidence given to the engines:</b><br>${esc(c.evidence).replace(/\n/g, "<br>")}</div>
    <pre class="json">${esc(JSON.stringify(d, null, 2))}</pre></details>`;
}

function renderAnswer(d) {
  const b = d.best_answer, src = d.sources || [];
  return `<div class="badges">
      <span class="badge">${d.mode_used === "panel" ? "debate" : "direct"}</span>
      ${b.confidence ? `<span class="badge ${esc(b.confidence)}">${esc(b.confidence)} confidence</span>` : ""}
      ${b.mode === "extractive" ? `<span class="badge">extractive</span>` : ""}
      ${d.injection_detected ? `<span class="badge shield">injection blocked</span>` : ""}</div>
    <div class="answer">${md(b.answer, src)}</div>
    ${b.key_points?.length ? `<ul class="points">${b.key_points.map(p => `<li>${esc(p)}</li>`).join("")}</ul>` : ""}
    ${b.disagreement ? `<div class="disagree"><b>Where the personas disagree:</b> ${esc(b.disagreement)}</div>` : ""}
    ${src.length ? `<div class="sources">${src.map((s, i) => `<a href="${/^https?:/.test(s.url) ? esc(s.url) : "#"}" target="_blank" rel="noopener" title="${esc(s.snippet.slice(0, 200))}">
      <i>${i + 1}</i>${esc(s.title.slice(0, 48))}<small>${esc(s.source)}</small></a>`).join("")}</div>` : ""}
    ${traceHtml(d)}`;
}

/* ── ask ─────────────────────────────────────────────────────────────── */
async function ask() {
  const query = $("#q").value.trim();
  if (!query || busy) return;
  busy = true; $("#ask").disabled = true; $("#q").value = ""; $("#alerts").innerHTML = "";
  addMsg("user", `<p>${esc(query).replace(/\n/g, "<br>")}</p>`);
  const t0 = Date.now();
  const pending = addMsg("bot", `<div class="think"><span></span><span></span><span></span> <em id="el">working…</em></div>`);
  const tick = setInterval(() => { const e = $("#el", pending); if (e) e.textContent = `working… ${((Date.now() - t0) / 1000).toFixed(0)}s`; }, 500);
  try {
    const res = await fetch("/api/ask", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, mode, history, threshold: parseFloat($("#threshold").value) }) });
    const d = await res.json();
    if (!res.ok) throw new Error(d.detail || "Request failed");
    pending.innerHTML = renderAnswer(d);
    history.push({ role: "user", content: query }, { role: "assistant", content: d.best_answer.answer });
    history = history.slice(-12);
    if (d.warnings?.length) alertBox("warn", "<b>Engine warnings</b><ul>" + d.warnings.map(w => `<li>${esc(w)}</li>`).join("") + "</ul>");
  } catch (e) {
    pending.innerHTML = `<p class="err">${esc(e.message)}</p>`;
  } finally {
    clearInterval(tick); busy = false; $("#ask").disabled = false; $("#q").focus();
    pending.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

/* ── wiring ──────────────────────────────────────────────────────────── */
$("#ask").onclick = ask;
$("#q").addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(); } });
$("#threshold").oninput = e => $("#tv").textContent = parseFloat(e.target.value).toFixed(2);
$$("#mode button").forEach(b => b.onclick = () => {
  mode = b.dataset.m; $$("#mode button").forEach(x => x.classList.toggle("on", x === b));
});
$$(".chip").forEach(ch => ch.onclick = () => { $("#q").value = ch.textContent.trim(); ask(); });
$("#new").onclick = () => location.reload();
checkHealth();
