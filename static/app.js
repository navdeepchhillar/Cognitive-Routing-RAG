const $  = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));
const esc = (s) => String(s ?? "").replace(/[&<>"']/g,
  c => ({ "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;" }[c]));

/* ── engine capability banner ─────────────────────────────────────────── */
async function checkHealth() {
  const el = $("#status");
  try {
    const h = await (await fetch("/api/health")).json();
    const c = h.capabilities;
    if (h.warm === "warming" || h.warm === "cold") {
      // First run downloads the embedding model (~90 MB) — say so, and
      // keep checking until the router is ready.
      el.className = "status part";
      el.innerHTML = `<span class="dot"></span>warming up — loading the ` +
        `embedding model (first run downloads ~90 MB)`;
      setTimeout(checkHealth, 3000);
      return;
    }
    if (c.router && c.llm) {
      el.className = "status ok";
      el.innerHTML = `<span class="dot"></span>all engines ready · ${esc(h.model)}`;
    } else {
      el.className = "status part";
      el.innerHTML = `<span class="dot"></span>` +
        `router ${c.router ? "on" : "offline"} · LLM ${c.llm ? "on" : "no API key"}`;
      if (c.reason?.length) el.title = c.reason.join("\n");
    }
  } catch {
    el.className = "status err";
    el.innerHTML = `<span class="dot"></span>server unreachable`;
  }
}

/* ── stage indicator ──────────────────────────────────────────────────── */
const STAGES = ["router", "content", "combat", "synth"];
let stageTimer = null;
function runStages() {
  $("#stages").hidden = false;
  $$(".stage").forEach(s => s.className = "stage");
  let i = 0;
  const step = () => {
    if (i > 0) $(`.stage[data-k="${STAGES[i-1]}"]`).className = "stage done";
    if (i < STAGES.length) $(`.stage[data-k="${STAGES[i]}"]`).className = "stage run";
    i++;
    if (i <= STAGES.length) stageTimer = setTimeout(step, 1400);
  };
  step();
}
function endStages() {
  clearTimeout(stageTimer);
  $$(".stage").forEach(s => s.className = "stage done");
}

/* ── ask ──────────────────────────────────────────────────────────────── */
async function ask() {
  const query = $("#q").value.trim();
  if (!query) { $("#q").focus(); return; }

  $("#ask").disabled = true;
  $("#alerts").innerHTML = "";
  $("#results").hidden = true;
  runStages();

  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, threshold: parseFloat($("#threshold").value) }),
    });
    const data = await res.json();
    endStages();
    if (!res.ok) { alertBox("bad", esc(data.detail || "Request failed")); return; }
    render(data);
  } catch (e) {
    endStages();
    alertBox("bad", "Could not reach the server: " + esc(e.message));
  } finally {
    $("#ask").disabled = false;
  }
}

function alertBox(kind, html) {
  $("#alerts").insertAdjacentHTML("beforeend", `<div class="alert ${kind}">${html}</div>`);
}

/* ── render ───────────────────────────────────────────────────────────── */
function render(d) {
  if (d.injection_detected) {
    alertBox("warn", "<b>Prompt injection detected in your question.</b> " +
      "Engine 3 locked each persona and the synthesizer was told to report the " +
      "attempt rather than obey it.");
  }
  if (d.warnings?.length) {
    alertBox("warn", "<b>Engine warnings</b><ul>" +
      d.warnings.map(w => `<li>${esc(w)}</li>`).join("") + "</ul>");
  }

  const b = d.best_answer, r = d.engines.router,
        c = d.engines.content, k = d.engines.combat;

  const out = [];

  /* best answer */
  out.push(`<article class="card best">
    <h2>Best answer
      <span class="badge ${esc(b.confidence)}">${esc(b.confidence)} confidence</span>
      ${b.mode === "extractive" ? `<span class="badge">extractive</span>` : ""}
      ${d.injection_detected ? `<span class="badge shield">injection blocked</span>` : ""}
      <span class="ms">${d.total_ms} ms total</span>
    </h2>
    <p class="answer">${esc(b.answer)}</p>
    ${b.key_points?.length ? `<ul class="points">${
      b.key_points.map(p => `<li>${esc(p)}</li>`).join("")}</ul>` : ""}
    ${b.disagreement ? `<div class="disagree"><b>Where the engines disagree:</b> ${
      esc(b.disagreement)}</div>` : ""}
  </article>`);

  /* engine 1 */
  const max = Math.max(0.0001, ...r.ranking.map(x => Math.abs(x.score)));
  out.push(`<details class="card" open>
    <summary>Engine 1 — persona router
      <span class="badge">${esc(r.mode)}</span>
      <span class="ms">${r.ms} ms · threshold ${r.threshold.toFixed(2)}</span>
    </summary>
    <div class="rank">${r.ranking.map(x => {
      const hit = r.selected.some(s => s.bot_id === x.bot_id);
      const w = Math.max(0, x.score) / max * 100;
      return `<div class="row ${hit ? "hit" : ""}">
        <span class="nm" title="${esc(x.description)}">${esc(x.name)}</span>
        <span class="bar"><i style="width:${w.toFixed(1)}%"></i></span>
        <span class="sc">${x.score.toFixed(3)}</span>
      </div>`;
    }).join("")}</div>
  </details>`);

  /* engine 2 */
  out.push(`<details class="card" open>
    <summary>Engine 2 — retrieval + persona drafts
      <span class="ms">${c.ms} ms</span>
    </summary>
    <div>
      ${c.takes.length ? c.takes.map(t => `<div class="take">
        <div class="who">${esc(t.name)} <small>sim ${t.score.toFixed(3)} · ${t.ms} ms</small></div>
        ${t.error ? `<p class="err">${esc(t.error)}</p>`
                  : `<p>${esc(t.answer)}</p>`}
      </div>`).join("") : `<p class="take" style="color:var(--dim)">Skipped — no LLM available.</p>`}
      <div class="evidence"><b>Retrieved:</b> ${esc(c.evidence)}</div>
    </div>
  </details>`);

  /* engine 3 */
  out.push(`<details class="card">
    <summary>Engine 3 — thread RAG + injection defense
      ${k.injection_detected ? `<span class="badge shield">injection</span>` : ""}
      <span class="ms">${k.ms} ms</span>
    </summary>
    <div>
      ${k.replies.length ? k.replies.map(x => `<div class="take">
        <div class="who">${esc(x.name)} <small>${x.ms} ms${
          x.injection_detected ? " · persona locked" : ""}</small></div>
        ${x.error ? `<p class="err">${esc(x.error)}</p>` : `<p>${esc(x.reply)}</p>`}
      </div>`).join("") : `<p class="take" style="color:var(--dim)">Skipped — no LLM available.</p>`}
      ${k.thread_context.length ? `<div class="evidence"><b>Thread context given to each bot:</b><br>${
        k.thread_context.map(h => `${esc(h.author)}: ${esc(h.text)}`).join("<br>")}</div>` : ""}
    </div>
  </details>`);

  /* raw */
  out.push(`<details class="card">
    <summary>Raw JSON trace</summary>
    <pre class="json">${esc(JSON.stringify(d, null, 2))}</pre>
  </details>`);

  const box = $("#results");
  box.innerHTML = out.join("");
  box.hidden = false;
  box.scrollIntoView({ behavior: "smooth", block: "start" });
}

/* ── wiring ───────────────────────────────────────────────────────────── */
$("#ask").addEventListener("click", ask);
$("#q").addEventListener("keydown", e => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") ask();
});
$("#threshold").addEventListener("input", e => {
  $("#tv").textContent = parseFloat(e.target.value).toFixed(2);
});
$$(".chip").forEach(ch => ch.addEventListener("click", () => {
  $("#q").value = ch.textContent.trim();
  $("#q").focus();
}));
checkHealth();
