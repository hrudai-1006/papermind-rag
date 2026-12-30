const state = {
  collection: "arxiv",
  stats: null,
};

const EXAMPLES = {
  arxiv: [
    "How does LoRA reduce GPU memory usage during fine-tuning of large language models?",
    "Compare retrieval-augmented generation approaches that reduce hallucinations in LLMs.",
    "How do diffusion models improve sample efficiency or inference speed?",
    "What methods make vision-language models better at spatial reasoning?",
  ],
  finance: [
    "What was NVIDIA's total revenue and gross profit for fiscal year 2025 compared to 2024?",
    "What were Apple's total net sales for Products and Services in the twelve months ended September 28, 2024?",
    "What did the Federal Reserve report for 12-month PCE inflation in April 2025?",
    "How did the November 2024 Financial Stability Report describe asset valuations and the yen-carry trade?",
  ],
};

const STAGE_COLORS = {
  embed_ms: "#0f4c81",
  dense_ms: "#2563eb",
  sparse_ms: "#0d9488",
  rrf_ms: "#7c3aed",
  fetch_ms: "#64748b",
  rerank_ms: "#d97706",
  generate_ms: "#16a34a",
};

const STAGE_LABELS = {
  embed_ms: "embed",
  dense_ms: "dense",
  sparse_ms: "fts5",
  rrf_ms: "rrf",
  fetch_ms: "fetch",
  rerank_ms: "rerank",
  generate_ms: "synth",
};

function esc(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function renderMarkdownAnswer(text, sources) {
  const byId = new Map((sources || []).map((s) => [s.id, s]));
  const linkCites = (html) =>
    html.replace(/\[([A-Za-z0-9._\-]+)\]/g, (m, id) => {
      const src = byId.get(id);
      if (!src) return m;
      return `<a class="cite" href="${esc(src.url)}" target="_blank" rel="noopener">[${esc(id)}]</a>`;
    });

  const formatInline = (line) => {
    let out = esc(line);
    out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    return linkCites(out);
  };

  const lines = String(text || "").split("\n");
  const html = [];
  let inList = false;
  for (const raw of lines) {
    const ln = raw.trim();
    if (!ln) {
      if (inList) { html.push("</ul>"); inList = false; }
      continue;
    }
    if (ln.startsWith("- ")) {
      if (!inList) { html.push("<ul>"); inList = true; }
      html.push(`<li>${formatInline(ln.slice(2))}</li>`);
    } else {
      if (inList) { html.push("</ul>"); inList = false; }
      html.push(`<p>${formatInline(ln)}</p>`);
    }
  }
  if (inList) html.push("</ul>");
  return html.join("");
}

function renderSnippetWithTables(snippet) {
  const lines = String(snippet || "").split("\n");
  const out = [];
  let tableBuf = [];
  const flushTable = () => {
    if (!tableBuf.length) return;
    const rows = tableBuf
      .map((r) => r.trim())
      .filter((r) => !/^\|[\s\-:|]+\|$/.test(r))
      .map((r) => r.replace(/^\||\|$/g, "").split("|").map((c) => c.trim()));
    if (rows.length >= 2) {
      const header = rows[0].map((c) => `<th>${esc(c)}</th>`).join("");
      const body = rows.slice(1).map((r) => {
        const tds = r.map((c) => {
          const isNum = /^[\$\(\-\+—–]?\d[\d,.\)]*%?$/.test(c);
          return `<td${isNum ? ' class="num"' : ""}>${esc(c)}</td>`;
        }).join("");
        return `<tr>${tds}</tr>`;
      }).join("");
      out.push(`<div class="md-table-wrap"><table class="data-table"><thead><tr>${header}</tr></thead><tbody>${body}</tbody></table></div>`);
    } else {
      out.push(`<div class="source-snippet">${esc(tableBuf.join("\n"))}</div>`);
    }
    tableBuf = [];
  };
  const proseBuf = [];
  const flushProse = () => {
    if (!proseBuf.length) return;
    out.push(`<div class="source-snippet">${esc(proseBuf.join("\n"))}</div>`);
    proseBuf.length = 0;
  };

  for (const ln of lines) {
    if (ln.trim().startsWith("|") && ln.trim().endsWith("|")) {
      flushProse();
      tableBuf.push(ln);
    } else {
      flushTable();
      proseBuf.push(ln);
    }
  }
  flushTable();
  flushProse();
  return out.join("");
}

function renderSourceCard(s, showDelta = false) {
  const typeClass = ["table", "figure", "prose"].includes(s.primary_category)
    ? `type-${s.primary_category}`
    : "";
  let deltaBadge = "";
  if (showDelta) {
    if (s.prev_rank == null) {
      deltaBadge = `<span class="badge delta-up">new from pool</span>`;
    } else if (s.rank_delta > 0) {
      deltaBadge = `<span class="badge delta-up">&uarr; +${s.rank_delta} (was #${s.prev_rank})</span>`;
    } else if (s.rank_delta < 0) {
      deltaBadge = `<span class="badge delta-down">&darr; ${s.rank_delta} (was #${s.prev_rank})</span>`;
    } else {
      deltaBadge = `<span class="badge type-prose">= #${s.prev_rank}</span>`;
    }
  }
  const scoreLabel = Number.isFinite(s.score) ? s.score.toFixed(3) : "";
  const url = s.url ? esc(s.url) : "#";
  return `
    <article class="source-card">
      <div class="source-head">
        <h3 class="source-title">#${s.rank} &middot; <a href="${url}" target="_blank" rel="noopener">${esc(s.title)}</a></h3>
        <span class="mono meta-text">${scoreLabel}</span>
      </div>
      <div class="source-meta">
        <span class="mono">${esc(s.id)}</span>
        <span class="badge ${typeClass}">${esc(s.primary_category || "doc")}</span>
        ${s.year ? `<span>${esc(s.year)}</span>` : ""}
        ${deltaBadge}
      </div>
      ${renderSnippetWithTables(s.snippet)}
    </article>
  `;
}

function renderTrace(trace) {
  const bar = document.getElementById("trace-bar");
  const legend = document.getElementById("trace-legend");
  const summary = document.getElementById("trace-summary");
  const keys = Object.keys(STAGE_COLORS);
  const total = keys.reduce((acc, k) => acc + (Number(trace[k]) || 0), 0) || 1;
  summary.textContent = `retrieval ${trace.total_ms} ms | total ${trace.pipeline_total_ms ?? trace.total_ms} ms${trace.cache_hit ? " (cache hit)" : ""}`;
  bar.innerHTML = keys
    .map((k) => {
      const v = Number(trace[k]) || 0;
      if (v <= 0) return "";
      const pct = Math.max((v / total) * 100, 1.5);
      return `<div class="trace-seg" style="width:${pct}%;background:${STAGE_COLORS[k]}" title="${STAGE_LABELS[k]}: ${v} ms"></div>`;
    })
    .join("");
  legend.innerHTML = keys
    .filter((k) => (Number(trace[k]) || 0) > 0)
    .map((k) => `<span><span class="legend-dot" style="background:${STAGE_COLORS[k]}"></span>${STAGE_LABELS[k]} ${Number(trace[k]).toFixed(1)}ms</span>`)
    .join("");
}

function populateFilters() {
  const col = state.stats?.collections?.[state.collection];
  const catSel = document.getElementById("cat-select");
  const yrSel = document.getElementById("year-select");
  catSel.innerHTML = `<option value="">All categories</option>`;
  yrSel.innerHTML = `<option value="">All years</option>`;
  if (col?.categories) {
    Object.entries(col.categories).forEach(([k, v]) => {
      catSel.innerHTML += `<option value="${esc(k)}">${esc(k)} (${v.toLocaleString()})</option>`;
    });
  }
  if (col?.years && col.years.length === 2) {
    for (let y = col.years[1]; y >= col.years[0]; y--) {
      yrSel.innerHTML += `<option value="${y}">${y}</option>`;
    }
  }
  const chips = document.getElementById("example-chips");
  chips.innerHTML = (EXAMPLES[state.collection] || [])
    .map((q) => `<button type="button" class="chip">${esc(q)}</button>`)
    .join("");
  chips.querySelectorAll(".chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("query-input").value = btn.textContent;
      runQuery();
    });
  });
}

async function loadStats() {
  try {
    const res = await fetch("/api/stats");
    const data = await res.json();
    state.stats = data;
    const ax = data.collections?.arxiv?.count;
    const fn = data.collections?.finance?.count;
    document.getElementById("pill-arxiv").textContent = ax ? `ArXiv: ${ax.toLocaleString()}` : "ArXiv: offline";
    document.getElementById("pill-finance").textContent = fn ? `Finance: ${fn.toLocaleString()} chunks` : "Finance: offline";
    populateFilters();
  } catch (err) {
    document.getElementById("pill-arxiv").textContent = "API offline";
  }
}

function getRequestPayload(question) {
  const cat = document.getElementById("cat-select").value;
  const yr = document.getElementById("year-select").value;
  const mode = document.getElementById("mode-select").value;
  return {
    question,
    collection: state.collection,
    mode,
    rerank: mode === "hybrid_rerank",
    top_k: 32,
    categories: cat ? [cat] : null,
    year_min: yr ? Number(yr) : null,
    year_max: yr ? Number(yr) : null,
  };
}

function setLoading(on, msg = "Retrieving and reranking candidates...") {
  document.getElementById("loading-bar").classList.toggle("hidden", !on);
  document.getElementById("loading-text").textContent = msg;
  document.getElementById("btn-ask").disabled = on;
  document.getElementById("btn-compare").disabled = on;
}

function showError(msg) {
  const el = document.getElementById("error-banner");
  el.textContent = msg;
  el.classList.toggle("hidden", !msg);
}

async function runQuery() {
  const q = document.getElementById("query-input").value.trim();
  if (!q) return;
  showError("");
  document.getElementById("compare-panel").classList.add("hidden");
  document.getElementById("result-panel").classList.add("hidden");
  setLoading(true);
  try {
    const res = await fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(getRequestPayload(q)),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || "Request failed");
    }
    const data = await res.json();
    const badge = document.getElementById("decision-badge");
    badge.textContent = data.decision;
    badge.className = "badge" + (data.refused ? " refused" : "");
    document.getElementById("meta-query").textContent =
      data.rewritten ? `rewritten -> "${data.query_used}"` : `mode: ${data.mode}`;
    document.getElementById("meta-total-ms").textContent = `${data.trace.pipeline_total_ms} ms`;
    document.getElementById("answer-body").innerHTML = renderMarkdownAnswer(data.answer, data.sources);
    renderTrace(data.trace);
    document.getElementById("sources-count").textContent = `${data.sources.length} passages`;
    document.getElementById("sources-list").innerHTML = data.sources.map((s) => renderSourceCard(s)).join("");
    document.getElementById("result-panel").classList.remove("hidden");
  } catch (err) {
    showError(err.message);
  } finally {
    setLoading(false);
  }
}

async function runCompare() {
  const q = document.getElementById("query-input").value.trim();
  if (!q) return;
  showError("");
  document.getElementById("result-panel").classList.add("hidden");
  document.getElementById("compare-panel").classList.add("hidden");
  setLoading(true, "Comparing Hybrid RRF before vs after cross-encoder reranking...");
  try {
    const payload = getRequestPayload(q);
    delete payload.mode;
    delete payload.rerank;
    const res = await fetch("/api/query/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || "Compare failed");
    }
    const data = await res.json();
    document.getElementById("compare-meta").textContent = `query: "${data.question}"`;
    document.getElementById("compare-before-ms").textContent = `${data.before.trace.total_ms} ms`;
    document.getElementById("compare-after-ms").textContent = `${data.after.trace.total_ms} ms`;
    document.getElementById("compare-before-list").innerHTML = data.before.sources.map((s) => renderSourceCard(s, false)).join("");
    document.getElementById("compare-after-list").innerHTML = data.after.sources.map((s) => renderSourceCard(s, true)).join("");
    document.getElementById("compare-panel").classList.remove("hidden");
  } catch (err) {
    showError(err.message);
  } finally {
    setLoading(false);
  }
}

function fmtPct(v) {
  return v == null ? "-" : Number(v).toFixed(4);
}

async function loadBenchmarks() {
  const box = document.getElementById("bench-content");
  try {
    const res = await fetch("/api/results");
    const data = await res.json();
    const parts = [];

    if (data.arxiv) {
      const ax = data.arxiv;
      const full = ax.ablations_test?.hybrid_rrf_rerank_sq8 || {};
      const hyb = ax.ablations_test?.hybrid_rrf_sq8_default || ax.ablations_test?.hybrid_rrf_sq8_tuned || {};
      const ref = ax.refusal_test || {};
      const finRR = data.finance?.summary?.hybrid_rerank || {};
      const finHyb = data.finance?.summary?.hybrid || {};
      parts.push(`
        <div class="kpi-grid">
          <div class="kpi"><div class="kpi-label">ArXiv Corpus</div><div class="kpi-val">${(ax.manifest?.corpus_size || 0).toLocaleString()}</div><div class="kpi-sub">cs.AI, cs.LG, cs.CV, cs.CL, stat.ML</div></div>
          <div class="kpi"><div class="kpi-label">ArXiv Hybrid MRR@10</div><div class="kpi-val">${fmtPct(hyb["mrr@10"])}</div><div class="kpi-sub">reranked: ${fmtPct(full["mrr@10"])} | p50 ${hyb.p50_ms ?? "-"} ms</div></div>
          <div class="kpi"><div class="kpi-label">Finance Rerank MRR@10</div><div class="kpi-val">${fmtPct(finRR.mrr_at_10)}</div><div class="kpi-sub">up from ${fmtPct(finHyb.mrr_at_10)} pre-rerank</div></div>
          <div class="kpi"><div class="kpi-label">CRAG Refusal F1</div><div class="kpi-val">${fmtPct(ref.refusal_f1)}</div><div class="kpi-sub">AUROC ${fmtPct(ref.auroc)}</div></div>
          <div class="kpi"><div class="kpi-label">FAISS SQ8 Size</div><div class="kpi-val">${ax.system?.faiss_mb ?? "-"} MB</div><div class="kpi-sub">${ax.manifest?.compression_ratio ?? "-"}x smaller than fp32</div></div>
        </div>
      `);
      if (ax.ablations_test) {
        const rows = Object.entries(ax.ablations_test).map(([name, m]) => `
          <tr>
            <td class="mono">${esc(name)}</td>
            <td class="num">${fmtPct(m["hit@1"])}</td>
            <td class="num">${fmtPct(m["hit@5"])}</td>
            <td class="num">${fmtPct(m["recall@10"])}</td>
            <td class="num">${fmtPct(m["mrr@10"])}</td>
            <td class="num">${fmtPct(m["ndcg@10"])}</td>
            <td class="num">${m.p50_ms ?? "-"} ms</td>
            <td class="num">${m.p95_ms ?? "-"} ms</td>
          </tr>
        `).join("");
        parts.push(`
          <div class="bench-section">
            <h3>30K ArXiv Retrieval Ablation (untouched test split)</h3>
            <div class="md-table-wrap"><table class="data-table">
              <thead><tr><th>Pipeline</th><th class="num">Hit@1</th><th class="num">Hit@5</th><th class="num">Recall@10</th><th class="num">MRR@10</th><th class="num">NDCG@10</th><th class="num">p50</th><th class="num">p95</th></tr></thead>
              <tbody>${rows}</tbody>
            </table></div>
          </div>
        `);
      }
    }

    if (data.finance?.summary) {
      const fRows = Object.entries(data.finance.summary).map(([name, m]) => `
        <tr>
          <td class="mono">${esc(name)}</td>
          <td class="num">${fmtPct(m.page_hit_at_5)}</td>
          <td class="num">${fmtPct(m.mrr_at_10)}</td>
          <td class="num">${fmtPct(m.context_precision)}</td>
          <td class="num">${fmtPct(m.context_recall)}</td>
          <td class="num">${fmtPct(m.anchor_recall)}</td>
          <td class="num">${fmtPct(m.faithfulness)}</td>
          <td class="num">${fmtPct(m.pass_rate)}</td>
        </tr>
      `).join("");
      parts.push(`
        <div class="bench-section">
          <h3>Financial PDFs — Before vs After Reranking (RAGAS-compatible, n=${data.finance.n})</h3>
          <div class="md-table-wrap"><table class="data-table">
            <thead><tr><th>Pipeline</th><th class="num">Page Hit@5</th><th class="num">MRR@10</th><th class="num">Ctx Prec.</th><th class="num">Ctx Recall</th><th class="num">Anchor Recall</th><th class="num">Faithfulness</th><th class="num">Pass Rate</th></tr></thead>
            <tbody>${fRows}</tbody>
          </table></div>
        </div>
      `);
    }

    if (data.index_benchmark) {
      const iRows = data.index_benchmark.map((r) => `
        <tr>
          <td class="mono">${esc(r.index_type)}</td>
          <td class="num">${r.disk_mb} MB</td>
          <td class="num">${r.compression_ratio}x</td>
          <td class="num">${fmtPct(r["recall@10_vs_flat"])}</td>
          <td class="num">${r.p50_ms} ms</td>
          <td class="num">${r.p95_ms} ms</td>
        </tr>
      `).join("");
      parts.push(`
        <div class="bench-section">
          <h3>FAISS Index Compression Benchmark (30,000 x 384-dim BGE-small)</h3>
          <div class="md-table-wrap"><table class="data-table">
            <thead><tr><th>Index Type</th><th class="num">Disk Size</th><th class="num">Compression</th><th class="num">Recall@10 vs Flat</th><th class="num">p50</th><th class="num">p95</th></tr></thead>
            <tbody>${iRows}</tbody>
          </table></div>
        </div>
      `);
    }

    box.innerHTML = parts.length ? parts.join("") : `<p class="meta-text">No benchmark artifacts generated yet. Run <code>python eval.py</code>.</p>`;
  } catch (err) {
    box.innerHTML = `<p class="meta-text">Could not load benchmark results.</p>`;
  }
}

// Event bindings
document.querySelectorAll(".tab[data-tab]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    document.querySelectorAll(".tab[data-tab]").forEach((b) => {
      b.classList.toggle("active", b === btn);
      b.setAttribute("aria-selected", String(b === btn));
    });
    document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
    document.getElementById(`view-${target}`).classList.add("active");
    if (target === "benchmarks") loadBenchmarks();
  });
});

document.querySelectorAll("#collection-switch .seg").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.collection = btn.dataset.collection;
    document.querySelectorAll("#collection-switch .seg").forEach((b) => b.classList.toggle("active", b === btn));
    document.getElementById("result-panel").classList.add("hidden");
    document.getElementById("compare-panel").classList.add("hidden");
    populateFilters();
  });
});

document.getElementById("query-form").addEventListener("submit", (e) => {
  e.preventDefault();
  runQuery();
});
document.getElementById("btn-compare").addEventListener("click", runCompare);

document.getElementById("upload-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fileInput = document.getElementById("pdf-file");
  const statusEl = document.getElementById("upload-status");
  const previewEl = document.getElementById("upload-preview");
  if (!fileInput.files.length) return;
  const formData = new FormData();
  formData.append("file", fileInput.files[0]);
  statusEl.textContent = "Parsing tables, figure captions, and prose...";
  statusEl.classList.remove("hidden");
  previewEl.innerHTML = "";
  try {
    const res = await fetch("/api/ingest/pdf", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");
    const st = data.stats;
    statusEl.textContent = `Indexed ${st.file} (${st.pages} pages -> ${st.chunks} chunks: ${st.table} tables, ${st.figure} figures, ${st.prose} prose) in ${data.elapsed_ms} ms.`;
    previewEl.innerHTML = (data.preview || []).map((c, i) =>
      renderSourceCard({
        rank: i + 1,
        id: c.id,
        title: c.title,
        primary_category: c.type,
        snippet: c.snippet,
        score: NaN,
        url: `/uploads/${encodeURIComponent(st.file)}`,
      })
    ).join("");
    loadStats();
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
  }
});

loadStats();
