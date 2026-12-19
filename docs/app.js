// DocQA showcase — runs the project's retrieval step in the browser.
// Same embedding model (all-MiniLM-L6-v2), same 4-sentence sliding windows,
// and cosine top-k search equivalent to the FAISS IndexFlatIP in the repo.

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";
const MODEL_ID = "Xenova/all-MiniLM-L6-v2";
const DOC_COLORS = ["#172033", "#1F7A74", "#7A4E9A", "#B0662B"];
const NO_MATCH = 0.2;

const RAG_PROMPT = (context, question) => `You are a helpful assistant. Based on the context below, answer the question clearly.

Context:
${context}

Question: ${question}
If the answer is not directly in the text, say "Not found in the provided context."
Answer:`;

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const c of children) if (c != null) node.append(c);
  return node;
}

const state = {
  corpus: null,
  extractor: null,
  loading: null,
  chunkVecs: null,
  sentVecs: null,   // sentVecs[doc][sentence]
  pca: null,
  activeDoc: 0,
  hits: null,
  best: null,
};

// ---------- Static sections ----------

function renderExtract() {
  const doc = state.corpus.documents.find((d) => d.folder.endsWith("extracted_texts"));
  if (!doc) return;
  $("#extract-preview").textContent = doc.text;
  $("#fact-chars").textContent = `${doc.text.length.toLocaleString()} characters`;
}

function renderSummaries() {
  const tabs = $$(".tabs [role=tab]");
  const show = (btn) => {
    const doc = state.corpus.documents.find((d) => d.label === btn.dataset.doc);
    tabs.forEach((t) => {
      t.setAttribute("aria-selected", String(t === btn));
      t.tabIndex = t === btn ? 0 : -1;
    });
    $("#summary-panel").setAttribute("aria-labelledby", btn.id);
    $("#summary-text").textContent = doc ? doc.text : "This summary isn't in the corpus.";
    $("#summary-file").textContent = doc ? `${doc.folder}/${doc.file}` : "";
  };
  tabs.forEach((btn, i) => {
    btn.addEventListener("click", () => show(btn));
    btn.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      const next = tabs[(i + (e.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length];
      next.focus();
      show(next);
    });
  });
  show(tabs[0]);
}

function chunksOf(docId) {
  return state.corpus.chunks.filter((c) => c.doc === docId);
}

function renderWindowDemo() {
  const doc = state.corpus.documents.find((d) => d.folder.endsWith("extracted_texts")) || state.corpus.documents[0];
  const chunks = chunksOf(doc.id);
  const list = $("#window-sentences");
  doc.sentences.forEach((s) => list.append(el("li", { text: s })));
  const range = $("#window-pos");
  range.max = String(chunks.length - 1);
  const update = () => {
    const c = chunks[Number(range.value)];
    $$("li", list).forEach((li, i) => {
      li.classList.toggle("in", i >= c.start && i < c.end);
      li.classList.toggle("first", i === c.start);
    });
    $("#window-out").textContent = `Chunk ${Number(range.value) + 1} of ${chunks.length}`;
    const first = list.children[c.start];
    list.scrollTo({ top: first.offsetTop - 12, behavior: "smooth" });
  };
  range.addEventListener("input", update);
  update();
}

function renderStats() {
  const body = $("#stats-body");
  let sTotal = 0, cTotal = 0;
  state.corpus.documents.forEach((d) => {
    const n = chunksOf(d.id).length;
    sTotal += d.sentences.length;
    cTotal += n;
    body.append(el("tr", {},
      el("th", { scope: "row" }, el("span", { class: "swatch", style: `background:${DOC_COLORS[d.id % 4]}` }), d.label),
      el("td", { text: String(d.sentences.length) }),
      el("td", { text: String(n) })));
  });
  $("#stats-sent").textContent = String(sTotal);
  $("#stats-chunks").textContent = String(cTotal);

  const legend = $("#map-legend");
  state.corpus.documents.forEach((d) => legend.append(
    el("li", {}, el("span", { class: "swatch", style: `background:${DOC_COLORS[d.id % 4]}` }), d.label)));
  legend.append(el("li", {}, el("span", { class: "swatch", style: "background:#FFE14D;outline:1.5px solid #172033" }), "Your question"));
}

// ---------- Document viewer ----------

function renderViewerTabs() {
  const wrap = $("#viewer-tabs");
  wrap.replaceChildren();
  state.corpus.documents.forEach((d) => {
    const hits = state.hits ? state.hits.filter((h) => state.corpus.chunks[h.i].doc === d.id).length : 0;
    const btn = el("button", {
      role: "tab", type: "button", "aria-selected": String(d.id === state.activeDoc),
      tabindex: d.id === state.activeDoc ? "0" : "-1",
      onclick: () => { state.activeDoc = d.id; renderViewer(); },
    }, d.label, hits ? el("span", { class: "hits", "aria-label": `${hits} matches`, text: String(hits) }) : null);
    wrap.append(btn);
  });
}

function sentenceLevels(docId) {
  const levels = new Map();
  if (!state.hits) return levels;
  state.hits.forEach((h, rank) => {
    const c = state.corpus.chunks[h.i];
    if (c.doc !== docId) return;
    for (let s = c.start; s < c.end; s++) {
      if (!levels.has(s) || levels.get(s) > rank) levels.set(s, rank);
    }
  });
  return levels;
}

function renderViewer(scrollToSentence) {
  renderViewerTabs();
  const doc = state.corpus.documents[state.activeDoc];
  const page = $("#viewer-page");
  const levels = sentenceLevels(doc.id);
  page.replaceChildren(el("p", { class: "file", text: `${doc.folder}/${doc.file}` }));
  const body = el("div");
  const segs = doc.split === "fixed" ? doc.display : doc.sentences;
  segs.forEach((s, i) => {
    const cls = ["s"];
    if (levels.has(i)) cls.push(`h${Math.min(levels.get(i) + 1, 3)}`);
    if (state.best && state.best.doc === doc.id && state.best.s === i) cls.push("best");
    body.append(el("span", { class: cls.join(" "), "data-s": String(i), text: s }));
    if (doc.split !== "fixed") body.append(" ");
  });
  page.append(body);

  let target = scrollToSentence;
  if (target == null && levels.size) {
    target = [...levels.entries()].sort((a, b) => a[1] - b[1] || a[0] - b[0])[0][0];
  }
  const node = target != null ? page.querySelector(`[data-s="${target}"]`) : null;
  page.scrollTo({ top: node ? Math.max(node.offsetTop - 60, 0) : 0, behavior: node ? "smooth" : "auto" });
}

// ---------- Model ----------

function setStep(step, status) {
  const li = $(`#status [data-step="${step}"]`);
  li.classList.remove("active", "done", "skipped");
  if (status) li.classList.add(status);
}

function setProgress(text) {
  const p = $("#progress");
  p.hidden = !text;
  p.textContent = text || "";
}

async function embed(texts) {
  const out = await state.extractor(texts, { pooling: "mean", normalize: true });
  const [n, dim] = out.dims;
  const vecs = [];
  for (let i = 0; i < n; i++) vecs.push(out.data.slice(i * dim, (i + 1) * dim));
  return vecs;
}

async function embedAll(texts, label) {
  const vecs = [];
  for (let i = 0; i < texts.length; i += 8) {
    vecs.push(...(await embed(texts.slice(i, i + 8))));
    setProgress(`${label} ${Math.min(i + 8, texts.length)} of ${texts.length}`);
  }
  return vecs;
}

function loadModel() {
  if (state.loading) return state.loading;
  setStep("model", "active");
  const files = new Map();
  state.loading = (async () => {
    setProgress("Downloading the embedding model");
    const { pipeline, env } = await import(TRANSFORMERS_URL);
    env.allowLocalModels = false;
    state.extractor = await pipeline("feature-extraction", MODEL_ID, {
      progress_callback: (p) => {
        if (p.status !== "progress" || !p.total) return;
        files.set(p.file, p);
        let loaded = 0, total = 0;
        files.forEach((f) => { loaded += f.loaded; total += f.total; });
        setProgress(`Downloading the embedding model: ${(loaded / 1e6).toFixed(1)} of ${(total / 1e6).toFixed(1)} MB`);
      },
    });
    state.chunkVecs = await embedAll(state.corpus.chunks.map((c) => c.text), "Embedding chunks");
    const flat = state.corpus.documents.flatMap((d) => d.sentences.map((s) => ({ d: d.id, s })));
    const sv = await embedAll(flat.map((x) => x.s), "Embedding sentences");
    state.sentVecs = state.corpus.documents.map(() => []);
    flat.forEach((x, i) => state.sentVecs[x.d].push(sv[i]));
    state.pca = fitPCA(state.chunkVecs);
    drawMap();
    setProgress("");
    setStep("model", "done");
  })().catch((err) => {
    console.error(err);
    state.loading = null;
    setStep("model", null);
    setProgress("The embedding model couldn't load. Check your connection and reload the page.");
    throw err;
  });
  return state.loading;
}

// ---------- Retrieval ----------

const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

function search(qv, k) {
  return state.chunkVecs
    .map((v, i) => ({ i, score: dot(qv, v) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, k);
}

function bestSentence(qv, hits) {
  let best = null;
  const seen = new Set();
  for (const h of hits) {
    const c = state.corpus.chunks[h.i];
    for (let s = c.start; s < c.end; s++) {
      const key = `${c.doc}:${s}`;
      if (seen.has(key)) continue;
      seen.add(key);
      const score = dot(qv, state.sentVecs[c.doc][s]);
      if (!best || score > best.score) best = { doc: c.doc, s, score };
    }
  }
  return best;
}

async function generate(question, hits) {
  const key = $("#api-key").value.trim();
  const model = $("#model").value.trim() || "gpt-4o-mini";
  const context = hits.map((h) => state.corpus.chunks[h.i].text).join("\n");
  const res = await fetch("https://api.openai.com/v1/chat/completions", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${key}` },
    body: JSON.stringify({ model, messages: [{ role: "user", content: RAG_PROMPT(context, question) }] }),
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body?.error?.message || `OpenAI returned status ${res.status}`);
  }
  const data = await res.json();
  return { text: data.choices[0].message.content.trim(), model };
}

function renderResults() {
  const wrap = $("#results");
  wrap.replaceChildren();
  const max = Math.max(...state.hits.map((h) => h.score), 0.01);
  state.hits.forEach((h, rank) => {
    const c = state.corpus.chunks[h.i];
    const doc = state.corpus.documents[c.doc];
    const btn = el("button", {
      class: "result", type: "button", "aria-pressed": "false",
      "aria-label": `Passage ${rank + 1} from ${doc.label}, score ${h.score.toFixed(2)}. Show in document.`,
      onclick: () => {
        $$(".result", wrap).forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
        state.activeDoc = c.doc;
        renderViewer(c.start);
      },
    },
      el("span", { class: "rank", text: String(rank + 1) }),
      el("span", { class: "meta" },
        el("span", { class: "score", text: h.score.toFixed(2) }),
        el("span", { text: `${doc.label}, sentences ${c.start + 1} to ${c.end}` })),
      el("span", { class: "bar" }, el("i", { style: `width:${Math.max(4, (h.score / max) * 100)}%` })),
      el("span", { class: "snippet", text: c.text }));
    wrap.append(btn);
  });
}

function showAnswer(kind, text, note, isError = false) {
  const card = $("#answer-card");
  card.hidden = false;
  card.classList.toggle("error", isError);
  $("#answer-kind").textContent = kind;
  $("#answer-text").textContent = text;
  $("#answer-note").textContent = note;
}

async function ask(question) {
  question = question.trim();
  if (!question) return;
  const btn = $("#ask-btn");
  btn.disabled = true;
  btn.textContent = "Searching…";
  ["embed", "search", "generate"].forEach((s) => setStep(s, null));
  try {
    await loadModel();

    setStep("embed", "active");
    const [qv] = await embed([question]);
    setStep("embed", "done");

    setStep("search", "active");
    const k = Number($("#topk").value);
    state.hits = search(qv, k);
    state.best = bestSentence(qv, state.hits);
    state.activeDoc = state.corpus.chunks[state.hits[0].i].doc;
    setStep("search", "done");
    renderResults();
    renderViewer();
    drawMap(qv);

    const bestDoc = state.corpus.documents[state.best.doc];
    const extractive = bestDoc.sentences[state.best.s];
    const topScore = state.hits[0].score;
    const hasKey = $("#api-key").value.trim().length > 0;

    if (!hasKey) {
      setStep("generate", "skipped");
      if (topScore < NO_MATCH) {
        showAnswer("No close match", "Nothing in the indexed document matches this question closely.",
          `The best passage scored ${topScore.toFixed(2)}. Try asking about remote work, equipment, expenses, security or time off.`);
      } else {
        showAnswer("Best-matching passage", extractive,
          `From the ${bestDoc.label.toLowerCase()}, similarity ${state.best.score.toFixed(2)}. Add an OpenAI key above to have GPT write the answer from the ${k} highlighted passages.`);
      }
      return;
    }

    setStep("generate", "active");
    try {
      const { text, model } = await generate(question, state.hits);
      setStep("generate", "done");
      showAnswer("Answer", text, `Written by ${model} using only the ${k} highlighted passages.`);
    } catch (err) {
      setStep("generate", null);
      showAnswer("Best-matching passage", extractive,
        `OpenAI didn't return an answer: ${err.message}. Showing the best-matching passage instead.`, true);
    }
  } catch {
    showAnswer("Search didn't run", "The embedding model couldn't load, so the question wasn't searched.",
      "Check your connection and reload the page.", true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Ask";
  }
}

// ---------- Embedding map (PCA) ----------

function fitPCA(vecs) {
  const n = vecs.length, d = vecs[0].length;
  const mean = new Float32Array(d);
  vecs.forEach((v) => { for (let j = 0; j < d; j++) mean[j] += v[j] / n; });
  const X = vecs.map((v) => v.map((x, j) => x - mean[j]));
  const comps = [];
  for (let c = 0; c < 2; c++) {
    let v = new Float32Array(d).map((_, j) => Math.sin(j * 1.37 + c * 2.1));
    for (let it = 0; it < 200; it++) {
      const w = new Float32Array(d);
      X.forEach((row) => { const p = dot(row, v); for (let j = 0; j < d; j++) w[j] += p * row[j]; });
      comps.forEach((u) => { const p = dot(w, u); for (let j = 0; j < d; j++) w[j] -= p * u[j]; });
      const norm = Math.hypot(...w) || 1;
      v = w.map((x) => x / norm);
    }
    comps.push(v);
  }
  const project = (vec) => comps.map((u) => { let s = 0; for (let j = 0; j < d; j++) s += (vec[j] - mean[j]) * u[j]; return s; });
  const pts = vecs.map(project);
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  return { project, pts, bounds: [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)] };
}

function drawMap(qv) {
  if (!state.pca) return;
  const W = 1000, H = 440, P = 40;
  const [x0, x1, y0, y1] = state.pca.bounds;
  const sx = (x) => P + ((x - x0) / (x1 - x0 || 1)) * (W - 2 * P);
  const sy = (y) => H - P - ((y - y0) / (y1 - y0 || 1)) * (H - 2 * P);
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const NS = "http://www.w3.org/2000/svg";
  const svgEl = (tag, attrs) => {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    return n;
  };

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Scatter plot of chunk embeddings projected to two dimensions" });
  const hitSet = new Map((state.hits || []).map((h, r) => [h.i, r]));
  let q = null;
  if (qv && state.hits) {
    const [qx, qy] = state.pca.project(qv);
    q = [clamp(sx(qx), P / 2, W - P / 2), clamp(sy(qy), P / 2, H - P / 2)];
    state.hits.forEach((h) => {
      const [px, py] = state.pca.pts[h.i];
      svg.append(svgEl("line", { class: "map-link", x1: q[0], y1: q[1], x2: sx(px), y2: sy(py) }));
    });
  }
  state.pca.pts.forEach(([px, py], i) => {
    const c = state.corpus.chunks[i];
    const hit = hitSet.has(i);
    const dotEl = svgEl("circle", {
      class: `map-dot${hit ? " hit" : ""}`, cx: sx(px), cy: sy(py), r: hit ? 11 : 7,
      fill: DOC_COLORS[c.doc % 4], "fill-opacity": hit || !q ? 0.9 : 0.35,
    });
    const title = svgEl("title", {});
    title.textContent = `${state.corpus.documents[c.doc].label}, chunk ${i + 1}: ${c.text.slice(0, 160)}…`;
    dotEl.append(title);
    svg.append(dotEl);
  });
  if (q) {
    const r = 16, pts = [];
    for (let i = 0; i < 10; i++) {
      const a = -Math.PI / 2 + (i * Math.PI) / 5, rr = i % 2 ? r * 0.45 : r;
      pts.push(`${q[0] + rr * Math.cos(a)},${q[1] + rr * Math.sin(a)}`);
    }
    const star = svgEl("polygon", { points: pts.join(" "), fill: "#FFE14D", stroke: "#172033", "stroke-width": 2 });
    const t = svgEl("title", {});
    t.textContent = "Your question";
    star.append(t);
    svg.append(star);
  }
  const canvas = $("#map-canvas");
  canvas.replaceChildren(svg);
}

// ---------- Wiring ----------

function wire() {
  $("#ask-form").addEventListener("submit", (e) => {
    e.preventDefault();
    ask($("#question").value);
  });
  $$(".suggest button").forEach((b) => b.addEventListener("click", () => {
    $("#question").value = b.textContent;
    ask(b.textContent);
  }));
  const topk = $("#topk");
  topk.addEventListener("input", () => { $("#topk-out").textContent = topk.value; });
  $("#map-load").addEventListener("click", () => loadModel().catch(() => {}));
  $("#question").addEventListener("focus", () => loadModel().catch(() => {}), { once: true });

  // Start the download when the demo is about to be seen.
  const io = new IntersectionObserver((entries) => {
    if (entries.some((e) => e.isIntersecting)) {
      io.disconnect();
      loadModel().catch(() => {});
    }
  }, { rootMargin: "300px" });
  io.observe($("#answer"));
}

async function init() {
  const res = await fetch("corpus.json", { cache: "no-cache" });
  state.corpus = await res.json();
  renderExtract();
  renderSummaries();
  renderWindowDemo();
  renderStats();
  renderViewer();
  $("#search-step").textContent = `Search ${state.corpus.chunks.length} chunks`;
  wire();
}

init().catch((err) => {
  console.error(err);
  document.querySelector("#extract-preview").textContent = "The document data couldn't load. Reload the page to try again.";
});
