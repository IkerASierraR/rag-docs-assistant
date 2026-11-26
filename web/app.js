// Browser side of the RAG pipeline: query embedding, vector search, generation.
import { pipeline } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.0.2";

const EMBED_MODEL = "Xenova/all-MiniLM-L6-v2"; // same weights as sentence-transformers/all-MiniLM-L6-v2
const GEN_MODEL = "Xenova/LaMini-Flan-T5-248M";
const CHUNK_SIZE = 500;
const OVERLAP = 100;

const $ = (id) => document.getElementById(id);
const store = []; // { source, index, text, embedding: Float32Array }
let embedder, generator;

const EXAMPLES = [
  "What is Retrieval-Augmented Generation?",
  "Why do we split documents into chunks?",
  "What is cosine similarity?",
  "How is the app deployed?",
];

function normalize(v) {
  let n = 0;
  for (const x of v) n += x * x;
  n = Math.sqrt(n) || 1;
  return Float32Array.from(v, (x) => x / n);
}

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

async function embed(text) {
  const out = await embedder(text, { pooling: "mean", normalize: true });
  return Float32Array.from(out.data);
}

// Same idea as chunk_text() in rag.py.
function chunkText(text) {
  const pieces = text.replace(/\s+\n/g, "\n").trim().split(/(?<=[.!?])\s+|\n{2,}/);
  const chunks = [];
  let current = "";
  for (let piece of pieces) {
    piece = piece.trim();
    if (!piece) continue;
    if (current.length + piece.length + 1 <= CHUNK_SIZE) { current = `${current} ${piece}`.trim(); continue; }
    if (current) { chunks.push(current); current = current.slice(-OVERLAP); }
    while (piece.length > CHUNK_SIZE) { chunks.push(piece.slice(0, CHUNK_SIZE)); piece = piece.slice(CHUNK_SIZE - OVERLAP); }
    current = `${current} ${piece}`.trim();
  }
  if (current) chunks.push(current);
  return chunks;
}

function search(qvec, k) {
  return store
    .map((c) => ({ c, score: dot(c.embedding, qvec) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, k);
}

function buildPrompt(question, hits) {
  const context = hits.map((h) => h.c.text).join("\n---\n");
  return `Answer the question using only the context below. If the answer is not in the context, say "I don't know".\n\nContext:\n${context}\n\nQuestion: ${question}\nAnswer:`;
}

function updateKb() {
  const files = new Set(store.map((c) => c.source)).size;
  $("kb").textContent = `Knowledge base: ${store.length} chunks from ${files} files.`;
}

async function ask() {
  const question = $("q").value.trim();
  if (!question) return;
  $("ask").disabled = true;
  $("answer").className = "status";
  $("answer").textContent = "Retrieving…";
  $("sources").innerHTML = "";
  try {
    const hits = search(await embed(question), Number($("k").value));
    for (const h of hits) {
      const div = document.createElement("div");
      div.className = "source";
      const b = document.createElement("b");
      b.textContent = `${h.c.source} · chunk ${h.c.index} · score ${h.score.toFixed(2)}`;
      div.append(b, document.createTextNode(h.c.text.slice(0, 300) + (h.c.text.length > 300 ? "…" : "")));
      $("sources").append(div);
    }
    $("answer").textContent = "Generating…";
    const out = await generator(buildPrompt(question, hits), { max_new_tokens: 200 });
    $("answer").className = "";
    $("answer").textContent = out[0].generated_text.trim();
  } catch (err) {
    $("answer").textContent = `Error: ${err.message}`;
  } finally {
    $("ask").disabled = false;
  }
}

async function addFiles(files) {
  for (const file of files) {
    const text = await file.text();
    const chunks = chunkText(text);
    for (let i = 0; i < chunks.length; i++) {
      $("kb").textContent = `Embedding ${file.name} (${i + 1}/${chunks.length})…`;
      store.push({ source: file.name, index: i, text: chunks[i], embedding: await embed(chunks[i]) });
    }
  }
  updateKb();
}

async function init() {
  for (const ex of EXAMPLES) {
    const b = document.createElement("button");
    b.className = "chip";
    b.textContent = ex;
    b.onclick = () => { $("q").value = ex; if (!$("ask").disabled) ask(); };
    $("examples").append(b);
  }
  $("k").oninput = () => ($("kval").textContent = $("k").value);
  $("ask").onclick = ask;
  $("q").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(); } });
  $("files").onchange = (e) => addFiles(e.target.files);

  const index = await (await fetch("index.json")).json();
  for (const c of index.chunks) store.push({ ...c, embedding: normalize(c.embedding) });
  updateKb();

  $("answer").textContent = "Downloading models (first visit only, ~150 MB)…";
  [embedder, generator] = await Promise.all([
    pipeline("feature-extraction", EMBED_MODEL),
    pipeline("text2text-generation", GEN_MODEL),
  ]);
  $("answer").textContent = "Ready. Ask a question.";
  $("ask").disabled = false;
  $("files").disabled = false;
}

init().catch((err) => ($("answer").textContent = `Failed to load: ${err.message}`));
