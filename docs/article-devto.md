Large Language Models are great at writing, but they don't know anything about *your* documents, and sometimes they confidently make things up. **Retrieval-Augmented Generation (RAG)** fixes both problems: before the model answers, we *retrieve* the most relevant passages from a knowledge base and pass them to the model as context.

In this post I build a complete RAG application in **Python**, 100% open source, no paid API keys, and I deploy it **automatically** to a **public cloud (Hugging Face Spaces)** with **GitHub Actions** on every push.

- 💻 **Repository:** https://github.com/IkerASierraR/rag-docs-assistant
- 🚀 **Live demo:** https://huggingface.co/spaces/Piker27/rag-docs-assistant

## What we are building

A "docs assistant": you ask a question, it searches a small knowledge base (or files you upload: `.md`, `.txt`, `.pdf`), and answers using only the retrieved passages. It also shows the sources and their similarity scores so you can verify the answer.

| Piece | Choice |
|---|---|
| Language | Python 3.11 |
| UI | Gradio |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector store | In-memory NumPy matrix (cosine similarity) |
| LLM | `google/flan-t5-base` (runs on CPU) |
| CI/CD | GitHub Actions |
| Cloud | Hugging Face Spaces |

## The RAG pipeline in one picture

```
documents ─► chunk ─► embed ─► vector store
                                    │
question ─► embed ─► top-k search ──┘
                         │
                         ▼
        prompt(context + question) ─► LLM ─► answer + sources
```

There are two phases:

1. **Indexing (offline):** load documents → split into chunks → turn each chunk into an embedding vector → store the vectors.
2. **Querying (online):** embed the question → find the most similar chunks → build a prompt with those chunks → let the LLM generate a grounded answer.

Let's go through the code in `rag.py`.

## 1. Chunking

Embedding models work best on short, focused passages, and LLMs have a limited context window, so we split documents into ~500-character chunks with 100 characters of overlap (so a sentence cut at a boundary still appears whole in some chunk). We split on sentence/paragraph boundaries when possible:

```python
def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
    pieces = re.split(r"(?<=[.!?])\s+|\n{2,}", text.strip())
    chunks, current = [], ""
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        if len(current) + len(piece) + 1 <= chunk_size:
            current = f"{current} {piece}".strip()
            continue
        if current:
            chunks.append(current)
            current = current[-overlap:]          # carry overlap forward
        while len(piece) > chunk_size:            # hard-split huge pieces
            chunks.append(piece[:chunk_size])
            piece = piece[chunk_size - overlap:]
        current = f"{current} {piece}".strip()
    if current:
        chunks.append(current)
    return chunks
```

## 2. Embeddings + a tiny vector store

An embedding is a vector that represents the meaning of a text. I use `all-MiniLM-L6-v2` (384 dimensions, fast on CPU). For a small knowledge base you don't need a vector database: if we **normalize** every vector, cosine similarity is just a dot product, and one matrix-vector multiplication scores all chunks at once.

```python
def _normalize(v: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return v / norms

@dataclass
class VectorStore:
    embed: Embedder
    chunks: List[Chunk] = field(default_factory=list)
    matrix: np.ndarray | None = None

    def add(self, chunks):
        vectors = _normalize(np.asarray(self.embed([c.text for c in chunks]), dtype=np.float32))
        self.matrix = vectors if self.matrix is None else np.vstack([self.matrix, vectors])
        self.chunks.extend(chunks)

    def search(self, query: str, k: int = 4):
        q = _normalize(np.asarray(self.embed([query]), dtype=np.float32))[0]
        scores = self.matrix @ q
        top = np.argsort(-scores)[:k]
        return [RetrievedChunk(self.chunks[i], float(scores[i])) for i in top]
```

When the project grows, you can swap this class for FAISS, Chroma, Qdrant or pgvector without touching the rest of the pipeline.

## 3. A grounded prompt

The key to reducing hallucinations is to tell the model to use **only** the context and to admit when it doesn't know:

```python
PROMPT_TEMPLATE = (
    "Answer the question using only the context below. "
    "If the answer is not in the context, say \"I don't know\".\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n"
    "Answer:"
)
```

## 4. Generation

For the generator I use `google/flan-t5-base`, an instruction-tuned model (~250M parameters) that runs on the free CPU hardware of Hugging Face Spaces, so no API key is needed. Models are loaded lazily, and the embedder and generator are injectable, which makes the pipeline easy to test:

```python
class RAGPipeline:
    def __init__(self, embed=None, generate=None):
        self._embed, self._generate = embed, generate
        self.store = VectorStore(embed=self.embed)

    def generate(self, prompt: str) -> str:
        if self._generate is None:
            from transformers import pipeline
            gen = pipeline("text2text-generation", model="google/flan-t5-base")
            self._generate = lambda p: gen(p, max_new_tokens=200)[0]["generated_text"]
        return self._generate(prompt)

    def ask(self, question: str, k: int = 4):
        retrieved = self.store.search(question, k=k)
        answer = self.generate(build_prompt(question, retrieved)).strip()
        return answer, retrieved
```

Want a bigger model? Replace `generate` with a call to any LLM API (OpenAI, Claude, Gemini, a local Ollama…) and the rest stays the same.

## 5. The web UI (Gradio)

`app.py` indexes the `data/` folder at startup and exposes a question box, a top-k slider, the answer, the sources, and an upload widget to add your own documents at runtime:

```python
rag = RAGPipeline()
rag.index(sorted(DATA_DIR.glob("*")))

def answer(question, top_k):
    text, retrieved = rag.ask(question, k=int(top_k))
    sources = "\n\n".join(
        f"**{r.chunk.source}** (score {r.score:.2f})\n> {r.chunk.text[:300]}..."
        for r in retrieved
    )
    return text, sources
```

## 6. Tests that run in one second

Downloading models in CI is slow, so the unit tests inject a fake bag-of-words embedder. We still test chunking, ranking, prompt building and the full pipeline:

```python
VOCAB = ["rag", "retrieval", "cloud", "deploy", "chunk", "vector", "pizza"]

def fake_embed(texts):
    return np.array([[t.lower().count(w) for w in VOCAB] for t in texts], dtype=np.float32)

def test_vector_store_returns_most_similar_first():
    store = VectorStore(embed=fake_embed)
    store.add([Chunk("We deploy to the cloud with GitHub Actions.", "a", 0),
               Chunk("Pizza is a tasty dish.", "b", 0)])
    assert store.search("how do we deploy to the cloud?", k=1)[0].chunk.source == "a"
```

## 7. Automated deployment: GitHub Actions → Hugging Face Spaces

Every push to `main` runs two jobs: **test**, then **deploy** (only if the tests pass). The deploy job uses the `huggingface_hub` library to create the Space if needed and upload the code; Hugging Face then builds the container and starts the app.

```yaml
name: CI / Deploy to Hugging Face Spaces
on:
  push:
    branches: [main]
  workflow_dispatch:

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.11" }
      - run: pip install "numpy<2.1" pypdf pytest
      - run: pytest -q

  deploy:
    needs: test
    runs-on: ubuntu-latest
    env:
      HF_TOKEN: ${{ secrets.HF_TOKEN }}
      HF_SPACE: ${{ vars.HF_SPACE }}
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.11" }
      - run: |
          pip install huggingface_hub
          python - <<'EOF'
          import os
          from huggingface_hub import HfApi
          api = HfApi(token=os.environ["HF_TOKEN"])
          space = os.environ["HF_SPACE"]
          api.create_repo(space, repo_type="space", space_sdk="gradio", exist_ok=True)
          api.upload_folder(folder_path=".", repo_id=space, repo_type="space",
                            ignore_patterns=[".git/*", ".github/*", "tests/*"])
          EOF
```

Hugging Face reads the Space configuration from the YAML header of `README.md`:

```yaml
---
title: RAG Docs Assistant
sdk: gradio
sdk_version: 5.9.1
python_version: "3.11"
app_file: app.py
---
```

One-time setup:

1. Create a Hugging Face **write** token.
2. In GitHub → *Settings → Secrets and variables → Actions*, add the secret `HF_TOKEN` and the variable `HF_SPACE` (`your-user/rag-docs-assistant`).
3. Push. That's it, no credentials in the code.

## Result

Ask *"Why do we split documents into chunks?"* and the app retrieves the chunking passage from the knowledge base, answers from it, and shows the source with its similarity score. Upload your own PDF and you can chat with it in seconds.

## Ideas to improve it

- Swap the NumPy store for FAISS or pgvector for large corpora.
- Use a stronger LLM through an API for richer answers.
- Add a re-ranker (cross-encoder) after retrieval.
- Persist the index so uploads survive restarts.
- Evaluate retrieval quality with a small labeled question set.

The full code is in the repo: https://github.com/IkerASierraR/rag-docs-assistant. Feel free to fork it and try it with your own documents. Thanks for reading! 🙌
