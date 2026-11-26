---
title: RAG Docs Assistant
emoji: 📚
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: 5.9.1
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
short_description: Retrieval-Augmented Generation demo in Python
---

# 📚 RAG Docs Assistant

A small, fully open-source **Retrieval-Augmented Generation (RAG)** application written in Python.
Ask questions about a knowledge base (or upload your own `.md`, `.txt`, `.pdf` files) and get answers grounded in the retrieved passages, with sources and similarity scores.

🚀 **Live demo:** https://huggingface.co/spaces/Piker27/rag-docs-assistant

[![CI / Deploy](https://github.com/IkerASierraR/rag-docs-assistant/actions/workflows/deploy.yml/badge.svg)](https://github.com/IkerASierraR/rag-docs-assistant/actions/workflows/deploy.yml)

## Stack

| Piece | Choice |
|---|---|
| Language | Python 3.11 |
| UI | Gradio |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384-d) |
| Vector store | In-memory NumPy matrix, cosine similarity |
| Generator (LLM) | `google/flan-t5-base` (runs on CPU, no API key) |
| CI/CD | GitHub Actions |
| Cloud | Hugging Face Spaces |

## How it works

```
documents ─► chunk (500 chars, 100 overlap) ─► embed ─► vector store
                                                          │
question ─► embed ─► top-k cosine search ─────────────────┘
                          │
                          ▼
            prompt(context + question) ─► Flan-T5 ─► answer + sources
```

- [`rag.py`](rag.py) – the RAG engine: loading, chunking, vector store, prompt building, generation.
- [`app.py`](app.py) – Gradio web interface.
- [`data/`](data) – the default knowledge base.
- [`tests/`](tests) – unit tests (use a fake embedder, run in ~1 s).
- [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml) – CI + automatic deployment.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Run the tests:

```bash
pip install pytest "numpy<2.1" pypdf
pytest -q
```

## Automated deployment

Every push to `main`:

1. **test** job – installs light dependencies and runs `pytest`.
2. **deploy** job – if tests pass, uses `huggingface_hub` to create the Space (if needed) and upload the code. Hugging Face builds and serves the app.

Setup (once):

1. Create a Hugging Face **write** access token.
2. In GitHub → *Settings → Secrets and variables → Actions*:
   - Secret `HF_TOKEN` = your token
   - Variable `HF_SPACE` = `your-hf-user/rag-docs-assistant`
3. Push to `main` (or run the workflow manually).

## License

MIT
