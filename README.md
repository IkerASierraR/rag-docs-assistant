# 📚 RAG Docs Assistant

A small, fully open-source **Retrieval-Augmented Generation (RAG)** application.
Ask questions about a knowledge base (or add your own `.md` / `.txt` files) and get answers grounded in the retrieved passages, with sources and similarity scores.

🚀 **Live demo:** https://huggingface.co/spaces/Piker27/rag-docs-assistant

[![CI / Deploy](https://github.com/IkerASierraR/rag-docs-assistant/actions/workflows/deploy.yml/badge.svg)](https://github.com/IkerASierraR/rag-docs-assistant/actions/workflows/deploy.yml)

## Architecture

```
                 GitHub Actions (on every push)
 ┌───────────────────────────────────────────────────────────┐
 │ pytest ─► build_index.py (Python + sentence-transformers) │
 │            data/*.md ─► chunks ─► embeddings ─► index.json │
 │        ─► upload web/ + index.json to Hugging Face Space  │
 └───────────────────────────────────────────────────────────┘
                              │
                              ▼
            Static Space (browser, transformers.js)
   question ─► MiniLM embedding ─► cosine top-k over index.json
            ─► prompt(context + question) ─► LaMini-Flan-T5 ─► answer + sources
```

The index is built **in Python** at deploy time; the same embedding model (`all-MiniLM-L6-v2`) runs **in the browser** through transformers.js, so query vectors are compatible with the stored vectors. No server and no API keys are needed, and it runs on Hugging Face's free static hosting.

| Piece | Choice |
|---|---|
| Indexing | Python 3.11, `sentence-transformers/all-MiniLM-L6-v2` |
| Vector store | JSON + cosine similarity (NumPy in Python, plain JS in the browser) |
| Generator | `Xenova/LaMini-Flan-T5-248M` (browser) · `google/flan-t5-base` (local Python app) |
| CI/CD | GitHub Actions |
| Cloud | Hugging Face Spaces (static) |

## Project layout

- [`rag.py`](rag.py): the Python RAG engine (loading, chunking, vector store, prompt, generation).
- [`build_index.py`](build_index.py): builds `web/index.json` from `data/`.
- [`web/`](web): the static front end that gets deployed (`index.html`, `app.js`).
- [`app.py`](app.py): an optional local Gradio UI that runs the full pipeline in Python.
- [`data/`](data): the knowledge base.
- [`tests/`](tests): unit tests (fake embedder, run in about 1 s).
- [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml): CI and automatic deployment.

## Run locally

Full Python version (Gradio):

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Static version:

```bash
pip install sentence-transformers
python build_index.py
python -m http.server -d web 8000   # open http://localhost:8000
```

Tests:

```bash
pip install pytest "numpy<2.1" pypdf
pytest -q
```

## Automated deployment

Every push to `main` runs:

1. **test**: `pytest`.
2. **deploy** (only if the tests pass): installs CPU-only PyTorch and sentence-transformers, runs `build_index.py`, then uses `huggingface_hub` to create the static Space if it doesn't exist and upload `web/`.

One-time setup in GitHub → *Settings → Secrets and variables → Actions*:

- Secret `HF_TOKEN`: a Hugging Face **write** token.
- Variable `HF_SPACE`: `your-hf-user/rag-docs-assistant`.

## License

MIT
