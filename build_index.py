"""Offline indexing step of the RAG pipeline.

Loads every document in data/, chunks it, embeds each chunk with
sentence-transformers (all-MiniLM-L6-v2) and writes web/index.json.

The static web app loads that file and embeds the user's question in the
browser with the *same* model (via transformers.js), so the vectors are
directly comparable with cosine similarity.

Runs in GitHub Actions on every push before deploying.
"""

import json
import sys
from pathlib import Path

from rag import EMBED_MODEL, RAGPipeline

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
OUT = ROOT / "web" / "index.json"


def main() -> int:
    rag = RAGPipeline()
    n = rag.index(sorted(DATA_DIR.glob("*")))
    if n == 0:
        print("No documents found in data/", file=sys.stderr)
        return 1

    store = rag.store
    payload = {
        "model": EMBED_MODEL,
        "dim": int(store.matrix.shape[1]),
        "chunks": [
            {
                "source": c.source,
                "index": c.index,
                "text": c.text,
                "embedding": [round(float(x), 5) for x in vec],
            }
            for c, vec in zip(store.chunks, store.matrix)
        ],
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {n} chunks ({payload['dim']}-d) to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
