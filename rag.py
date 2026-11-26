"""Minimal Retrieval-Augmented Generation (RAG) engine.

Pipeline:
    1. Load documents (.md / .txt / .pdf)
    2. Split them into overlapping chunks
    3. Embed every chunk with a sentence-transformer model
    4. At query time, embed the question and retrieve the top-k chunks
       by cosine similarity
    5. Feed the retrieved chunks + question to a seq2seq LLM that
       writes a grounded answer

Everything runs on CPU and uses only open models, so no API keys are needed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, List, Sequence

import numpy as np

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEN_MODEL = "google/flan-t5-base"

SUPPORTED_EXT = {".md", ".txt", ".pdf"}


@dataclass
class Chunk:
    text: str
    source: str
    index: int


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


# ----------------------------------------------------------------------------
# Loading & chunking
# ----------------------------------------------------------------------------

def read_file(path: Path) -> str:
    """Return the plain text of a supported file."""
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
    """Split text into ~chunk_size character pieces with overlap.

    Splits on paragraph / sentence boundaries when possible so that chunks
    stay semantically coherent.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    text = re.sub(r"\s+\n", "\n", text).strip()
    if not text:
        return []

    # Break into sentences/paragraph pieces first.
    pieces = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
    chunks: List[str] = []
    current = ""
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        if len(current) + len(piece) + 1 <= chunk_size:
            current = f"{current} {piece}".strip()
            continue
        if current:
            chunks.append(current)
            # Carry the tail of the previous chunk forward as overlap.
            current = current[-overlap:] if overlap else ""
        # A single huge piece: hard-split it.
        while len(piece) > chunk_size:
            chunks.append(piece[:chunk_size])
            piece = piece[chunk_size - overlap:]
        current = f"{current} {piece}".strip()
    if current:
        chunks.append(current)
    return chunks


def load_documents(paths: Iterable[Path], chunk_size: int = 500, overlap: int = 100) -> List[Chunk]:
    chunks: List[Chunk] = []
    for path in paths:
        path = Path(path)
        if path.suffix.lower() not in SUPPORTED_EXT:
            continue
        for i, piece in enumerate(chunk_text(read_file(path), chunk_size, overlap)):
            chunks.append(Chunk(text=piece, source=path.name, index=i))
    return chunks


# ----------------------------------------------------------------------------
# Vector store
# ----------------------------------------------------------------------------

Embedder = Callable[[Sequence[str]], np.ndarray]


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


@dataclass
class VectorStore:
    """Tiny in-memory vector index using cosine similarity."""

    embed: Embedder
    chunks: List[Chunk] = field(default_factory=list)
    matrix: np.ndarray | None = None

    def add(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            return
        vectors = _normalize(np.asarray(self.embed([c.text for c in chunks]), dtype=np.float32))
        self.matrix = vectors if self.matrix is None else np.vstack([self.matrix, vectors])
        self.chunks.extend(chunks)

    def search(self, query: str, k: int = 4) -> List[RetrievedChunk]:
        if self.matrix is None or not self.chunks:
            return []
        q = _normalize(np.asarray(self.embed([query]), dtype=np.float32))[0]
        scores = self.matrix @ q
        top = np.argsort(-scores)[:k]
        return [RetrievedChunk(self.chunks[i], float(scores[i])) for i in top]

    def __len__(self) -> int:
        return len(self.chunks)


# ----------------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------------

PROMPT_TEMPLATE = (
    "Answer the question using only the context below. "
    "If the answer is not in the context, say \"I don't know\".\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n"
    "Answer:"
)


def build_prompt(question: str, retrieved: Sequence[RetrievedChunk]) -> str:
    context = "\n---\n".join(r.chunk.text for r in retrieved)
    return PROMPT_TEMPLATE.format(context=context, question=question)


class RAGPipeline:
    """Glue code: retrieval + generation."""

    def __init__(self, embed: Embedder | None = None, generate: Callable[[str], str] | None = None):
        self._embed = embed
        self._generate = generate
        self.store = VectorStore(embed=self.embed)

    # Lazily load heavy models so tests and imports stay fast.
    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if self._embed is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(EMBED_MODEL)
            self._embed = lambda t: model.encode(list(t), convert_to_numpy=True)
        return self._embed(texts)

    def generate(self, prompt: str) -> str:
        if self._generate is None:
            from transformers import pipeline

            gen = pipeline("text2text-generation", model=GEN_MODEL)
            self._generate = lambda p: gen(p, max_new_tokens=200)[0]["generated_text"]
        return self._generate(prompt)

    def index(self, paths: Iterable[Path]) -> int:
        chunks = load_documents(paths)
        self.store.add(chunks)
        return len(chunks)

    def ask(self, question: str, k: int = 4):
        retrieved = self.store.search(question, k=k)
        if not retrieved:
            return "The knowledge base is empty. Upload a document first.", []
        answer = self.generate(build_prompt(question, retrieved)).strip()
        return answer, retrieved
