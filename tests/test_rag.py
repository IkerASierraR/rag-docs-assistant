"""Fast unit tests: use a fake bag-of-words embedder so no model is downloaded."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag import Chunk, RAGPipeline, VectorStore, build_prompt, chunk_text, load_documents  # noqa: E402

VOCAB = ["rag", "retrieval", "cloud", "deploy", "chunk", "vector", "pizza"]


def fake_embed(texts):
    return np.array([[t.lower().count(w) for w in VOCAB] for t in texts], dtype=np.float32)


def test_chunk_text_respects_size_and_overlap():
    text = " ".join(f"Sentence number {i} talks about retrieval." for i in range(100))
    chunks = chunk_text(text, chunk_size=200, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 260 for c in chunks)


def test_chunk_text_empty():
    assert chunk_text("   ") == []


def test_vector_store_returns_most_similar_first():
    store = VectorStore(embed=fake_embed)
    store.add([
        Chunk("We deploy to the cloud with GitHub Actions.", "a", 0),
        Chunk("Pizza is a tasty dish.", "b", 0),
        Chunk("RAG combines retrieval with generation.", "c", 0),
    ])
    top = store.search("how do we deploy to the cloud?", k=1)
    assert top[0].chunk.source == "a"


def test_pipeline_end_to_end_with_fakes():
    rag = RAGPipeline(embed=fake_embed, generate=lambda p: "RAG = retrieval + generation")
    rag.store.add([Chunk("RAG means retrieval augmented generation.", "doc", 0)])
    answer, retrieved = rag.ask("What is RAG?")
    assert "retrieval" in answer
    assert retrieved[0].chunk.source == "doc"


def test_prompt_contains_context_and_question():
    rag_chunk = Chunk("Vectors live in a vector store.", "x", 0)
    from rag import RetrievedChunk

    prompt = build_prompt("Where are vectors?", [RetrievedChunk(rag_chunk, 1.0)])
    assert "Vectors live" in prompt and "Where are vectors?" in prompt


def test_knowledge_base_loads():
    data = Path(__file__).resolve().parents[1] / "data"
    chunks = load_documents(sorted(data.glob("*")))
    assert len(chunks) > 5
