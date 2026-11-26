"""Gradio web UI for the RAG Docs Assistant (deployed on Hugging Face Spaces)."""

from pathlib import Path

import gradio as gr

from rag import RAGPipeline

DATA_DIR = Path(__file__).parent / "data"

rag = RAGPipeline()
n = rag.index(sorted(DATA_DIR.glob("*")))
print(f"Indexed {n} chunks from {DATA_DIR}")


def answer(question: str, top_k: int):
    if not question.strip():
        return "Please type a question.", ""
    text, retrieved = rag.ask(question, k=int(top_k))
    sources = "\n\n".join(
        f"**{r.chunk.source}** (chunk {r.chunk.index}, score {r.score:.2f})\n> {r.chunk.text[:300]}..."
        for r in retrieved
    )
    return text, sources


def upload(files):
    if not files:
        return f"Knowledge base: {len(rag.store)} chunks."
    paths = [Path(f if isinstance(f, str) else f.name) for f in files]
    added = rag.index(paths)
    return f"Added {added} chunks. Knowledge base: {len(rag.store)} chunks."


with gr.Blocks(title="RAG Docs Assistant") as demo:
    gr.Markdown(
        "# RAG Docs Assistant\n"
        "Ask questions about the built-in knowledge base (RAG, embeddings, vector search, "
        "cloud deployment) or upload your own `.md`, `.txt` or `.pdf` files.\n\n"
        "Embeddings: `all-MiniLM-L6-v2` · Generator: `flan-t5-base` · 100% open source, CPU only."
    )
    with gr.Row():
        with gr.Column(scale=2):
            question = gr.Textbox(label="Question", placeholder="What is Retrieval-Augmented Generation?")
            top_k = gr.Slider(1, 8, value=4, step=1, label="Chunks to retrieve (top-k)")
            ask_btn = gr.Button("Ask", variant="primary")
            output = gr.Textbox(label="Answer", lines=4)
            sources = gr.Markdown(label="Sources")
        with gr.Column(scale=1):
            files = gr.File(label="Add documents", file_count="multiple", file_types=[".md", ".txt", ".pdf"])
            status = gr.Markdown(f"Knowledge base: {len(rag.store)} chunks.")
    gr.Examples(
        ["What is Retrieval-Augmented Generation?", "Why do we split documents into chunks?",
         "How is the app deployed?", "What is cosine similarity?"],
        inputs=question,
    )

    ask_btn.click(answer, [question, top_k], [output, sources])
    question.submit(answer, [question, top_k], [output, sources])
    files.upload(upload, files, status)

if __name__ == "__main__":
    demo.launch()
