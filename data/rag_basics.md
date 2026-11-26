# Retrieval-Augmented Generation (RAG)

Retrieval-Augmented Generation is a technique that combines an information retrieval system with a large language model. Instead of relying only on what the model memorized during training, a RAG application first searches a knowledge base for passages relevant to the user's question and then passes those passages to the language model as context. The model writes its answer grounded in that retrieved context.

RAG reduces hallucinations because the model can quote real documents. It also lets you use private or recent data without retraining or fine-tuning the model. Updating the knowledge of a RAG system is as simple as adding new documents to the index.

## The RAG pipeline

A typical RAG pipeline has two phases. The indexing phase runs offline: documents are loaded, split into chunks, converted into embedding vectors and stored in a vector store. The query phase runs online: the user's question is embedded with the same model, the most similar chunks are retrieved, a prompt is built with the chunks and the question, and the language model generates the answer.

## Why chunking matters

Documents are split into chunks because embedding models and language models have a limited context window, and because a small focused passage gives a more precise embedding than a whole document. Chunks usually overlap a little so that a sentence cut at a boundary still appears complete in at least one chunk. In this project chunks are about 500 characters with 100 characters of overlap.

## Grounded prompts

The prompt tells the model to answer using only the provided context and to say "I don't know" when the answer is not present. This instruction keeps answers faithful to the sources. The application also shows the retrieved sources with their similarity scores so users can verify the answer.
