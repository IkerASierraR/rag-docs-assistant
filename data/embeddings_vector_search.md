# Embeddings and Vector Search

An embedding is a list of numbers (a vector) that represents the meaning of a piece of text. Texts with similar meaning produce vectors that point in similar directions. This project uses the open source model all-MiniLM-L6-v2 from sentence-transformers, which produces 384-dimensional vectors and runs fast on a CPU.

## Cosine similarity

Cosine similarity measures the angle between two vectors. It ranges from -1 to 1, where 1 means the vectors point in exactly the same direction. If the vectors are normalized to length 1, cosine similarity is simply the dot product. The vector store in this app normalizes every embedding and then computes a single matrix-vector product to score all chunks at once.

## Vector stores

A vector store keeps embeddings and lets you search for the nearest neighbors of a query vector. Production systems use databases such as FAISS, Chroma, Qdrant, Pinecone, Weaviate or pgvector. For a small knowledge base, an in-memory NumPy matrix is enough and has zero dependencies, which is what this project does.

## Top-k retrieval

Top-k retrieval returns the k chunks with the highest similarity. A small k keeps the prompt short and focused, while a larger k gives the model more context at the cost of noise. The web interface lets the user change k with a slider between 1 and 8.
