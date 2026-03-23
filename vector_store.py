"""
vector_store.py
───────────────
Wraps ChromaDB for storing and retrieving embeddings.

Learning note — how ChromaDB works:
  1. You create a "collection" (like a table in a database)
  2. You add documents with IDs, text, and metadata
  3. ChromaDB converts text → vectors using your embedding function
  4. At query time, your query is also embedded
  5. ChromaDB finds the N closest vectors using cosine similarity
  6. Returns those documents as your "relevant context"

ChromaDB can run:
  - In-memory  → fast, data lost on restart (good for learning)
  - Persistent → saves to disk, survives restarts (production)
"""

import chromadb
from typing import List, Dict, Any
from ingestor import Chunk
from embedder import BaseEmbedder


class VectorStore:
    """
    ChromaDB wrapper with a clean API.

    The key insight: you never directly manage vectors.
    You store text, ChromaDB handles the rest.
    """

    COLLECTION_NAME = "offerx_rag_knowledge"

    def __init__(
        self,
        embedder:    BaseEmbedder,
        persist_dir: str = "./chroma_db",
        in_memory:   bool = False,
    ):
        """
        Args:
            embedder:    Which embedding model to use
            persist_dir: Where to save the database on disk
            in_memory:   True = fast but ephemeral (good for demos)
        """
        self.embedder = embedder

        # Create ChromaDB client
        if in_memory:
            self.client = chromadb.EphemeralClient()
        else:
            self.client = chromadb.PersistentClient(path=persist_dir)

        # Create or load the collection
        # get_or_create → safe to call multiple times
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            embedding_function=embedder.get_fn(),
            metadata={"hnsw:space": "cosine"},  # cosine similarity metric
        )

    # ── Ingestion ────────────────────────────────────────────

    def add_chunks(self, chunks: List[Chunk], batch_size: int = 50) -> int:
        """
        Stores chunks in ChromaDB.

        Batches the inserts because embedding models have
        input limits per call.

        Returns number of chunks added.
        """
        if not chunks:
            return 0

        # Skip chunks that already exist (idempotent ingestion)
        existing_ids = set(self.collection.get()["ids"])
        new_chunks   = [c for c in chunks if c.id not in existing_ids]

        if not new_chunks:
            return 0

        # Insert in batches
        added = 0
        for i in range(0, len(new_chunks), batch_size):
            batch = new_chunks[i : i + batch_size]

            self.collection.add(
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                metadatas=[c.metadata for c in batch],
            )
            added += len(batch)

        return added

    def clear(self):
        """Deletes all documents. Useful for re-ingestion."""
        self.client.delete_collection(self.COLLECTION_NAME)
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            embedding_function=self.embedder.get_fn(),
            metadata={"hnsw:space": "cosine"},
        )

    # ── Retrieval ─────────────────────────────────────────────

    def query(self, query_text: str, n_results: int = 3) -> List[Dict[str, Any]]:
        """
        The core RAG operation:
          1. Embeds the query text
          2. Finds the n_results most similar chunks
          3. Returns them with their metadata and similarity scores

        Learning note:
          distance = 1 - cosine_similarity
          distance 0.0 = identical
          distance 1.0 = completely unrelated
          We show (1 - distance) as "relevance score" to be intuitive.
        """
        if self.count() == 0:
            return []

        results = self.collection.query(
            query_texts=[query_text],
            n_results=min(n_results, self.count()),
            include=["documents", "metadatas", "distances"],
        )

        # Flatten the nested result structure ChromaDB returns
        output = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            output.append({
                "text":            doc,
                "metadata":        meta,
                "relevance_score": round(1 - dist, 4),  # higher = more relevant
                "distance":        round(dist, 4),
            })

        return output

    # ── Utility ───────────────────────────────────────────────

    def count(self) -> int:
        """Returns total number of chunks stored."""
        return self.collection.count()

    def peek(self, n: int = 5) -> Dict:
        """Returns the first n stored documents for debugging."""
        return self.collection.peek(n)