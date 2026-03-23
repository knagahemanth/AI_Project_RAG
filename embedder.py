"""
embedder.py
───────────
Handles all embedding model options.

Three choices:
  1. OpenAI      — text-embedding-3-small  (best quality, needs API key)
  2. HuggingFace — all-MiniLM-L6-v2        (free, runs locally, fast)
  3. ChromaDB    — default embedding fn    (built-in, zero config)

Learning note:
  An embedding converts text → a list of numbers (vector).
  Similar text → similar vectors → close together in vector space.
  This is how we find relevant chunks for a query.
"""

from abc import ABC, abstractmethod
import chromadb
import chromadb.utils.embedding_functions as ef


# ── Base class ────────────────────────────────────────────────

class BaseEmbedder(ABC):
    """Every embedder must implement get_fn() which returns
    a ChromaDB-compatible embedding function."""

    @abstractmethod
    def get_fn(self):
        pass

    @property
    @abstractmethod
    def name(self):
        pass

    @property
    @abstractmethod
    def description(self):
        pass


# ── Option 1: OpenAI ──────────────────────────────────────────

class OpenAIEmbedder(BaseEmbedder):
    """
    Uses OpenAI's text-embedding-3-small.
    1536 dimensions. Best semantic quality.
    Requires OPENAI_API_KEY in .env
    Cost: ~$0.02 per 1M tokens (very cheap).
    """

    def __init__(self, api_key: str):
        self.api_key = api_key

    def get_fn(self):
        return ef.OpenAIEmbeddingFunction(
            api_key=self.api_key,
            model_name="text-embedding-3-small",
        )

    @property
    def name(self):
        return "OpenAI (text-embedding-3-small)"

    @property
    def description(self):
        return "Best quality. 1536 dimensions. Requires API key."


# ── Option 2: HuggingFace (local) ─────────────────────────────

class HuggingFaceEmbedder(BaseEmbedder):
    """
    Uses sentence-transformers/all-MiniLM-L6-v2.
    384 dimensions. Runs entirely on your machine — no API key needed.
    Downloads ~90MB model on first use, then cached.

    Learning note:
      SentenceTransformers fine-tune BERT for semantic similarity.
      all-MiniLM-L6-v2 is fast and surprisingly good quality.
    """

    def get_fn(self):
        return ef.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )

    @property
    def name(self):
        return "HuggingFace (all-MiniLM-L6-v2)"

    @property
    def description(self):
        return "Free, runs locally. 384 dimensions. Good quality."


# ── Option 3: ChromaDB default ────────────────────────────────

class DefaultEmbedder(BaseEmbedder):
    """
    ChromaDB's built-in embedding function.
    Uses all-MiniLM-L6-v2 under the hood but managed by ChromaDB.
    Zero configuration needed — great for learning.
    """

    def get_fn(self):
        return ef.DefaultEmbeddingFunction()

    @property
    def name(self):
        return "ChromaDB Default"

    @property
    def description(self):
        return "Zero config. Built into ChromaDB. Best for learning."


# ── Factory ───────────────────────────────────────────────────

def get_embedder(choice: str, openai_api_key: str = "") -> BaseEmbedder:
    """
    Returns the correct embedder based on user choice.

    Args:
        choice:        "openai" | "huggingface" | "default"
        openai_api_key: Required only for "openai"
    """
    embedders = {
        "openai":       lambda: OpenAIEmbedder(openai_api_key),
        "huggingface":  lambda: HuggingFaceEmbedder(),
        "default":      lambda: DefaultEmbedder(),
    }

    if choice not in embedders:
        raise ValueError(f"Unknown embedder: {choice}. Choose from: {list(embedders.keys())}")

    return embedders[choice]()