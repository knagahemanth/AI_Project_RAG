import pandas as pd
import re
from dataclasses import dataclass, field
from typing import List


@dataclass
class Chunk:
    """A single piece of text ready to be embedded and stored."""
    id:       str
    text:     str
    metadata: dict = field(default_factory=dict)


class CSVIngestor:
    """
    Reads a CSV file and converts rows into chunks.

    Expected CSV columns:
        id      - unique row identifier
        title   - document title
        content - the text to embed
    """

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size    = chunk_size
        self.chunk_overlap = chunk_overlap

    def load_and_chunk(self, filepath: str) -> List[Chunk]:
        """Reads CSV and splits each row's content into chunks."""
        df         = self._load_csv(filepath)
        all_chunks = []

        for _, row in df.iterrows():
            chunks = self._chunk_text(
                text   = str(row["content"]),
                doc_id = str(row["id"]),
                title  = str(row["title"]),
            )
            all_chunks.extend(chunks)

        return all_chunks

    def get_dataframe(self, filepath: str) -> pd.DataFrame:
        """Returns the raw dataframe for UI preview."""
        return self._load_csv(filepath)

    def _load_csv(self, filepath: str) -> pd.DataFrame:
        df       = pd.read_csv(filepath)
        required = {"id", "title", "content"}
        missing  = required - set(df.columns)

        if missing:
            raise ValueError(
                f"CSV is missing required columns: {missing}. "
                f"Found: {list(df.columns)}"
            )

        df = df.dropna(subset=["content"])
        return df

    def _chunk_text(self, text: str, doc_id: str, title: str) -> List[Chunk]:
        """Splits text into overlapping fixed-size chunks."""
        chunks = []
        start  = 0
        idx    = 0

        while start < len(text):
            end  = start + self.chunk_size
            body = text[start:end].strip()

            if body:
                chunks.append(Chunk(
                    id       = f"{doc_id}_chunk_{idx}",
                    text     = body,
                    metadata = {
                        "doc_id":      doc_id,
                        "title":       title,
                        "chunk_index": idx,
                        "chunk_size":  len(body),
                    },
                ))

            start += max(1, self.chunk_size - self.chunk_overlap)
            idx   += 1

        return chunks


class SentenceChunker:
    """
    Alternative chunker that splits by sentences instead of characters.
    Preserves complete thoughts — often better retrieval quality.
    """

    def __init__(self, max_sentences: int = 3):
        self.max_sentences = max_sentences

    def chunk(self, text: str, doc_id: str, title: str) -> List[Chunk]:
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        chunks    = []

        for i in range(0, len(sentences), self.max_sentences):
            group = sentences[i: i + self.max_sentences]
            body  = " ".join(group).strip()

            if body:
                chunks.append(Chunk(
                    id       = f"{doc_id}_sent_{i}",
                    text     = body,
                    metadata = {
                        "doc_id":         doc_id,
                        "title":          title,
                        "chunk_index":    i,
                        "sentence_start": i,
                        "sentence_end":   i + len(group),
                    },
                ))

        return chunks