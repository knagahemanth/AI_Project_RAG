"""
rag_chain.py
────────────
The heart of the RAG system — combines retrieval + generation.

Learning note — the full RAG flow:

  User query
      │
      ▼
  Embed query          ← same embedding model as ingestion
      │
      ▼
  Search ChromaDB      ← cosine similarity search
      │
      ▼
  Retrieved chunks     ← top-N most relevant pieces of text
      │
      ▼
  Build prompt         ← "Answer using this context: [chunks] \n Question: [query]"
      │
      ▼
  Call LLM             ← GPT-4o-mini, GPT-3.5-turbo, or mock
      │
      ▼
  Final answer         ← grounded in your documents, not hallucinated
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Generator
from openai import OpenAI
from vector_store import VectorStore


# ── Data classes ──────────────────────────────────────────────

@dataclass
class RAGResult:
    """Full result of one RAG query."""
    query:       str
    answer:      str
    chunks:      List[Dict[str, Any]]   # retrieved context
    model_used:  str
    prompt_used: str                    # full prompt sent to LLM (for learning)


# ── Prompt builder ────────────────────────────────────────────

class PromptBuilder:
    """
    Constructs the augmented prompt.

    Learning note:
      The prompt is the key to RAG quality.
      We inject the retrieved chunks as "context" and instruct
      the model to answer ONLY from that context.
      This prevents hallucination and grounds the answer.
    """

    SYSTEM_PROMPT = """You are a helpful AI assistant that answers questions 
based strictly on the provided context. 

Rules:
1. Only use information from the context below to answer
2. If the answer is not in the context, say "I don't have enough information to answer this"
3. Be concise and accurate
4. Cite which document your answer comes from"""

    def build(
        self,
        query:  str,
        chunks: List[Dict[str, Any]],
    ) -> str:
        """
        Builds the user message that includes retrieved context.

        Format:
            CONTEXT:
            [Source: Title]
            chunk text...

            QUESTION:
            user query
        """
        if not chunks:
            return f"QUESTION:\n{query}\n\n(No context retrieved)"

        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            title = chunk["metadata"].get("title", "Unknown")
            score = chunk["relevance_score"]
            context_parts.append(
                f"[Source {i}: {title} | Relevance: {score:.2%}]\n"
                f"{chunk['text']}"
            )

        context_str = "\n\n---\n\n".join(context_parts)

        return (
            f"CONTEXT:\n\n{context_str}\n\n"
            f"{'─' * 50}\n\n"
            f"QUESTION:\n{query}"
        )


# ── LLM caller ───────────────────────────────────────────────

class LLMCaller:
    """
    Wraps OpenAI API calls.

    Supports:
      - gpt-4o-mini   (fast, cheap, good quality)
      - gpt-3.5-turbo (cheapest)
      - gpt-4o        (best quality)
      - mock          (no API key needed — for learning)
    """

    AVAILABLE_MODELS = {
        "gpt-4o-mini":   "Fast and cheap. Best for learning.",
        "gpt-3.5-turbo": "Cheapest. Good for simple questions.",
        "gpt-4o":        "Best quality. More expensive.",
        "mock":          "No API key needed. Returns a simulated answer.",
    }

    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        self.model  = model
        self.client = OpenAI(api_key=api_key) if api_key else None

    def call(self, system_prompt: str, user_prompt: str) -> str:
        """Calls the LLM and returns the answer string."""

        if self.model == "mock" or not self.client:
            return self._mock_response(user_prompt)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            temperature=0.1,   # low temperature = more factual, less creative
            max_tokens=800,
        )
        return response.choices[0].message.content

    def stream(
        self,
        system_prompt: str,
        user_prompt:   str,
    ) -> Generator[str, None, None]:
        """Streams the response token by token — for a typing effect in the UI."""

        if self.model == "mock" or not self.client:
            yield self._mock_response(user_prompt)
            return

        stream = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=800,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    def _mock_response(self, prompt: str) -> str:
        """Returns a canned response for demo/learning without API key."""
        return (
            "**[Mock Mode]** This is a simulated response.\n\n"
            "In real mode, the LLM would read the retrieved context above "
            "and generate an answer grounded in your documents.\n\n"
            "To enable real responses:\n"
            "1. Add your `OPENAI_API_KEY` to the `.env` file\n"
            "2. Select a model other than 'mock'\n"
        )


# ── RAG Chain ─────────────────────────────────────────────────

class RAGChain:
    """
    Orchestrates the full RAG pipeline.

    Usage:
        chain = RAGChain(vector_store, llm_caller)
        result = chain.run("What is machine learning?")
    """

    def __init__(
        self,
        vector_store:  VectorStore,
        llm_caller:    LLMCaller,
        n_results:     int = 3,
    ):
        self.vector_store   = vector_store
        self.llm_caller     = llm_caller
        self.prompt_builder = PromptBuilder()
        self.n_results      = n_results

    def run(self, query: str) -> RAGResult:
        """
        Full RAG pipeline — returns complete result.

        Steps:
          1. Retrieve relevant chunks from ChromaDB
          2. Build augmented prompt with context
          3. Call LLM
          4. Return structured result
        """
        # Step 1: Retrieve
        chunks = self.vector_store.query(query, n_results=self.n_results)

        # Step 2: Build prompt
        user_prompt = self.prompt_builder.build(query, chunks)

        # Step 3: Generate
        answer = self.llm_caller.call(
            system_prompt=PromptBuilder.SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        return RAGResult(
            query=query,
            answer=answer,
            chunks=chunks,
            model_used=self.llm_caller.model,
            prompt_used=user_prompt,
        )

    def stream(self, query: str):
        """
        Streaming version — yields (chunks, token_generator).
        The UI calls this to show a typing effect.
        """
        chunks      = self.vector_store.query(query, n_results=self.n_results)
        user_prompt = self.prompt_builder.build(query, chunks)

        token_gen = self.llm_caller.stream(
            system_prompt=PromptBuilder.SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        return chunks, user_prompt, token_gen