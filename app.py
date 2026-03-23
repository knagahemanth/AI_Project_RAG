"""
app.py
──────
Streamlit UI for the RAG application.

Run with:  streamlit run app.py

Layout:
  Sidebar  → Configuration (embedding model, LLM, chunk settings)
  Main     → Ingest CSV | Query | See retrieved chunks | See full prompt
"""

import os
import streamlit as st
from dotenv import load_dotenv

from embedder    import get_embedder
from ingestor    import CSVIngestor
from vector_store import VectorStore
from rag_chain   import RAGChain, LLMCaller

load_dotenv()

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="OfferX RAG Explorer",
    page_icon="🔍",
    layout="wide",
)

# ── Session state defaults ─────────────────────────────────────
# st.session_state persists values across reruns of the Streamlit app
if "ingested" not in st.session_state:
    st.session_state.ingested  = False
if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0
if "history" not in st.session_state:
    st.session_state.history = []   # list of (query, result) tuples


# ══════════════════════════════════════════════════════════════
# SIDEBAR — Configuration
# ══════════════════════════════════════════════════════════════

with st.sidebar:
    st.title("⚙️ Configuration")

    # ── API Key ──────────────────────────────────────────────
    st.subheader("🔑 API Key")
    openai_api_key = st.text_input(
        "OpenAI API Key",
        value=os.getenv("OPENAI_API_KEY", ""),
        type="password",
        help="Required for OpenAI embeddings and non-mock LLM models.",
    )

    st.divider()

    # ── Embedding Model ──────────────────────────────────────
    st.subheader("🧬 Embedding Model")
    embedding_choice = st.radio(
        "Choose embedder",
        options=["default", "huggingface", "openai"],
        format_func=lambda x: {
            "default":     "🟢 ChromaDB Default (no API key)",
            "huggingface": "🟡 HuggingFace Local (no API key)",
            "openai":      "🔵 OpenAI (API key required)",
        }[x],
        help=(
            "default = best for learning, zero config\n"
            "huggingface = free, runs locally\n"
            "openai = best quality, needs API key"
        ),
    )

    st.divider()

    # ── LLM Model ────────────────────────────────────────────
    st.subheader("🤖 LLM Model")
    llm_model = st.selectbox(
        "Choose LLM",
        options=list(LLMCaller.AVAILABLE_MODELS.keys()),
        format_func=lambda x: f"{x} — {LLMCaller.AVAILABLE_MODELS[x]}",
        help="mock = works without API key, good for learning the retrieval step",
    )

    st.divider()

    # ── Chunking settings ────────────────────────────────────
    st.subheader("✂️ Chunking Settings")
    chunk_size = st.slider(
        "Chunk size (characters)",
        min_value=100,
        max_value=1000,
        value=500,
        step=50,
        help=(
            "Smaller = more precise retrieval but less context per chunk.\n"
            "Larger = more context but less precise retrieval."
        ),
    )
    chunk_overlap = st.slider(
        "Chunk overlap (characters)",
        min_value=0,
        max_value=200,
        value=50,
        step=10,
        help="Overlap prevents losing context at chunk boundaries.",
    )
    n_results = st.slider(
        "Retrieved chunks (N)",
        min_value=1,
        max_value=6,
        value=3,
        help="How many relevant chunks to retrieve per query.",
    )

    st.divider()

    # ── Storage ──────────────────────────────────────────────
    st.subheader("💾 Storage")
    in_memory = st.checkbox(
        "In-memory mode",
        value=True,
        help=(
            "Checked = fast but data lost on restart (good for exploring).\n"
            "Unchecked = saves to disk (persists between sessions)."
        ),
    )

    st.divider()
    st.caption("📚 Learning RAG step by step")


# ══════════════════════════════════════════════════════════════
# MAIN AREA
# ══════════════════════════════════════════════════════════════

st.title("🔍 RAG Explorer")
st.caption("Retrieval-Augmented Generation — Learn how it works step by step")

# ── Tabs ──────────────────────────────────────────────────────
tab_ingest, tab_query, tab_learn = st.tabs([
    "📥 Step 1: Ingest",
    "💬 Step 2: Query",
    "🧠 Step 3: Learn",
])


# ══════════════════════════════════════════════════════════════
# TAB 1 — INGEST
# ══════════════════════════════════════════════════════════════

with tab_ingest:
    st.header("Step 1 — Ingest your CSV into ChromaDB")

    st.info(
        "**What happens here:**  \n"
        "1. CSV is read → each row becomes a document  \n"
        "2. Content is split into chunks (based on your sidebar settings)  \n"
        "3. Each chunk is converted to a vector (embedding)  \n"
        "4. Vectors + text are stored in ChromaDB  \n"
    )

    # File upload
    uploaded_file = st.file_uploader(
        "Upload your CSV",
        type=["csv"],
        help="Must have columns: id, title, content",
    )

    # Use sample data if no file uploaded
    use_sample = st.checkbox("Use sample knowledge base (AI/ML topics)", value=True)

    col1, col2 = st.columns([1, 3])
    with col1:
        ingest_btn = st.button("🚀 Ingest into ChromaDB", type="primary", use_container_width=True)

    with col2:
        if st.button("🗑️ Clear database", use_container_width=True):
            if "vector_store" in st.session_state:
                st.session_state.vector_store.clear()
                st.session_state.ingested   = False
                st.session_state.chunk_count = 0
                st.success("Database cleared.")

    if ingest_btn:
        filepath = f"/tmp/{uploaded_file.name}"if use_sample else None

        if not use_sample and uploaded_file is None:
            st.error("Please upload a CSV file or check 'Use sample data'.")
        else:
            try:
                # Save uploaded file temporarily
                if uploaded_file:
                    import tempfile
                    tmp_dir  = tempfile.gettempdir()
                    filepath = os.path.join(tmp_dir, uploaded_file.name)
                    with open(filepath, "wb") as f:
                        f.write(uploaded_file.getvalue())

                with st.spinner("Ingesting... (first run downloads embedding model ~90MB)"):

                    # 1. Build embedder
                    embedder = get_embedder(embedding_choice, openai_api_key)

                    # 2. Build vector store
                    vector_store = VectorStore(
                        embedder=embedder,
                        in_memory=in_memory,
                    )

                    # 3. Ingest CSV
                    ingestor = CSVIngestor(
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )
                    chunks = ingestor.load_and_chunk(filepath)
                    added  = vector_store.add_chunks(chunks)

                    # Save to session state
                    st.session_state.vector_store = vector_store
                    st.session_state.ingested     = True
                    st.session_state.chunk_count  = vector_store.count()
                    st.session_state.embedder     = embedder
                    st.session_state.filepath     = filepath

                st.success(
                    f"✅ Ingested {added} new chunks "
                    f"(total in DB: {vector_store.count()})"
                )

                # Show preview
                st.subheader("📋 Data Preview")
                df = ingestor.get_dataframe(filepath)
                st.dataframe(df, use_container_width=True)

                st.subheader("🔢 Chunk Preview")
                st.write(f"Total chunks created: **{len(chunks)}** from {len(df)} rows")

                # Show first 3 chunks
                with st.expander("See first 3 chunks"):
                    for c in chunks[:3]:
                        st.markdown(f"**ID:** `{c.id}`")
                        st.markdown(f"**Metadata:** {c.metadata}")
                        st.text(c.text[:300] + "...")
                        st.divider()

            except Exception as e:
                st.error(f"Ingestion failed: {e}")
                st.exception(e)

    # Status bar
    if st.session_state.ingested:
        st.success(
            f"✅ Database ready — "
            f"{st.session_state.chunk_count} chunks stored — "
            f"Using: {embedding_choice} embeddings"
        )


# ══════════════════════════════════════════════════════════════
# TAB 2 — QUERY
# ══════════════════════════════════════════════════════════════

with tab_query:
    st.header("Step 2 — Ask questions, get grounded answers")

    if not st.session_state.ingested:
        st.warning("⚠️ Please ingest data in Step 1 first.")
    else:
        # Sample queries
        st.caption("Try these sample queries:")
        sample_cols = st.columns(3)
        sample_queries = [
            "What is machine learning?",
            "How does RAG work?",
            "What is the difference between deep learning and machine learning?",
            "What is ChromaDB used for?",
            "Explain embeddings in simple terms",
            "What is overfitting?",
        ]
        for i, q in enumerate(sample_queries):
            if sample_cols[i % 3].button(q, key=f"sample_{i}", use_container_width=True):
                st.session_state.current_query = q

        st.divider()

        # Query input
        query = st.text_input(
            "Your question",
            value=st.session_state.get("current_query", ""),
            placeholder="Ask anything about your documents...",
        )

        ask_btn = st.button("🔍 Ask", type="primary", disabled=not query)

        if ask_btn and query:
            try:
                # Build RAG chain
                llm = LLMCaller(api_key=openai_api_key, model=llm_model)
                rag = RAGChain(
                    vector_store=st.session_state.vector_store,
                    llm_caller=llm,
                    n_results=n_results,
                )

                # ── Retrieved chunks ──────────────────────────
                with st.spinner("Searching ChromaDB..."):
                    chunks, user_prompt, token_gen = rag.stream(query)

                # Show retrieved context
                st.subheader("📚 Retrieved Context")
                st.caption(
                    f"Found {len(chunks)} relevant chunks "
                    f"(lower distance = more relevant)"
                )

                for i, chunk in enumerate(chunks, 1):
                    score = chunk["relevance_score"]
                    title = chunk["metadata"].get("title", "Unknown")

                    color = "green" if score > 0.7 else "orange" if score > 0.4 else "red"
                    with st.expander(
                        f"Chunk {i} — {title} — "
                        f"Relevance: :{color}[{score:.1%}]",
                        expanded=i == 1,
                    ):
                        st.text(chunk["text"])
                        st.caption(f"Metadata: {chunk['metadata']}")

                st.divider()

                # ── Generated answer ──────────────────────────
                st.subheader("🤖 Generated Answer")
                st.caption(f"Model: `{llm_model}` | Chunks used: {len(chunks)}")

                answer_placeholder = st.empty()
                full_answer = ""

                # Stream tokens
                for token in token_gen:
                    full_answer += token
                    answer_placeholder.markdown(full_answer + "▌")

                answer_placeholder.markdown(full_answer)

                # Save to history
                st.session_state.history.append({
                    "query":   query,
                    "answer":  full_answer,
                    "chunks":  len(chunks),
                    "model":   llm_model,
                    "prompt":  user_prompt,
                })

                # Show full prompt (great for learning)
                with st.expander("🔬 See full prompt sent to LLM"):
                    st.text(user_prompt)
                    st.caption(
                        "This is the 'augmented' prompt — your query + retrieved context. "
                        "The LLM reads this and generates the answer above."
                    )

            except Exception as e:
                st.error(f"Query failed: {e}")
                st.exception(e)

        # ── Query history ──────────────────────────────────────
        if st.session_state.history:
            st.divider()
            st.subheader("📜 Query History")
            for i, item in enumerate(reversed(st.session_state.history[-5:]), 1):
                with st.expander(f"Q{i}: {item['query'][:60]}...", expanded=False):
                    st.markdown(f"**Answer:** {item['answer']}")
                    st.caption(
                        f"Model: {item['model']} | "
                        f"Chunks retrieved: {item['chunks']}"
                    )


# ══════════════════════════════════════════════════════════════
# TAB 3 — LEARN
# ══════════════════════════════════════════════════════════════

with tab_learn:
    st.header("🧠 How RAG Works — Visual Breakdown")

    st.markdown("""
    ## The RAG Pipeline

    ```
    YOUR CSV
        │
        ▼
    ┌─────────────────────────────────────────┐
    │  INGESTION (one time)                    │
    │                                          │
    │  CSV row → chunks → embedding → vector  │
    │  "Machine learning is..."               │
    │      → [0.23, -0.11, 0.87, ...]        │
    │                                          │
    │  ChromaDB stores:                        │
    │    text + vector + metadata              │
    └─────────────────────────────────────────┘
        │
        ▼
    ┌─────────────────────────────────────────┐
    │  QUERY (every time user asks)            │
    │                                          │
    │  "What is ML?" → embed query            │
    │      → [0.21, -0.09, 0.85, ...]        │
    │                                          │
    │  ChromaDB: cosine similarity search      │
    │      → finds 3 closest vectors          │
    │      → returns those text chunks        │
    └─────────────────────────────────────────┘
        │
        ▼
    ┌─────────────────────────────────────────┐
    │  AUGMENTED PROMPT                        │
    │                                          │
    │  System: "Answer only from context"      │
    │  User:   CONTEXT: [chunk1] [chunk2]...  │
    │           QUESTION: What is ML?          │
    └─────────────────────────────────────────┘
        │
        ▼
    ┌─────────────────────────────────────────┐
    │  LLM GENERATES ANSWER                    │
    │                                          │
    │  Reads context → writes grounded answer  │
    │  No hallucination — answer must come     │
    │  from the retrieved chunks               │
    └─────────────────────────────────────────┘
    ```
    """)

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🧬 Embedding Models Compared")
        st.markdown("""
        | Model | Dimensions | Cost | Quality |
        |---|---|---|---|
        | ChromaDB Default | 384 | Free | Good |
        | HuggingFace MiniLM | 384 | Free | Good |
        | OpenAI 3-small | 1536 | ~$0.02/1M tokens | Best |

        **What are dimensions?**
        Each dimension is a number. More dimensions = more nuance
        the model can capture in the text meaning.
        """)

    with col2:
        st.subheader("✂️ Chunking Strategies")
        st.markdown("""
        | Strategy | How | Best for |
        |---|---|---|
        | Fixed size | Split every N chars | Simple, fast |
        | Sentence | Split on `.!?` | Natural, readable |
        | Semantic | Split on topic change | Best quality |

        **Chunk overlap** prevents losing context at boundaries.
        If chunk 1 ends mid-sentence, the start of chunk 2
        repeats those last 50 characters.
        """)

    st.divider()
    st.subheader("🔑 Key Concepts")

    concepts = {
        "Vector / Embedding":   "A list of numbers representing text meaning. Similar text = similar numbers.",
        "Cosine Similarity":    "Measures angle between two vectors. 1.0 = identical meaning, 0.0 = unrelated.",
        "ChromaDB Collection":  "Like a table in a database, but stores vectors instead of plain data.",
        "Augmented Prompt":     "Your question + retrieved context, sent together to the LLM.",
        "Grounding":            "Making the LLM answer from your documents, not its training data.",
        "Hallucination":        "When LLM makes up facts. RAG prevents this by providing real context.",
    }

    for concept, explanation in concepts.items():
        st.markdown(f"**{concept}** — {explanation}")