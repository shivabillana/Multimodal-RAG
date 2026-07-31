import os
from pathlib import Path

import requests
import streamlit as st

# The FastAPI backend URL. Falls back to localhost for local dev.
# In production (Streamlit Cloud), set STREAMLIT_API_URL to the App Runner URL.
API_URL = os.getenv("STREAMLIT_API_URL", "http://localhost:8000")

# Where page images live on disk. Only used for local dev — in production,
# the frontend can't access the backend's filesystem, so citation images
# won't display unless served over HTTP (a future improvement).
# For now: try to load images if we're running locally; skip otherwise.
LOCAL_IMAGES_ROOT = Path(__file__).parent.parent / "data"


st.set_page_config(
    page_title="NVIDIA 10-K RAG",
    page_icon="📊",
    layout="wide",
)


# ---------- Sidebar ----------

with st.sidebar:
    st.title("About")
    st.markdown(
        """
        **Multimodal RAG** over NVIDIA's FY2024–FY2026 10-K filings.

        Ask questions in natural language. The system retrieves relevant chunks
        from a vector database (Qdrant), attaches the corresponding page images,
        and asks GPT-4o mini to answer using both.

        **Stack:**
        - Embeddings: `bge-small-en-v1.5`
        - Vector DB: Qdrant Cloud
        - LLM: GPT-4o mini (vision)
        - Backend: FastAPI on AWS App Runner

        **Eval:** 48/60 (80%) on 30-question golden set  
        (vs 41/60 for text-only baseline)
        """
    )
    st.markdown("---")

    # Fetch backend info if available
    try:
        info = requests.get(f"{API_URL}/info", timeout=5).json()
        st.markdown("**Corpus:**")
        for doc in info.get("corpus", []):
            st.markdown(f"- `{doc}`")
    except Exception:
        st.caption("(Backend info unavailable)")


# ---------- Main ----------

st.title("📊 NVIDIA 10-K Multimodal RAG")
st.caption("Ask questions about NVIDIA's fiscal 2024, 2025, and 2026 annual reports.")

# Sample questions to help users get started
with st.expander("💡 Example questions"):
    examples = [
        "What was NVIDIA's total revenue in fiscal 2024?",
        "How did Data Center revenue grow from FY2024 to FY2025?",
        "Who is NVIDIA's Chief Financial Officer?",
        "What percentage of FY2025 revenue came from outside the US?",
        "Which foundry does NVIDIA rely on for chip manufacturing?",
    ]
    for q in examples:
        st.code(q, language=None)


# Question input
question = st.text_input(
    "Your question:",
    placeholder="e.g., What was NVIDIA's data center revenue in fiscal 2024?",
    key="question_input",
)

col1, col2 = st.columns([1, 5])
with col1:
    ask = st.button("Ask", type="primary", width="stretch")


# ---------- Handle submit ----------

if ask and question.strip():
    with st.spinner("Retrieving and generating answer..."):
        try:
            response = requests.post(
                f"{API_URL}/query",
                json={"question": question},
                timeout=60,
            )
            response.raise_for_status()
            result = response.json()
        except requests.exceptions.Timeout:
            st.error("Request timed out after 60 seconds. Try a simpler question or retry.")
            st.stop()
        except requests.exceptions.RequestException as e:
            st.error(f"Failed to reach backend: {e}")
            st.stop()

    # --- Answer ---
    st.markdown("### Answer")

    if result.get("refused"):
        st.warning(f"Refused to answer: {result.get('refusal_reason', 'unknown reason')}")

    st.markdown(result["answer"])

    # --- Metadata footer ---
    st.caption(
        f"Model: `{result['model']}`  ·  Latency: {result['latency_ms']}ms  ·  "
        f"Retrieved: {len(result.get('retrieved', []))} chunks"
    )

    # --- Citations ---
    citations = result.get("citations", [])
    retrieved = result.get("retrieved", [])

    if citations:
        st.markdown("### Sources")
        for c in citations:
            # Find the retrieved chunk matching this citation
            chunk = next((r for r in retrieved if r["chunk_id"] == c["chunk_id"]), None)

            with st.expander(
                f"**[{c['index']}]** {c['source_doc']} — {c['fiscal_year']}, page {c['page_number']}"
            ):
                if chunk:
                    st.markdown("**Retrieved text:**")
                    st.text(chunk["text"][:1500] + ("..." if len(chunk["text"]) > 1500 else ""))

                    # Try to display the page image (works when running locally)
                    image_path = LOCAL_IMAGES_ROOT / chunk["image_path"]
                    if image_path.exists():
                        st.markdown("**Page image:**")
                        st.image(str(image_path), width="stretch")
                    else:
                        st.caption(f"(Page image not accessible from frontend: `{chunk['image_path']}`)")

    # --- All retrieved chunks (for the curious / debugging) ---
    if retrieved:
        with st.expander(f"🔍 All retrieved chunks ({len(retrieved)})"):
            for i, r in enumerate(retrieved, 1):
                st.markdown(
                    f"**{i}.** `{r['chunk_id']}` — {r['source_doc']} page {r['page_number']}  "
                    f"(score: {r['score']:.4f})"
                )
                st.text(r['text'][:400] + ("..." if len(r['text']) > 400 else ""))
                st.markdown("---")

elif ask and not question.strip():
    st.warning("Please enter a question.")