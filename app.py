"""Streamlit interface for Relevant Paragraph Finder."""

import hashlib

import pandas as pd
import streamlit as st

from embedding_engine import create_embeddings, load_embedding_model
from pdf_processor import extract_paragraphs
from retrieval_engine import ParagraphSearch


@st.cache_resource(show_spinner=False)
def get_embedding_model():
    return load_embedding_model()


def upload_signature(uploaded_files) -> str:
    digest = hashlib.sha256()
    for uploaded_file in uploaded_files:
        content = uploaded_file.getvalue()
        digest.update(uploaded_file.name.encode("utf-8"))
        digest.update(len(content).to_bytes(8, byteorder="big"))
        digest.update(content)
    return digest.hexdigest()


def show_result(result: dict, rank: int) -> None:
    st.markdown(f"**{rank}. {result['document_name']} — page {result['page_number']}**")
    st.progress(
        max(0.0, min(1.0, result["similarity_score"])),
        text=f"Cosine similarity: {result['similarity_score']:.1%}",
    )
    st.write(result["text"])
    st.divider()


st.set_page_config(
    page_title="Relevant Paragraph Finder",
    page_icon="🔎",
    layout="wide",
)
st.markdown(
    """
    <style>
    .block-container { max-width: 1180px; padding-top: 2rem; }
    [data-testid="stMetric"] {
        background: #f5f7fb; border: 1px solid #e8ebf2;
        padding: 1rem; border-radius: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🔎 Relevant Paragraph Finder")
st.caption("Search your PDFs by meaning, compare query phrasings, and inspect every source.")

with st.sidebar:
    st.header("Documents & settings")
    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        help="Text-based PDFs are supported. Each result keeps its original file name and page.",
    )
    top_k = st.select_slider(
        "Maximum results per query",
        options=[1, 3, 5, 10],
        value=5,
        help="Top-k sets the maximum number of matching paragraphs shown.",
    )
    threshold = st.slider(
        "Minimum cosine similarity",
        min_value=0.30,
        max_value=0.90,
        value=0.40,
        step=0.05,
        format="%.2f",
        help="Higher thresholds are stricter and may remove weaker matches.",
    )

files = uploaded_files or []
signature = upload_signature(files) if files else ""
if signature != st.session_state.get("corpus_signature"):
    st.session_state["corpus_signature"] = signature
    st.session_state["paragraphs"] = []
    st.session_state["searcher"] = None
    st.session_state["index_errors"] = []

    if files:
        with st.spinner("Extracting PDF text and creating local embeddings…"):
            paragraphs, extraction_errors = extract_paragraphs(files)
            st.session_state["paragraphs"] = paragraphs
            st.session_state["index_errors"] = extraction_errors
            if paragraphs:
                try:
                    model = get_embedding_model()
                    vectors = create_embeddings(
                        [paragraph["text"] for paragraph in paragraphs], model
                    )
                    st.session_state["searcher"] = ParagraphSearch(paragraphs, vectors)
                except (ImportError, OSError, RuntimeError, ValueError) as exc:
                    st.session_state["index_errors"].append(
                        f"Could not create the local embedding index: {exc}"
                    )

if st.session_state.get("index_errors"):
    with st.sidebar:
        for error in st.session_state["index_errors"]:
            st.error(error)

searcher = st.session_state.get("searcher")
paragraphs = st.session_state.get("paragraphs", [])
if not files:
    st.info("Upload one or more PDFs in the sidebar to build your searchable collection.")
elif searcher is None:
    if not paragraphs:
        st.warning(
            "No readable paragraphs were found. Check that the PDFs contain selectable text."
        )
    else:
        st.warning("The documents were read, but the search index could not be created.")
else:
    st.sidebar.success(
        f"Indexed {len(paragraphs)} paragraphs from {len(files)} PDF(s)."
    )
    document_labels = {
        paragraph["document_id"]: (
            f"{paragraph['document_name']} ({paragraph['document_id'].split(':', 1)[0]})"
        )
        for paragraph in paragraphs
    }
    selected_labels = st.sidebar.multiselect(
        "Filter by document",
        options=list(document_labels.values()),
        default=list(document_labels.values()),
    )
    label_to_id = {label: document_id for document_id, label in document_labels.items()}
    selected_document_ids = [label_to_id[label] for label in selected_labels]
    available_pages = sorted(
        {
            int(paragraph["page_number"])
            for paragraph in paragraphs
            if paragraph["document_id"] in selected_document_ids
        }
    )
    selected_pages = st.sidebar.multiselect(
        "Filter by page number",
        options=available_pages,
        default=available_pages,
        help="Page numbers refer to the original PDF pages (starting at 1).",
    )

    st.subheader("Ask a question")
    query = st.text_input(
        "Search your documents",
        placeholder="What are the main recommendations for reducing energy use?",
        label_visibility="collapsed",
    )
    alternate_queries = st.text_area(
        "Compare alternative phrasings (one query per line)",
        placeholder="How can energy consumption be reduced?\nWhat steps save the most power?",
        height=92,
    )

    if query.strip():
        try:
            model = get_embedding_model()
            query_texts = [query.strip()]
            for alternative in alternate_queries.splitlines():
                alternative = alternative.strip()
                if alternative and alternative.casefold() not in {
                    item.casefold() for item in query_texts
                }:
                    query_texts.append(alternative)

            with st.spinner("Searching the indexed paragraphs…"):
                query_vectors = create_embeddings(query_texts, model)
                results_by_query = [
                    searcher.search(
                        query_vector,
                        top_k=top_k,
                        threshold=threshold,
                        document_ids=selected_document_ids,
                        page_numbers=selected_pages,
                    )
                    for query_vector in query_vectors
                ]

            st.subheader("Ranked results")
            st.caption(
                f"Showing {len(results_by_query[0])} matching paragraph(s), "
                f"up to {top_k}, at threshold {threshold:.2f}."
            )
            if results_by_query[0]:
                for rank, result in enumerate(results_by_query[0], start=1):
                    show_result(result, rank)
            else:
                st.info(
                    "No paragraphs meet the selected threshold and metadata filters. "
                    "Try a lower threshold, a different phrasing, or more documents."
                )

            if len(query_texts) > 1:
                st.subheader("Query comparison")
                st.caption(
                    "Each phrasing is embedded separately; rankings can change with its meaning."
                )
                comparison_rows = []
                for compared_query, compared_results in zip(
                    query_texts, results_by_query
                ):
                    for rank, result in enumerate(compared_results, start=1):
                        comparison_rows.append(
                            {
                                "Query": compared_query,
                                "Rank": rank,
                                "Document": result["document_name"],
                                "Page": result["page_number"],
                                "Cosine similarity": round(
                                    result["similarity_score"], 4
                                ),
                                "Paragraph": result["text"],
                            }
                        )
                if comparison_rows:
                    st.dataframe(
                        pd.DataFrame(comparison_rows),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("None of the phrasings returned results at this threshold.")
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            st.error(f"Search could not be completed: {exc}")
    else:
        st.info("Enter a question above to search the indexed paragraphs.")

with st.expander("How semantic search and retrieval settings work"):
    st.markdown(
        """
        - **Semantic search:** Each paragraph and question is encoded by the local
          `all-MiniLM-L6-v2` sentence-transformer. FAISS retrieves the nearest vectors;
          cosine similarity is then calculated to score the matches.
        - **Top-k:** Sets the maximum number of results after filtering. Increasing it
          reveals more lower-ranked matches; it does not make those matches more relevant.
        - **Similarity threshold:** Removes results below the selected cosine score.
          Raising it favors closer matches but can leave no results.
        - **Metadata filters:** Restrict the search to selected uploaded PDFs and their
          original one-based page numbers. Each result keeps its source metadata.
        - **Local model:** No paid API or key is used. The model is downloaded and
          cached locally on its first run.
        """
    )
