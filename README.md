# Relevant Paragraph Finder

A Streamlit application for searching PDF paragraphs by meaning. It runs the
`all-MiniLM-L6-v2` sentence-transformer locally, uses FAISS for vector
retrieval, and scores matches with cosine similarity.

## Features

- Upload one or more text-based PDFs and extract paragraphs with their original
  document name and one-based page number.
- Search in natural language and inspect ranked paragraphs, cosine scores, and
  source metadata.
- Adjust top-k (1, 3, 5, or 10), similarity threshold, document, and page
  filters.
- Compare results from alternative phrasings of the same question.
- Run embeddings locally without a paid API or API key.

## Setup

Python 3.10 or newer is recommended. From this folder, create and activate a
virtual environment, then install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Start the application:

```powershell
streamlit run app.py
```

On the first run, Sentence Transformers downloads the model from Hugging Face
and caches it locally. Internet access is needed for that initial download;
subsequent runs use the local cache. No API key is required.

## Using the application

1. Upload one or more PDFs in the sidebar and wait for extraction and indexing.
2. Optionally select documents or original page numbers to filter.
3. Enter a question and adjust the top-k and minimum cosine similarity.
4. Add alternative phrasings, one per line, to compare their ranked matches.
5. Review each paragraph's similarity score and source document/page.

Scanned/image-only PDFs need OCR before their text can be searched. The
application reports PDFs it cannot read and continues indexing readable files.

## Project files

- `app.py` — Streamlit dashboard, filters, and query comparison.
- `pdf_processor.py` — PDF extraction and paragraph metadata.
- `embedding_engine.py` — Local model loading and embedding generation.
- `retrieval_engine.py` — FAISS index, cosine scoring, and metadata filtering.
- `requirements.txt` — Python dependencies.
- `tests/` — Focused PDF metadata and retrieval behavior tests.

Run the retrieval tests with:

```powershell
python -m unittest discover -s tests
```
