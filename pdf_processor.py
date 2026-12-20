"""Extract readable paragraphs from uploaded PDF files."""

import re
from typing import Protocol

import pymupdf as fitz


class UploadedPdf(Protocol):
    """The small part of Streamlit's UploadedFile interface used here."""

    name: str

    def getvalue(self) -> bytes: ...


Paragraph = dict[str, str | int]


def _split_paragraphs(page_text: str) -> list[str]:
    """Split page text on blank lines and join PDF-wrapped lines."""
    blocks = re.split(r"\n\s*\n+", page_text.replace("\r\n", "\n"))
    paragraphs = []
    for block in blocks:
        block = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", block)
        paragraph = re.sub(r"\s+", " ", block).strip()
        if paragraph:
            paragraphs.append(paragraph)
    return paragraphs


def extract_paragraphs(
    uploaded_files: list[UploadedPdf],
) -> tuple[list[Paragraph], list[str]]:
    """Return paragraphs with their original file name and one-based page."""
    paragraphs: list[Paragraph] = []
    errors: list[str] = []

    for upload_number, uploaded_file in enumerate(uploaded_files, start=1):
        document_name = uploaded_file.name
        document_id = f"{upload_number}:{document_name}"
        try:
            content = uploaded_file.getvalue()
            if not content:
                errors.append(f"{document_name}: the uploaded file is empty.")
                continue

            with fitz.open(stream=content, filetype="pdf") as document:
                for page_number, page in enumerate(document, start=1):
                    for block in page.get_text("blocks"):
                        if len(block) > 6 and block[6] != 0:
                            continue
                        for text in _split_paragraphs(block[4]):
                            paragraphs.append(
                                {
                                    "text": text,
                                    "document_name": document_name,
                                    "document_id": document_id,
                                    "page_number": page_number,
                                }
                            )
        except (
            fitz.EmptyFileError,
            fitz.FileDataError,
            OSError,
            RuntimeError,
            ValueError,
        ) as exc:
            errors.append(f"{document_name}: could not read this PDF ({exc}).")

    return paragraphs, errors
