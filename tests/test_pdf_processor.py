import unittest

import pymupdf

from pdf_processor import extract_paragraphs


class UploadedFile:
    def __init__(self, name, content):
        self.name = name
        self.content = content

    def getvalue(self):
        return self.content


class PdfProcessorTests(unittest.TestCase):
    def test_extracts_paragraphs_with_original_file_and_page(self):
        pdf = pymupdf.open()
        first_page = pdf.new_page()
        first_page.insert_text(
            (72, 72), "First paragraph wraps\nacross two lines."
        )
        first_page.insert_text((72, 110), "Second paragraph.")
        pdf.new_page().insert_text((72, 72), "Text from page two.")

        paragraphs, errors = extract_paragraphs(
            [UploadedFile("sample.pdf", pdf.tobytes())]
        )

        self.assertEqual(errors, [])
        self.assertEqual(
            [(item["text"], item["document_name"], item["page_number"]) for item in paragraphs],
            [
                ("First paragraph wraps across two lines.", "sample.pdf", 1),
                ("Second paragraph.", "sample.pdf", 1),
                ("Text from page two.", "sample.pdf", 2),
            ],
        )

    def test_reports_invalid_pdf_without_hiding_other_documents(self):
        pdf = pymupdf.open()
        pdf.new_page().insert_text((72, 72), "Readable text.")

        paragraphs, errors = extract_paragraphs(
            [
                UploadedFile("broken.pdf", b"not a PDF"),
                UploadedFile("valid.pdf", pdf.tobytes()),
            ]
        )

        self.assertEqual(len(paragraphs), 1)
        self.assertEqual(paragraphs[0]["document_name"], "valid.pdf")
        self.assertEqual(paragraphs[0]["document_id"], "2:valid.pdf")
        self.assertEqual(paragraphs[0]["page_number"], 1)
        self.assertEqual(len(errors), 1)
        self.assertIn("broken.pdf", errors[0])


if __name__ == "__main__":
    unittest.main()
