import unittest

import numpy as np

from retrieval_engine import ParagraphSearch


class ParagraphSearchTests(unittest.TestCase):
    def setUp(self):
        self.paragraphs = [
            {
                "text": "Best match",
                "document_name": "report-a.pdf",
                "document_id": "1:report-a.pdf",
                "page_number": 2,
            },
            {
                "text": "Second match",
                "document_name": "report-b.pdf",
                "document_id": "2:report-b.pdf",
                "page_number": 4,
            },
            {
                "text": "Unrelated paragraph",
                "document_name": "report-a.pdf",
                "document_id": "1:report-a.pdf",
                "page_number": 3,
            },
        ]
        embeddings = np.array(
            [
                [1.0, 0.0],
                [0.8, 0.6],
                [0.0, 1.0],
            ],
            dtype=np.float32,
        )
        self.searcher = ParagraphSearch(self.paragraphs, embeddings)
        self.query = np.array([1.0, 0.0], dtype=np.float32)

    def test_ranks_by_cosine_and_preserves_source_metadata(self):
        results = self.searcher.search(self.query, top_k=3, threshold=0.0)

        self.assertEqual(
            [(result["document_name"], result["page_number"]) for result in results],
            [("report-a.pdf", 2), ("report-b.pdf", 4), ("report-a.pdf", 3)],
        )
        self.assertAlmostEqual(results[1]["similarity_score"], 0.8, places=5)

    def test_top_k_and_threshold_change_the_result_set(self):
        all_results = self.searcher.search(self.query, top_k=3, threshold=0.0)
        strict_results = self.searcher.search(self.query, top_k=3, threshold=0.75)
        top_one = self.searcher.search(self.query, top_k=1, threshold=0.0)

        self.assertEqual(len(all_results), 3)
        self.assertEqual(len(strict_results), 2)
        self.assertEqual(len(top_one), 1)

    def test_query_embedding_changes_the_ranked_results(self):
        x_query = self.searcher.search(self.query, top_k=2, threshold=0.0)
        y_query = self.searcher.search(
            np.array([0.0, 1.0], dtype=np.float32), top_k=2, threshold=0.0
        )

        self.assertEqual(x_query[0]["text"], "Best match")
        self.assertEqual(y_query[0]["text"], "Unrelated paragraph")

    def test_document_and_page_filters_apply_before_top_k(self):
        results = self.searcher.search(
            self.query,
            top_k=1,
            threshold=0.0,
            document_ids={"2:report-b.pdf"},
            page_numbers={4},
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["text"], "Second match")
        self.assertEqual(results[0]["page_number"], 4)


if __name__ == "__main__":
    unittest.main()
