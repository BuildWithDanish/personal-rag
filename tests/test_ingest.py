import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from personal_rag import ingest


class IngestionFailureTests(unittest.TestCase):
    def test_main_fails_when_no_supported_documents_exist(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(ingest, "DOCS_DIR", Path(temp_dir)):
                with self.assertRaisesRegex(ingest.IngestionError, "No supported documents"):
                    ingest.main()

    def test_main_fails_when_documents_contain_no_extractable_text(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            Path(temp_dir, "empty.txt").write_text("", encoding="utf-8")
            with (
                patch.object(ingest, "DOCS_DIR", Path(temp_dir)),
                patch.object(ingest, "load_documents", return_value=[]),
            ):
                with self.assertRaisesRegex(ingest.IngestionError, "No text could be extracted"):
                    ingest.main()

    def test_verification_fails_when_chunk_count_does_not_match(self):
        vectorstore = Mock()
        vectorstore.get.return_value = {"ids": ["one"]}

        with self.assertRaisesRegex(ingest.IngestionError, "did not complete"):
            ingest.verify(vectorstore, expected=2)

    def test_embedding_failure_is_reported_as_an_ingestion_error(self):
        embeddings = Mock()
        embeddings.embed_query.side_effect = ConnectionError("connection refused")

        with patch.object(ingest, "OllamaEmbeddings", return_value=embeddings):
            with self.assertRaisesRegex(ingest.IngestionError, "ollama serve"):
                ingest.get_embeddings()


if __name__ == "__main__":
    unittest.main()
