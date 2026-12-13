import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from langchain_core.documents import Document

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

    def test_store_chunks_updates_existing_database_and_removes_stale_chunks(self):
        vectorstore = Mock()
        vectorstore.get.return_value = {"ids": ["existing", "stale"]}
        chunk = Document(
            page_content="updated text",
            metadata={"chunk_id": "existing", "source": "notes.txt"},
        )
        new_chunk = Document(
            page_content="new text",
            metadata={"chunk_id": "new", "source": "notes.txt"},
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            marker = Path(temp_dir, "keep-existing-database")
            marker.write_text("existing", encoding="utf-8")
            with (
                patch.object(ingest, "DB_DIR", Path(temp_dir)),
                patch.object(ingest, "Chroma", return_value=vectorstore),
            ):
                result = ingest.store_chunks([chunk, new_chunk], Mock())
                self.assertTrue(marker.exists())

        self.assertIs(result, vectorstore)
        vectorstore.get.assert_called_once_with(include=[])
        vectorstore.add_documents.assert_called_once_with(
            [chunk, new_chunk],
            ids=["existing", "new"],
        )
        vectorstore.delete.assert_called_once_with(ids=["stale"])

    def test_store_chunks_keeps_old_chunks_when_adding_new_chunks_fails(self):
        vectorstore = Mock()
        vectorstore.get.return_value = {"ids": ["old"]}
        vectorstore.add_documents.side_effect = RuntimeError("write failed")

        with (
            patch.object(ingest, "Chroma", return_value=vectorstore),
            self.assertRaisesRegex(RuntimeError, "write failed"),
        ):
            ingest.store_chunks(
                [
                    Document(
                        page_content="new text",
                        metadata={"chunk_id": "new", "source": "notes.txt"},
                    )
                ],
                Mock(),
            )

        vectorstore.delete.assert_not_called()

    def test_store_chunks_can_refresh_while_previous_database_handle_is_open(self):
        class FakeEmbeddings:
            def embed_documents(self, texts):
                return [[1.0, float(len(text))] for text in texts]

            def embed_query(self, text):
                return [1.0, float(len(text))]

        embeddings = FakeEmbeddings()
        first_chunk = Document(
            page_content="first document",
            metadata={"chunk_id": "first", "source": "notes.txt"},
        )
        refreshed_chunk = Document(
            page_content="refreshed document",
            metadata={"chunk_id": "refreshed", "source": "notes.txt"},
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(ingest, "DB_DIR", Path(temp_dir)):
                previous_db = ingest.store_chunks([first_chunk], embeddings)
                refreshed_db = ingest.store_chunks([refreshed_chunk], embeddings)

                self.assertEqual(refreshed_db.get(include=[])["ids"], ["refreshed"])
                self.assertEqual(previous_db.get(include=[])["ids"], ["refreshed"])


if __name__ == "__main__":
    unittest.main()
