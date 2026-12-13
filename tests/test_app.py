import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

from personal_rag import config, ingest


class AppRefreshTests(unittest.TestCase):
    def test_chat_renders_user_bubble_and_keyed_chat_input(self):
        app_path = Path(__file__).parents[1] / "personal_rag" / "app.py"
        bot = Mock()
        bot.chat_history = []

        with patch("personal_rag.chat.PersonalRAGChat", return_value=bot):
            app = AppTest.from_file(str(app_path))
            app.session_state["messages"] = [
                {"role": "user", "content": "Question from the user"},
                {
                    "role": "assistant",
                    "content": "Answer from PersonalRAG",
                    "route": "CHAT",
                    "sources": [],
                },
            ]
            app = app.run()

        self.assertFalse(app.exception)
        self.assertIsNotNone(app.get_by_key("user-bubble-0"))
        self.assertIsNotNone(app.get_by_key("chat-prompt"))

    def test_upload_saves_file_to_the_configured_documents_directory(self):
        app_path = Path(__file__).parents[1] / "personal_rag" / "app.py"
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(config, "DOCS_DIR", Path(temp_dir)):
                app = AppTest.from_file(str(app_path)).run()
                app.file_uploader[0].set_value(
                    ("from-ui.txt", b"uploaded text", "text/plain")
                )
                app = app.run()

            self.assertFalse(app.exception)
            self.assertEqual(
                (Path(temp_dir) / "from-ui.txt").read_bytes(),
                b"uploaded text",
            )

    def test_refresh_runs_when_no_vector_database_is_initialized(self):
        app_path = Path(__file__).parents[1] / "personal_rag" / "app.py"
        with patch.object(
            ingest,
            "main",
            side_effect=ingest.IngestionError("simulated sync failure"),
        ):
            app = AppTest.from_file(str(app_path)).run()
            refresh = next(button for button in app.button if "Refresh Docs" in button.label)
            app = refresh.click().run()

        self.assertFalse(app.exception)
        self.assertTrue(any("simulated sync failure" in item.value for item in app.error))
        self.assertIsNone(app.session_state["bot"])


if __name__ == "__main__":
    unittest.main()
