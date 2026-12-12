from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE_DIR / "data" / "docs"
DB_DIR = BASE_DIR / "chroma_db"

# Models (Ollama)
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2:3b"

# Vector DB
COLLECTION_NAME = "my_personal_rag"

# Chunking
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80

# Retrieval (Phase 2 mein use hoga)
TOP_K = 4

# Ingestion
SUPPORTED = {".pdf", ".txt", ".md"}
EMBED_BATCH_SIZE = 32