"""
Phase 1: Ingestion

data/docs/ ki files ko padho -> clean karo -> chunks mein todo
-> embed karo (Ollama) -> Chroma mein store karo -> verify karo.

Run (project root se):
    python -m personal_rag.ingest
"""

import hashlib
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from personal_rag.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    DB_DIR,
    DOCS_DIR,
    EMBED_BATCH_SIZE,
    EMBED_MODEL,
    SUPPORTED,
)


class IngestionError(RuntimeError):
    """Raised when documents cannot be indexed successfully."""


# ---------------------------------------------------------------
# Step 1: File discovery
# ---------------------------------------------------------------
def discover_files() -> list[Path]:
    if not DOCS_DIR.exists():
        raise IngestionError(f"Documents folder does not exist: {DOCS_DIR}")

    files = []
    for f in sorted(DOCS_DIR.iterdir()):
        if f.is_dir():
            continue
        # hidden / temp files (.DS_Store, ~$resume.docx) ignore karo
        if f.name.startswith(".") or f.name.startswith("~$"):
            continue
        if f.suffix.lower() not in SUPPORTED:
            print(f"[SKIP] {f.name} (unsupported type)")
            continue
        files.append(f)
    print("step1")
    print(files)
    return files


# ---------------------------------------------------------------
# Step 2 + 3: Loading + cleaning
# ---------------------------------------------------------------
def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)          # extra spaces/tabs
    text = re.sub(r" *\n *", "\n", text)         # line ke aas-paas ke spaces
    text = re.sub(r"\n{3,}", "\n\n", text)   
    print("Step2")    
    print(text)    # 3+ newlines -> 2
    return text.strip()


def load_documents(files: list[Path]) -> list[Document]:
    docs: list[Document] = []

    for f in files:
        is_pdf = f.suffix.lower() == ".pdf"
        try:
            loader = (
                PyPDFLoader(str(f))
                if is_pdf
                else TextLoader(str(f), encoding="utf-8")
            )
            loaded = loader.load()
        except Exception as e:  # ek file kharab ho to baaki chalti rahein
            print(f"[SKIP] {f.name}: load nahi hui ({type(e).__name__}: {e})")
            continue

        kept = 0
        for d in loaded:
            text = clean_text(d.page_content)
            if not text:
                continue
            metadata = {"source": f.name}
            if is_pdf and "page" in d.metadata:
                metadata["page"] = int(d.metadata["page"]) + 1  # 1-indexed
            docs.append(Document(page_content=text, metadata=metadata))
            kept += 1

        if kept == 0:
            hint = " (scanned PDF? OCR chahiye)" if is_pdf else ""
            print(f"[SKIP] {f.name}: text nahi mila{hint}")
        else:
            print(f"[OK]   {f.name}: {kept} page/section loaded")

    print("Step3" + str(docs))
    return docs


# ---------------------------------------------------------------
# Step 4 + 5: Chunking + metadata
# ---------------------------------------------------------------
def make_chunk_id(source: str, index: int, text: str) -> str:
    raw = f"{source}|{index}|{text}".encode("utf-8")
    print("Step4" + str(raw))
    return hashlib.sha256(raw).hexdigest()[:16]


def split_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(docs)

    counters: dict[str, int] = defaultdict(int)
    for c in chunks:
        source = c.metadata["source"]
        idx = counters[source]
        counters[source] += 1
        c.metadata["chunk_index"] = idx
        c.metadata["chunk_id"] = make_chunk_id(source, idx, c.page_content)
    print("Step5" + str(chunks))
    return chunks


# ---------------------------------------------------------------
# Step 6 + 7: Embedding + storage
# ---------------------------------------------------------------
def get_embeddings() -> OllamaEmbeddings:
    """Embedding model ko ek baar test karo. DB delete karne se PEHLE."""
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    try:
        vectors = embeddings.embed_query("test")
        print("Step6" + str(vectors))
    except Exception as e:
        msg = str(e).lower()
        if "not found" in msg:
            detail = f"Embedding model '{EMBED_MODEL}' was not found. Run: ollama pull {EMBED_MODEL}"
        else:
            detail = f"Could not connect to Ollama. Ensure it is running with `ollama serve`. Details: {e}"
        raise IngestionError(detail) from e

    return embeddings


def reset_db() -> None:
    """Option A: har run par purani DB delete -> duplicates nahi banenge."""
    if DB_DIR.exists():
        try:
            shutil.rmtree(DB_DIR)
        except OSError as e:
            raise IngestionError(
                f"Could not clear the vector database at {DB_DIR}. "
                "Close other app connections and try again."
            ) from e


def store_chunks(chunks: list[Document], embeddings: OllamaEmbeddings) -> Chroma:
    reset_db()
    db = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(DB_DIR),
    )

    total = len(chunks)
    for start in range(0, total, EMBED_BATCH_SIZE):
        batch = chunks[start : start + EMBED_BATCH_SIZE]
        ids = [c.metadata["chunk_id"] for c in batch]
        db.add_documents(batch, ids=ids)
        print(f"  Embedded {min(start + EMBED_BATCH_SIZE, total)}/{total}")
    return db


# ---------------------------------------------------------------
# Step 8: Verification
# ---------------------------------------------------------------
def verify(db: Chroma, expected: int):
    stored = len(db.get()["ids"])
    status = "OK" if stored == expected else "MISMATCH"
    print(f"\n[VERIFY] Chunks in DB: {stored} (expected {expected}) -> {status}")
    if stored != expected:
        raise IngestionError(
            f"Vector database contains {stored} chunks; expected {expected}. "
            "The document sync did not complete."
        )

    results = db.similarity_search("What are my skills?", k=1)
    if results:
        top = results[0]
        snippet = top.page_content[:150].replace("\n", " ")
        print(f"[VERIFY] Test query top source: {top.metadata.get('source')}")
        print(f"[VERIFY] Snippet: {snippet}...")


# ---------------------------------------------------------------
# main
# ---------------------------------------------------------------
def main() -> int:
    files = discover_files()
    if not files:
        raise IngestionError(
            f"No supported documents found in {DOCS_DIR}. "
            f"Supported file types: {', '.join(sorted(SUPPORTED))}."
        )

    docs = load_documents(files)
    if not docs:
        raise IngestionError(
            "No text could be extracted from the uploaded documents. "
            "Check that the files are readable and PDFs contain selectable text."
        )

    chunks = split_documents(docs)
    if not chunks:
        raise IngestionError("No text chunks were created from the documents.")
    print(f"\nFiles: {len(files)} | Sections: {len(docs)} | Chunks: {len(chunks)}")

    embeddings = get_embeddings()
    print("Embedding model ready. Storing in Chroma...")
    db = store_chunks(chunks, embeddings)

    verify(db, expected=len(chunks))
    print(f"\nDone. DB saved at: {DB_DIR}")
    return len(chunks)


if __name__ == "__main__":
    try:
        main()
    except IngestionError as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(1)