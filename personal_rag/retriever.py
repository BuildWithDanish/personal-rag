from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from personal_rag.config import COLLECTION_NAME, DB_DIR, EMBED_MODEL, TOP_K


def get_vectorstore() -> Chroma:
    """Disk par saved ChromaDB ko load karta hai."""
    if not DB_DIR.exists() or not any(DB_DIR.iterdir()):
        raise FileNotFoundError(
            f"Vector DB nahi mila: {DB_DIR}\n"
            "Pehle 'python -m personal_rag.ingest' chalao."
        )

    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    vectorstore = Chroma(
        persist_directory=str(DB_DIR),
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )
    return vectorstore


def get_retriever(k: int = TOP_K):
    """Similarity search ke liye LangChain retriever return karta hai."""
    vectorstore = get_vectorstore()
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )


if __name__ == "__main__":
    retriever = get_retriever()
    test_query = "What are my skills and projects?"
    print(f"Query: {test_query}\n")

    docs = retriever.invoke(test_query)
    print(f"Retrieved {len(docs)} chunks:\n")

    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "-")
        snippet = doc.page_content[:150].replace("\n", " ")
        print(f"[{i}] Source: {source} (Page: {page})")
        print(f"    Text: {snippet}...\n")