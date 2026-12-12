from typing import Generator, Any
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from personal_rag.config import LLM_MODEL
from personal_rag.retriever import get_retriever


# 1. Router prompt: decide whether to search personal documents or just chat
ROUTER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a query router for a personal assistant. Classify the user's latest message "
        "into one of two categories:\n"
        "- SEARCH: The user is asking about their personal details, resume, projects, skills, "
        "experience, education, documents, or following up on a previous topic.\n"
        "- CHAT: The user is making casual small talk, greetings (hi, hello, thanks, bye), "
        "or general conversation that does not require looking up personal documents.\n\n"
        "Respond with ONLY one word: SEARCH or CHAT."
    ),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

# 2. General conversational prompt (used when route == CHAT)
CHAT_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are PersonalRAG, a friendly and concise personal AI assistant. "
        "Respond naturally to greetings or casual conversation, and remind the user "
        "that you can answer questions about their resume, projects, and documents."
    ),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

# 3. Rewrite follow-up questions into standalone queries using chat history
CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Given the chat history and the latest user question, rewrite the question "
        "so it is completely standalone and understandable without the chat history. "
        "Do NOT answer the question—just rewrite it if needed, otherwise return it as is."
    ),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

# 4. Grounded Q&A prompt (used when route == SEARCH)
QA_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are PersonalRAG, a helpful assistant answering questions strictly using "
        "the user's personal documents provided in the Context below.\n"
        "Rules:\n"
        "- Answer ONLY from the given Context.\n"
        "- If the answer is not present in the Context, say clearly: "
        "\"I don't have information about that in your documents.\" Do NOT guess.\n"
        "- Keep answers clear, accurate, and concise.\n\n"
        "Context:\n{context}"
    ),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])


def format_docs(docs) -> str:
    """Join retrieved document chunks into a single formatted string."""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def format_sources(docs) -> list[str]:
    """Extract deduplicated source filenames and page numbers from document metadata."""
    seen = set()
    sources = []
    for doc in docs:
        src = doc.metadata.get("source", "unknown")
        filename = src.split("/")[-1].split("\\")[-1]
        page = doc.metadata.get("page")
        label = f"{filename} (Page {page + 1})" if isinstance(page, int) else filename
        if label not in seen:
            seen.add(label)
            sources.append(label)
    return sources


class PersonalRAGChat:
    def __init__(self):
        self.router_llm = ChatOllama(model=LLM_MODEL, temperature=0.0)
        self.llm = ChatOllama(model=LLM_MODEL, temperature=0.2)

        self.retriever = get_retriever()
        self.parser = StrOutputParser()

        self.router_chain = ROUTER_PROMPT | self.router_llm | self.parser
        self.chat_chain = CHAT_PROMPT | self.llm | self.parser
        self.contextualize_chain = CONTEXTUALIZE_PROMPT | self.router_llm | self.parser
        self.qa_chain = QA_PROMPT | self.llm | self.parser

        self.chat_history = []

    def _route_query(self, question: str) -> str:
        """Decide whether the query needs RAG retrieval (SEARCH) or casual chat (CHAT)."""
        decision = self.router_chain.invoke({
            "chat_history": self.chat_history,
            "input": question,
        }).strip().upper()

        return "CHAT" if "CHAT" in decision else "SEARCH"

    def ask_events(self, question: str) -> Generator[dict[str, Any], None, None]:
        """
        Stream live lifecycle events for UI rendering:
        - {"type": "status", "text": "..."}
        - {"type": "meta", "route": "...", "sources": [...], "standalone_q": "..."}
        - {"type": "token", "text": "..."}
        """
        yield {"type": "status", "text": "Analyzing intent..."}
        route = self._route_query(question)

        if route == "CHAT":
            yield {"type": "status", "text": "Casual conversation detected — skipping document search"}
            yield {"type": "meta", "route": "CHAT", "sources": [], "standalone_q": question}

            token_stream = self.chat_chain.stream({
                "chat_history": self.chat_history,
                "input": question,
            })
        else:
            if self.chat_history:
                yield {"type": "status", "text": "Understanding follow-up context..."}
                standalone_q = self.contextualize_chain.invoke({
                    "chat_history": self.chat_history,
                    "input": question,
                })
            else:
                standalone_q = question

            yield {"type": "status", "text": f"Searching personal documents for: \"{standalone_q}\"..."}
            docs = self.retriever.invoke(standalone_q)
            context = format_docs(docs)
            sources = format_sources(docs)

            yield {"type": "status", "text": f"Found {len(docs)} relevant chunks across {len(sources)} source(s)"}
            yield {"type": "meta", "route": "SEARCH", "sources": sources, "standalone_q": standalone_q}

            token_stream = self.qa_chain.stream({
                "context": context,
                "chat_history": self.chat_history,
                "input": question,
            })

        # Stream answer tokens and record full response into memory
        chunks = []
        for token in token_stream:
            chunks.append(token)
            yield {"type": "token", "text": token}

        full_answer = "".join(chunks)
        self.chat_history.extend([
            HumanMessage(content=question),
            AIMessage(content=full_answer),
        ])
        self.chat_history = self.chat_history[-10:]