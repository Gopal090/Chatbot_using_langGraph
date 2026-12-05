"""LangGraph chatbot backend.

Brings the tutorial concepts together in one graph:
- Groq LLM with tool calling (web search, calculator, stock price)
- RAG over a PDF uploaded for the current conversation (FAISS + local FastEmbed embeddings)
- Human-in-the-loop approval before the `place_order` tool runs
- SQLite checkpointer so every conversation (thread) survives restarts
"""
import os
import sqlite3
import time
from pathlib import Path
from typing import Annotated, TypedDict

import yfinance as yf
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.vectorstores import FAISS
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import interrupt

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DB_PATH = ROOT / "chatbot.db"
INDEX_DIR = ROOT / "faiss_index"

# -------------------
# 1. LLM
# -------------------
llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.3)

# -------------------
# 2. RAG: one FAISS index per thread
# -------------------
_embeddings = None
_retrievers: dict[str, VectorStoreRetriever] = {}


def get_embeddings():
    """Load the local embedding model once (downloaded on first use)."""
    global _embeddings
    if _embeddings is None:
        from langchain_community.embeddings import FastEmbedEmbeddings

        _embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    return _embeddings


def ingest_pdf(thread_id: str, pdf_path: str, filename: str) -> dict:
    """Split and embed a PDF, then save its FAISS index for this thread."""
    docs = PyPDFLoader(pdf_path).load()
    chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
    if not chunks:
        raise ValueError("No text could be extracted from this PDF.")
    store = FAISS.from_documents(chunks, get_embeddings())
    folder = INDEX_DIR / thread_id
    store.save_local(str(folder))
    (folder / "source.txt").write_text(filename, encoding="utf-8")
    _retrievers[thread_id] = store.as_retriever(search_kwargs={"k": 4})
    return {"filename": filename, "pages": len(docs), "chunks": len(chunks)}


def get_retriever(thread_id: str):
    if thread_id in _retrievers:
        return _retrievers[thread_id]
    folder = INDEX_DIR / thread_id
    if folder.exists():
        # The index was created by this app, so loading it is safe.
        store = FAISS.load_local(str(folder), get_embeddings(), allow_dangerous_deserialization=True)
        _retrievers[thread_id] = store.as_retriever(search_kwargs={"k": 4})
        return _retrievers[thread_id]
    return None


def get_document_name(thread_id: str) -> str | None:
    source = INDEX_DIR / thread_id / "source.txt"
    return source.read_text(encoding="utf-8") if source.exists() else None


# -------------------
# 3. Tools
# -------------------
search_tool = DuckDuckGoSearchRun(region="us-en")


@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """Perform a basic arithmetic operation on two numbers.
    Supported operations: add, sub, mul, div."""
    if operation == "add":
        result = first_num + second_num
    elif operation == "sub":
        result = first_num - second_num
    elif operation == "mul":
        result = first_num * second_num
    elif operation == "div":
        if second_num == 0:
            return {"error": "Division by zero is not allowed"}
        result = first_num / second_num
    else:
        return {"error": f"Unsupported operation '{operation}'"}
    return {"first_num": first_num, "second_num": second_num, "operation": operation, "result": result}


@tool
def get_stock_price(symbol: str) -> dict:
    """Get the latest stock price for a ticker symbol such as 'AAPL', 'TSLA' or 'INFY.NS'."""
    try:
        info = yf.Ticker(symbol).fast_info
        return {"symbol": symbol.upper(), "price": round(float(info["last_price"]), 2), "currency": info["currency"]}
    except Exception as e:
        return {"error": f"Could not fetch price for {symbol}: {e}"}


@tool
def rag_tool(query: str, config: RunnableConfig) -> dict:
    """Search the PDF the user uploaded in this conversation and return relevant passages.
    Use it for any question about the uploaded document."""
    thread_id = config["configurable"]["thread_id"]
    retriever = get_retriever(thread_id)
    if retriever is None:
        return {"error": "No document has been uploaded in this chat. Ask the user to upload a PDF."}
    results = retriever.invoke(query)
    return {
        "query": query,
        "source": get_document_name(thread_id),
        "context": [d.page_content for d in results],
        "pages": [d.metadata.get("page") for d in results],
    }


@tool
def place_order(symbol: str, quantity: int) -> dict:
    """Place a (simulated) order to buy shares of a stock. A human must approve it first."""
    decision = interrupt(f"Approve buying {quantity} share(s) of {symbol.upper()}?")
    if str(decision).strip().lower() in {"yes", "y", "approve"}:
        return {"status": "success", "message": f"Order placed for {quantity} share(s) of {symbol.upper()} (simulated)."}
    return {"status": "cancelled", "message": f"The user rejected the order for {quantity} share(s) of {symbol.upper()}."}


tools = [search_tool, calculator, get_stock_price, rag_tool, place_order]
llm_with_tools = llm.bind_tools(tools)


# -------------------
# 4. State and nodes
# -------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState, config: RunnableConfig):
    """LLM node that either answers or asks for a tool call."""
    doc = get_document_name(config["configurable"]["thread_id"])
    doc_note = (
        f"The user has uploaded a PDF named '{doc}'. Use rag_tool for questions about it."
        if doc
        else "No PDF is uploaded in this chat yet."
    )
    system = SystemMessage(
        content=(
            "You are a helpful assistant. Use tools when they help: web search for current "
            "events, calculator for arithmetic, get_stock_price for stock prices, rag_tool for "
            "the uploaded document, and place_order only when the user clearly asks to buy shares. "
            f"{doc_note} Keep answers clear and concise."
        )
    )
    response = llm_with_tools.invoke([system, *state["messages"]], config=config)
    return {"messages": [response]}


# -------------------
# 5. Checkpointer (SQLite) + thread titles
# -------------------
conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
checkpointer = SqliteSaver(conn)
conn.execute(
    "CREATE TABLE IF NOT EXISTS thread_meta (thread_id TEXT PRIMARY KEY, title TEXT, created_at REAL)"
)
conn.commit()

# -------------------
# 6. Graph
# -------------------
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", ToolNode(tools))
graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)


# -------------------
# 7. Helpers for the UI / CLI
# -------------------
def make_config(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}}


def save_thread_title(thread_id: str, first_message: str) -> None:
    title = first_message.strip().replace("\n", " ")
    title = title[:40] + ("..." if len(title) > 40 else "")
    conn.execute(
        "INSERT OR IGNORE INTO thread_meta (thread_id, title, created_at) VALUES (?, ?, ?)",
        (thread_id, title, time.time()),
    )
    conn.commit()


def list_threads() -> list[tuple[str, str]]:
    """Return (thread_id, title) pairs, newest first."""
    rows = conn.execute("SELECT thread_id, title FROM thread_meta ORDER BY created_at DESC").fetchall()
    known = {r[0] for r in rows}
    # Threads that have checkpoints but no title row (e.g. created from the CLI)
    for cp in checkpointer.list(None):
        tid = cp.config["configurable"]["thread_id"]
        if tid not in known:
            known.add(tid)
            rows.append((tid, tid[:8]))
    return rows


def get_messages(thread_id: str) -> list[BaseMessage]:
    return chatbot.get_state(make_config(thread_id)).values.get("messages", [])


def get_pending_interrupt(thread_id: str) -> str | None:
    """Return the approval question if the graph is paused, else None."""
    state = chatbot.get_state(make_config(thread_id))
    for task in state.tasks:
        if task.interrupts:
            return str(task.interrupts[0].value)
    return None
