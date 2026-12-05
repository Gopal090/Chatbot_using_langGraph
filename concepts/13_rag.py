"""Concept 13: RAG as a tool.

A document is split into chunks, embedded locally with FastEmbed, stored in FAISS,
and exposed to the chatbot as `rag_tool`. The LLM decides when to look things up.

Usage:
    python concepts/13_rag.py                 # uses data/sample_notes.txt
    python concepts/13_rag.py path/to/file.pdf
"""
import sys
from typing import Annotated, TypedDict

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from common import ROOT, get_llm

llm = get_llm(temperature=0)

# ---------- 1. Load, split, embed, store ----------
path = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "data" / "sample_notes.txt")
loader = PyPDFLoader(path) if path.lower().endswith(".pdf") else TextLoader(path, encoding="utf-8")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
chunks = splitter.split_documents(docs)

embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
vector_store = FAISS.from_documents(chunks, embeddings)
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
print(f"Indexed {len(docs)} document(s) as {len(chunks)} chunks from {path}")


# ---------- 2. Retrieval tool ----------
@tool
def rag_tool(query: str) -> dict:
    """Retrieve relevant passages from the loaded document.
    Use this for factual or conceptual questions about the document's content."""
    results = retriever.invoke(query)
    return {
        "query": query,
        "context": [d.page_content for d in results],
        "metadata": [d.metadata for d in results],
    }


tools = [rag_tool]
llm_with_tools = llm.bind_tools(tools)


# ---------- 3. Graph ----------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


SYSTEM = SystemMessage(
    content="Answer questions about the document using rag_tool. "
    "If the answer is not in the retrieved context, say so."
)


def chat_node(state: ChatState):
    return {"messages": [llm_with_tools.invoke([SYSTEM, *state["messages"]])]}


graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", ToolNode(tools))
graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")
chatbot = graph.compile()

if __name__ == "__main__":
    question = "According to the notes, what is a checkpointer and why is it useful?"
    if len(sys.argv) > 2:
        question = " ".join(sys.argv[2:])
    out = chatbot.invoke({"messages": [HumanMessage(content=question)]})
    print("\nQ:", question)
    print("A:", out["messages"][-1].content)
