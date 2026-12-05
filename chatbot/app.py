"""Streamlit frontend for the LangGraph chatbot.

Run with:  streamlit run chatbot/app.py
"""
import tempfile
import uuid

import streamlit as st
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langgraph.types import Command

from backend import (
    chatbot,
    get_document_name,
    get_messages,
    get_pending_interrupt,
    ingest_pdf,
    list_threads,
    make_config,
    save_thread_title,
)

st.set_page_config(page_title="LangGraph Chatbot", page_icon="💬")

# -------------------
# Session state
# -------------------
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

thread_id = st.session_state.thread_id
config = make_config(thread_id)


def new_chat():
    st.session_state.thread_id = str(uuid.uuid4())


def open_chat(tid: str):
    st.session_state.thread_id = tid


# -------------------
# Sidebar
# -------------------
with st.sidebar:
    st.title("LangGraph Chatbot")
    st.button("➕ New chat", on_click=new_chat, use_container_width=True)

    st.subheader("Document (RAG)")
    doc_name = get_document_name(thread_id)
    if doc_name:
        st.success(f"Using: {doc_name}")
    uploaded = st.file_uploader("Upload a PDF for this chat", type=["pdf"])
    if uploaded is not None and uploaded.name != doc_name:
        with st.spinner("Indexing PDF..."):
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(uploaded.getvalue())
            try:
                info = ingest_pdf(thread_id, tmp.name, uploaded.name)
                st.success(f"Indexed {info['pages']} pages ({info['chunks']} chunks).")
                st.rerun()
            except Exception as e:
                st.error(f"Could not index the PDF: {e}")

    st.subheader("My conversations")
    for tid, title in list_threads():
        label = ("▶ " if tid == thread_id else "") + title
        st.button(label, key=f"thread-{tid}", on_click=open_chat, args=(tid,), use_container_width=True)


# -------------------
# Chat history
# -------------------
for msg in get_messages(thread_id):
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(msg.content)
    elif isinstance(msg, AIMessage) and msg.content:
        with st.chat_message("assistant"):
            st.markdown(msg.content)


# -------------------
# Streaming helper
# -------------------
def run_graph(graph_input):
    """Stream the assistant's reply and show which tools run."""
    with st.chat_message("assistant"):
        status = {"box": None}

        def token_stream():
            for chunk, metadata in chatbot.stream(graph_input, config=config, stream_mode="messages"):
                if isinstance(chunk, ToolMessage):
                    if status["box"] is None:
                        status["box"] = st.status(f"🔧 Using `{chunk.name}`...", expanded=False)
                    else:
                        status["box"].update(label=f"🔧 Using `{chunk.name}`...")
                elif (
                    isinstance(chunk, AIMessageChunk)
                    and chunk.content
                    and metadata.get("langgraph_node") == "chat_node"
                ):
                    yield chunk.content

        st.write_stream(token_stream())
        if status["box"] is not None:
            status["box"].update(label="✅ Tool finished", state="complete")


# -------------------
# Human-in-the-loop approval
# -------------------
pending = get_pending_interrupt(thread_id)
if pending:
    st.warning(f"**Approval needed:** {pending}")
    col1, col2 = st.columns(2)
    if col1.button("✅ Approve", use_container_width=True):
        run_graph(Command(resume="yes"))
        st.rerun()
    if col2.button("❌ Reject", use_container_width=True):
        run_graph(Command(resume="no"))
        st.rerun()


# -------------------
# Chat input
# -------------------
user_input = st.chat_input("Ask me anything...", disabled=bool(pending))
if user_input:
    if not get_messages(thread_id):
        save_thread_title(thread_id, user_input)
    with st.chat_message("user"):
        st.markdown(user_input)
    try:
        run_graph({"messages": [HumanMessage(content=user_input)]})
    except Exception as e:
        st.error(f"Something went wrong: {e}")
    st.rerun()
