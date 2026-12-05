"""Concept 15: subgraphs.

A) Shared state  - the subgraph uses the same state keys as the parent, so the compiled
                   subgraph is added directly as a node.
B) Different state - the subgraph has its own schema, so a parent node calls it and maps
                   the inputs/outputs.
"""
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from common import get_llm

llm = get_llm(temperature=0.3)


# ---------------- Subgraph A: shared state (summarize -> make title) ----------------
class ArticleState(TypedDict):
    text: str
    summary: str
    title: str
    hindi_summary: str


def summarize(state: ArticleState):
    return {"summary": llm.invoke(f"Summarize in 2 sentences:\n{state['text']}").content}


def make_title(state: ArticleState):
    return {"title": llm.invoke(f"Give a catchy 5-word title for: {state['summary']}. Only the title.").content}


sub_a = StateGraph(ArticleState)
sub_a.add_node("summarize", summarize)
sub_a.add_node("make_title", make_title)
sub_a.add_edge(START, "summarize")
sub_a.add_edge("summarize", "make_title")
sub_a.add_edge("make_title", END)
summary_subgraph = sub_a.compile()


# ---------------- Subgraph B: different state (translator) ----------------
class TranslateState(TypedDict):
    source_text: str
    target_language: str
    translated_text: str


def translate(state: TranslateState):
    prompt = (
        f"Translate to {state['target_language']}. Return only the translation.\n"
        f"{state['source_text']}"
    )
    return {"translated_text": llm.invoke(prompt).content}


sub_b = StateGraph(TranslateState)
sub_b.add_node("translate", translate)
sub_b.add_edge(START, "translate")
sub_b.add_edge("translate", END)
translator_subgraph = sub_b.compile()


def translate_summary(state: ArticleState):
    # map parent state -> subgraph state, then subgraph output -> parent state
    out = translator_subgraph.invoke({"source_text": state["summary"], "target_language": "Hindi"})
    return {"hindi_summary": out["translated_text"]}


# ---------------- Parent graph ----------------
parent = StateGraph(ArticleState)
parent.add_node("summary_subgraph", summary_subgraph)  # A: added directly
parent.add_node("translate_summary", translate_summary)  # B: called inside a node
parent.add_edge(START, "summary_subgraph")
parent.add_edge("summary_subgraph", "translate_summary")
parent.add_edge("translate_summary", END)
workflow = parent.compile()

TEXT = """LangGraph is a library for building stateful, multi-step applications with LLMs.
Applications are modelled as graphs where nodes are functions and edges decide what runs
next. It supports loops, branching, persistence, streaming and human-in-the-loop pauses,
which makes it a good fit for chatbots and agents."""

if __name__ == "__main__":
    out = workflow.invoke({"text": TEXT})
    print("TITLE:", out["title"])
    print("SUMMARY:", out["summary"])
    print("HINDI:", out["hindi_summary"])
