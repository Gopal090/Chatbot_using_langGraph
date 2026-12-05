"""Concept 3: prompt chaining - the output of one LLM call feeds the next.

topic -> outline -> blog post
"""
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from common import get_llm

llm = get_llm(temperature=0.7)


class BlogState(TypedDict):
    topic: str
    outline: str
    blog: str


def create_outline(state: BlogState):
    prompt = f"Create a short bullet-point outline (max 5 points) for a blog on: {state['topic']}"
    return {"outline": llm.invoke(prompt).content}


def write_blog(state: BlogState):
    prompt = (
        f"Write a ~250 word blog titled '{state['topic']}' following this outline:\n"
        f"{state['outline']}"
    )
    return {"blog": llm.invoke(prompt).content}


graph = StateGraph(BlogState)
graph.add_node("create_outline", create_outline)
graph.add_node("write_blog", write_blog)

graph.add_edge(START, "create_outline")
graph.add_edge("create_outline", "write_blog")
graph.add_edge("write_blog", END)

workflow = graph.compile()

if __name__ == "__main__":
    result = workflow.invoke({"topic": "Why every student should learn Git"})
    print("OUTLINE:\n", result["outline"])
    print("\nBLOG:\n", result["blog"])
