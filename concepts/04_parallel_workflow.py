"""Concept 4: a parallel (non-LLM) workflow.

Three independent statistics on a student's marks run in parallel, then a summary node joins them.
Each parallel node returns ONLY the keys it updates, so there are no write conflicts.
"""
from typing import TypedDict

from langgraph.graph import StateGraph, START, END


class MarksState(TypedDict):
    marks: list[int]
    average: float
    highest: int
    pass_percentage: float
    summary: str


def calc_average(state: MarksState):
    return {"average": round(sum(state["marks"]) / len(state["marks"]), 2)}


def calc_highest(state: MarksState):
    return {"highest": max(state["marks"])}


def calc_pass_percentage(state: MarksState):
    passed = sum(1 for m in state["marks"] if m >= 40)
    return {"pass_percentage": round(passed / len(state["marks"]) * 100, 2)}


def summarize(state: MarksState):
    summary = (
        f"Average: {state['average']} | Highest: {state['highest']} | "
        f"Passed: {state['pass_percentage']}% of subjects"
    )
    return {"summary": summary}


graph = StateGraph(MarksState)
graph.add_node("calc_average", calc_average)
graph.add_node("calc_highest", calc_highest)
graph.add_node("calc_pass_percentage", calc_pass_percentage)
graph.add_node("summarize", summarize)

# fan-out
graph.add_edge(START, "calc_average")
graph.add_edge(START, "calc_highest")
graph.add_edge(START, "calc_pass_percentage")
# fan-in
graph.add_edge("calc_average", "summarize")
graph.add_edge("calc_highest", "summarize")
graph.add_edge("calc_pass_percentage", "summarize")
graph.add_edge("summarize", END)

workflow = graph.compile()

if __name__ == "__main__":
    result = workflow.invoke({"marks": [78, 35, 91, 66, 52]})
    print(result["summary"])
