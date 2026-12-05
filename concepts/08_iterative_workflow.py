"""Concept 8: an iterative loop - generate -> evaluate -> optimize -> evaluate ...

Writes a LinkedIn post, has a strict evaluator approve or reject it, and keeps
improving it until approved or max_iterations is reached.
"""
import operator
from typing import Annotated, Literal, TypedDict

from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field

from common import get_llm


class PostEvaluation(BaseModel):
    evaluation: Literal["approved", "needs_improvement"] = Field(description="Final verdict")
    feedback: str = Field(description="Specific, actionable feedback")


generator_llm = get_llm(temperature=0.8)
evaluator_llm = get_llm(temperature=0).with_structured_output(PostEvaluation)


class PostState(TypedDict):
    topic: str
    post: str
    evaluation: str
    feedback: str
    iteration: int
    max_iterations: int
    post_history: Annotated[list[str], operator.add]


def generate_post(state: PostState):
    prompt = (
        f"Write a LinkedIn post (under 120 words) about: {state['topic']}. "
        "Make it engaging, practical, and end with a question."
    )
    post = generator_llm.invoke(prompt).content
    return {"post": post, "post_history": [post]}


def evaluate_post(state: PostState):
    prompt = (
        "You are a strict LinkedIn content critic. Approve ONLY if the post has a strong hook, "
        "one concrete tip, is under 120 words and ends with a question.\n\n"
        f"Post:\n{state['post']}"
    )
    out = evaluator_llm.invoke(prompt)
    return {"evaluation": out.evaluation, "feedback": out.feedback}


def optimize_post(state: PostState):
    prompt = (
        f"Improve this LinkedIn post using the feedback.\nFeedback: {state['feedback']}\n"
        f"Post:\n{state['post']}\nReturn only the improved post."
    )
    post = generator_llm.invoke(prompt).content
    return {"post": post, "iteration": state["iteration"] + 1, "post_history": [post]}


def route_evaluation(state: PostState) -> Literal["approved", "needs_improvement"]:
    if state["evaluation"] == "approved" or state["iteration"] >= state["max_iterations"]:
        return "approved"
    return "needs_improvement"


graph = StateGraph(PostState)
graph.add_node("generate", generate_post)
graph.add_node("evaluate", evaluate_post)
graph.add_node("optimize", optimize_post)

graph.add_edge(START, "generate")
graph.add_edge("generate", "evaluate")
graph.add_conditional_edges("evaluate", route_evaluation, {"approved": END, "needs_improvement": "optimize"})
graph.add_edge("optimize", "evaluate")  # the loop

workflow = graph.compile()

if __name__ == "__main__":
    result = workflow.invoke(
        {"topic": "learning LangGraph as a beginner", "iteration": 1, "max_iterations": 3}
    )
    print(f"Iterations: {result['iteration']} | Final verdict: {result['evaluation']}\n")
    print(result["post"])
