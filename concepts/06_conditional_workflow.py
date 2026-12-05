"""Concept 6: a conditional (non-LLM) workflow.

Solves a quadratic equation ax^2 + bx + c = 0 and branches on the discriminant.
"""
import math
from typing import Literal, TypedDict

from langgraph.graph import StateGraph, START, END


class QuadState(TypedDict):
    a: float
    b: float
    c: float
    equation: str
    discriminant: float
    result: str


def show_equation(state: QuadState):
    return {"equation": f"{state['a']}x^2 + {state['b']}x + {state['c']} = 0"}


def calc_discriminant(state: QuadState):
    return {"discriminant": state["b"] ** 2 - 4 * state["a"] * state["c"]}


def real_roots(state: QuadState):
    d = math.sqrt(state["discriminant"])
    r1 = (-state["b"] + d) / (2 * state["a"])
    r2 = (-state["b"] - d) / (2 * state["a"])
    return {"result": f"Two real roots: {r1:.3f} and {r2:.3f}"}


def repeated_root(state: QuadState):
    return {"result": f"One repeated root: {-state['b'] / (2 * state['a']):.3f}"}


def no_real_roots(state: QuadState):
    return {"result": "No real roots (discriminant < 0)"}


def check_condition(state: QuadState) -> Literal["real_roots", "repeated_root", "no_real_roots"]:
    if state["discriminant"] > 0:
        return "real_roots"
    if state["discriminant"] == 0:
        return "repeated_root"
    return "no_real_roots"


graph = StateGraph(QuadState)
graph.add_node("show_equation", show_equation)
graph.add_node("calc_discriminant", calc_discriminant)
graph.add_node("real_roots", real_roots)
graph.add_node("repeated_root", repeated_root)
graph.add_node("no_real_roots", no_real_roots)

graph.add_edge(START, "show_equation")
graph.add_edge("show_equation", "calc_discriminant")
graph.add_conditional_edges("calc_discriminant", check_condition)
for node in ["real_roots", "repeated_root", "no_real_roots"]:
    graph.add_edge(node, END)

workflow = graph.compile()

if __name__ == "__main__":
    for a, b, c in [(1, -3, 2), (1, 2, 1), (1, 1, 5)]:
        out = workflow.invoke({"a": a, "b": b, "c": c})
        print(out["equation"], "->", out["result"])
