"""Concept 1: a sequential (non-LLM) workflow.

Calculates daily calorie needs: BMR -> TDEE -> goal calories, one node after another.
"""
from typing import TypedDict

from langgraph.graph import StateGraph, START, END


class CalorieState(TypedDict):
    weight_kg: float
    height_cm: float
    age: int
    activity_factor: float
    bmr: float
    tdee: float
    target_for_weight_loss: float


def calculate_bmr(state: CalorieState):
    # Mifflin-St Jeor equation (male)
    bmr = 10 * state["weight_kg"] + 6.25 * state["height_cm"] - 5 * state["age"] + 5
    return {"bmr": round(bmr, 1)}


def calculate_tdee(state: CalorieState):
    return {"tdee": round(state["bmr"] * state["activity_factor"], 1)}


def calculate_target(state: CalorieState):
    return {"target_for_weight_loss": round(state["tdee"] - 500, 1)}


graph = StateGraph(CalorieState)
graph.add_node("calculate_bmr", calculate_bmr)
graph.add_node("calculate_tdee", calculate_tdee)
graph.add_node("calculate_target", calculate_target)

graph.add_edge(START, "calculate_bmr")
graph.add_edge("calculate_bmr", "calculate_tdee")
graph.add_edge("calculate_tdee", "calculate_target")
graph.add_edge("calculate_target", END)

workflow = graph.compile()

if __name__ == "__main__":
    result = workflow.invoke(
        {"weight_kg": 72, "height_cm": 175, "age": 24, "activity_factor": 1.55}
    )
    print(result)
