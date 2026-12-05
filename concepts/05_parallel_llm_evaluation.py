"""Concept 5: parallel LLM calls with structured output + a reducer.

Three "reviewers" score a cover letter in parallel (clarity, relevance, tone).
Each returns a Pydantic object; scores are merged into a list with operator.add.
"""
import operator
from typing import Annotated, TypedDict

from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field

from common import get_llm

llm = get_llm(temperature=0)


class Evaluation(BaseModel):
    feedback: str = Field(description="Two-sentence feedback")
    score: int = Field(description="Score out of 10", ge=0, le=10)


evaluator = llm.with_structured_output(Evaluation)


class LetterState(TypedDict):
    letter: str
    clarity_feedback: str
    relevance_feedback: str
    tone_feedback: str
    scores: Annotated[list[int], operator.add]  # reducer: lists are concatenated
    overall_feedback: str
    average_score: float


def _evaluate(aspect: str, letter: str) -> Evaluation:
    return evaluator.invoke(
        f"Evaluate the {aspect} of this cover letter and give a score out of 10.\n\n{letter}"
    )


def evaluate_clarity(state: LetterState):
    out = _evaluate("clarity", state["letter"])
    return {"clarity_feedback": out.feedback, "scores": [out.score]}


def evaluate_relevance(state: LetterState):
    out = _evaluate("relevance to a junior Python developer role", state["letter"])
    return {"relevance_feedback": out.feedback, "scores": [out.score]}


def evaluate_tone(state: LetterState):
    out = _evaluate("professional tone", state["letter"])
    return {"tone_feedback": out.feedback, "scores": [out.score]}


def final_evaluation(state: LetterState):
    prompt = (
        "Summarize this feedback into one short paragraph:\n"
        f"Clarity: {state['clarity_feedback']}\n"
        f"Relevance: {state['relevance_feedback']}\n"
        f"Tone: {state['tone_feedback']}"
    )
    return {
        "overall_feedback": llm.invoke(prompt).content,
        "average_score": round(sum(state["scores"]) / len(state["scores"]), 2),
    }


graph = StateGraph(LetterState)
for name, fn in [
    ("evaluate_clarity", evaluate_clarity),
    ("evaluate_relevance", evaluate_relevance),
    ("evaluate_tone", evaluate_tone),
]:
    graph.add_node(name, fn)
    graph.add_edge(START, name)
    graph.add_edge(name, "final_evaluation")
graph.add_node("final_evaluation", final_evaluation)
graph.add_edge("final_evaluation", END)

workflow = graph.compile()

LETTER = """Dear Hiring Manager,
I am a final-year computer science student applying for the Junior Python Developer role.
I have built REST APIs with FastAPI, automated reports with pandas, and recently made a
chatbot using LangGraph. I enjoy writing clean, tested code and learning from code reviews.
I would love to bring this energy to your team.
Regards, A Student"""

if __name__ == "__main__":
    result = workflow.invoke({"letter": LETTER})
    print("Scores:", result["scores"], "-> average", result["average_score"])
    print("\nOverall feedback:\n", result["overall_feedback"])
