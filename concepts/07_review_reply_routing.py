"""Concept 7: LLM-based routing with structured output.

A product review is classified as positive/negative. Positive -> thank-you reply.
Negative -> diagnose the issue (structured) -> empathetic support reply.
"""
from typing import Literal, TypedDict

from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field

from common import get_llm

llm = get_llm(temperature=0)


class SentimentSchema(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(description="Sentiment of the review")


class DiagnosisSchema(BaseModel):
    issue_type: Literal["delivery", "quality", "billing", "support", "other"]
    tone: Literal["angry", "frustrated", "disappointed", "calm"]
    urgency: Literal["low", "medium", "high"]


sentiment_model = llm.with_structured_output(SentimentSchema)
diagnosis_model = llm.with_structured_output(DiagnosisSchema)


class ReviewState(TypedDict):
    review: str
    sentiment: str
    diagnosis: dict
    reply: str


def find_sentiment(state: ReviewState):
    out = sentiment_model.invoke(f"What is the sentiment of this review?\n{state['review']}")
    return {"sentiment": out.sentiment}


def route(state: ReviewState) -> Literal["positive_reply", "run_diagnosis"]:
    return "positive_reply" if state["sentiment"] == "positive" else "run_diagnosis"


def positive_reply(state: ReviewState):
    prompt = f"Write a short, warm thank-you reply to this review:\n{state['review']}"
    return {"reply": llm.invoke(prompt).content}


def run_diagnosis(state: ReviewState):
    out = diagnosis_model.invoke(f"Diagnose this negative review:\n{state['review']}")
    return {"diagnosis": out.model_dump()}


def negative_reply(state: ReviewState):
    d = state["diagnosis"]
    prompt = (
        f"You are a support agent. The customer has a '{d['issue_type']}' issue, "
        f"sounds '{d['tone']}', urgency '{d['urgency']}'. "
        f"Write a short empathetic reply with a next step.\nReview: {state['review']}"
    )
    return {"reply": llm.invoke(prompt).content}


graph = StateGraph(ReviewState)
graph.add_node("find_sentiment", find_sentiment)
graph.add_node("positive_reply", positive_reply)
graph.add_node("run_diagnosis", run_diagnosis)
graph.add_node("negative_reply", negative_reply)

graph.add_edge(START, "find_sentiment")
graph.add_conditional_edges("find_sentiment", route)
graph.add_edge("positive_reply", END)
graph.add_edge("run_diagnosis", "negative_reply")
graph.add_edge("negative_reply", END)

workflow = graph.compile()

if __name__ == "__main__":
    reviews = [
        "The headphones sound amazing and the battery lasts all week!",
        "My order arrived 10 days late and the box was crushed. Very annoying.",
    ]
    for r in reviews:
        out = workflow.invoke({"review": r})
        print(f"\nREVIEW: {r}\nSENTIMENT: {out['sentiment']}")
        if out.get("diagnosis"):
            print("DIAGNOSIS:", out["diagnosis"])
        print("REPLY:", out["reply"])
