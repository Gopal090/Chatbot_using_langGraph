"""Concept 2: the simplest LLM workflow - one node that answers a question."""
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from common import get_llm

llm = get_llm()


class QAState(TypedDict):
    question: str
    answer: str


def answer_question(state: QAState):
    prompt = f"Answer the following question in 3-4 sentences.\nQuestion: {state['question']}"
    return {"answer": llm.invoke(prompt).content}


graph = StateGraph(QAState)
graph.add_node("answer_question", answer_question)
graph.add_edge(START, "answer_question")
graph.add_edge("answer_question", END)

workflow = graph.compile()

if __name__ == "__main__":
    result = workflow.invoke({"question": "Why is the sky blue?"})
    print(result["answer"])
