"""Concept 9: a basic chatbot with memory.

MessagesState + the add_messages reducer keeps the conversation, and an
InMemorySaver checkpointer remembers it across turns for the same thread_id.
"""
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

from common import get_llm

llm = get_llm(temperature=0.5)


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState):
    system = SystemMessage(content="You are a friendly, concise assistant.")
    response = llm.invoke([system, *state["messages"]])
    return {"messages": [response]}


graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=InMemorySaver())

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "basic-chat"}}
    print("Basic chatbot - type 'exit' to quit.")
    while True:
        try:
            user_input = input("You: ").strip()
        except EOFError:
            break
        if user_input.lower() in {"exit", "quit", "bye"}:
            break
        if not user_input:
            continue
        out = chatbot.invoke({"messages": [HumanMessage(content=user_input)]}, config=config)
        print("Bot:", out["messages"][-1].content)
