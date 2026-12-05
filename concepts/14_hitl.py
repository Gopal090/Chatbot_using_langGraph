"""Concept 14: human-in-the-loop (HITL).

The `place_order` tool calls interrupt(), which pauses the graph and saves its state.
The caller asks a human, then resumes the graph with Command(resume=<decision>).
A checkpointer is required so the paused state can be resumed.
"""
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, interrupt

from common import get_llm

llm = get_llm(temperature=0)


@tool
def check_product_price(product: str) -> dict:
    """Look up the price (in INR) of a product in the demo store catalogue."""
    catalogue = {"laptop": 55000, "headphones": 2500, "keyboard": 1800, "mouse": 700}
    price = catalogue.get(product.lower().rstrip("s"))
    return {"product": product, "price_inr": price} if price else {"error": f"'{product}' not found"}


@tool
def place_order(product: str, quantity: int) -> dict:
    """Place an order for a product from the demo store. Requires human approval."""
    decision = interrupt(f"Approve ordering {quantity} x {product}? (yes/no)")
    if str(decision).strip().lower() in {"yes", "y"}:
        return {"status": "success", "message": f"Order placed for {quantity} x {product}."}
    return {"status": "cancelled", "message": f"Order for {quantity} x {product} was rejected by the human."}


tools = [check_product_price, place_order]
llm_with_tools = llm.bind_tools(tools)


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}


graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", ToolNode(tools))
graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")
chatbot = graph.compile(checkpointer=InMemorySaver())

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "hitl-demo"}}
    print("Store assistant (try: 'order 2 headphones') - type 'exit' to quit.")
    while True:
        try:
            user_input = input("You: ").strip()
        except EOFError:
            break
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue

        result = chatbot.invoke({"messages": [HumanMessage(content=user_input)]}, config=config)

        # The graph may pause several times (e.g. two orders in one message)
        while result.get("__interrupt__"):
            question = result["__interrupt__"][0].value
            print(f"[APPROVAL NEEDED] {question}")
            try:
                decision = input("Your decision: ").strip()
            except EOFError:
                decision = "no"
            result = chatbot.invoke(Command(resume=decision), config=config)

        print("Bot:", result["messages"][-1].content)
