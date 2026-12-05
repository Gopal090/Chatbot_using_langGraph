"""Concept 11: a tool-calling chatbot.

The LLM decides whether to answer directly or call a tool. ToolNode runs the tool
and tools_condition routes chat_node -> tools -> chat_node until no tool is needed.
"""
from typing import Annotated, TypedDict

import yfinance as yf
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from common import get_llm

llm = get_llm(temperature=0)

search_tool = DuckDuckGoSearchRun(region="us-en")


@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """Perform a basic arithmetic operation on two numbers.
    Supported operations: add, sub, mul, div."""
    ops = {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "mul": lambda a, b: a * b,
        "div": lambda a, b: a / b if b != 0 else None,
    }
    if operation not in ops:
        return {"error": f"Unsupported operation '{operation}'"}
    result = ops[operation](first_num, second_num)
    if result is None:
        return {"error": "Division by zero is not allowed"}
    return {"first_num": first_num, "second_num": second_num, "operation": operation, "result": result}


@tool
def get_stock_price(symbol: str) -> dict:
    """Get the latest stock price for a ticker symbol such as 'AAPL', 'TSLA' or 'INFY.NS'."""
    try:
        info = yf.Ticker(symbol).fast_info
        return {"symbol": symbol.upper(), "price": round(float(info["last_price"]), 2), "currency": info["currency"]}
    except Exception as e:  # network errors, unknown symbols
        return {"error": f"Could not fetch price for {symbol}: {e}"}


tools = [search_tool, calculator, get_stock_price]
llm_with_tools = llm.bind_tools(tools)


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}


graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", ToolNode(tools))
graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)  # -> "tools" or END
graph.add_edge("tools", "chat_node")

chatbot = graph.compile()

if __name__ == "__main__":
    questions = [
        "Hello! What can you do?",
        "What is 1234 multiplied by 56?",
        "What is the current stock price of Microsoft (MSFT)? Then tell me the cost of 10 shares.",
    ]
    for q in questions:
        out = chatbot.invoke({"messages": [HumanMessage(content=q)]})
        used = [m.name for m in out["messages"] if m.type == "tool"]
        print(f"\nQ: {q}\nTools used: {used or 'none'}\nA: {out['messages'][-1].content}")
