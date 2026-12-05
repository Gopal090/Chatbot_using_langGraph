"""Concept 12: using tools from an MCP server inside a LangGraph chatbot.

MultiServerMCPClient launches mcp_math_server.py over stdio and converts its tools
into LangChain tools. MCP tools are async, so the graph runs with ainvoke.
"""
import asyncio
import sys
from pathlib import Path
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from common import get_llm

llm = get_llm(temperature=0)

client = MultiServerMCPClient(
    {
        "math": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(Path(__file__).with_name("mcp_math_server.py"))],
        }
        # Remote servers work the same way, e.g.
        # "notes": {"transport": "streamable_http", "url": "https://example.com/mcp"}
    }
)


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


async def build_graph():
    tools = await client.get_tools()
    print("Loaded MCP tools:", [t.name for t in tools])
    llm_with_tools = llm.bind_tools(tools)

    async def chat_node(state: ChatState):
        return {"messages": [await llm_with_tools.ainvoke(state["messages"])]}

    graph = StateGraph(ChatState)
    graph.add_node("chat_node", chat_node)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "chat_node")
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")
    return graph.compile()


async def main():
    chatbot = await build_graph()
    question = "Use the tools to compute (12 + 8) multiplied by 3, then raise 2 to the power of 10."
    result = await chatbot.ainvoke({"messages": [HumanMessage(content=question)]})
    print("Q:", question)
    print("A:", result["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())
