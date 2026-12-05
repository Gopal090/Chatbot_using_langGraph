"""Terminal version of the chatbot (same graph and database as the Streamlit app).

Usage:
    python chatbot/cli.py               # new conversation
    python chatbot/cli.py <thread_id>   # continue a saved conversation
"""
import sys
import uuid

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from backend import chatbot, get_messages, make_config, save_thread_title

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main():
    thread_id = sys.argv[1] if len(sys.argv) > 1 else str(uuid.uuid4())
    config = make_config(thread_id)
    print(f"Thread: {thread_id}\nType 'exit' to quit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except EOFError:
            break
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue
        if not get_messages(thread_id):
            save_thread_title(thread_id, user_input)

        result = chatbot.invoke({"messages": [HumanMessage(content=user_input)]}, config=config)

        while result.get("__interrupt__"):
            print(f"[APPROVAL NEEDED] {result['__interrupt__'][0].value} (yes/no)")
            try:
                decision = input("Your decision: ").strip()
            except EOFError:
                decision = "no"
            result = chatbot.invoke(Command(resume=decision), config=config)

        print("Bot:", result["messages"][-1].content, "\n")


if __name__ == "__main__":
    main()
