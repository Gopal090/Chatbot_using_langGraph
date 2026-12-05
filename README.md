# Chatbot using LangGraph

A chatbot built with LangGraph and Groq, plus small scripts that explain the LangGraph concepts used along the way.

## Features

- Streamlit chat UI with streaming replies
- Multiple conversations saved in SQLite (they survive restarts)
- Tools: web search, calculator, stock price
- Chat with your own PDF (RAG with FAISS)
- Human approval before a (simulated) stock order is placed

## Project structure

```
chatbot/     main app (backend.py = graph, app.py = Streamlit UI, cli.py = terminal version)
concepts/    one script per LangGraph concept (01 to 15)
data/        sample notes used by the RAG demo
```

Concept scripts: sequential workflow, LLM workflow, prompt chaining, parallel workflow,
parallel LLM evaluation, conditional workflow, review-reply routing, iterative loop,
basic chatbot, persistence, tools, MCP, RAG, human-in-the-loop, subgraphs.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (source .venv/bin/activate on Mac/Linux)
pip install -r requirements.txt
```

Create a `.env` file (see `.env.example`):

```
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
```

## Run

```bash
streamlit run chatbot/app.py      # web app
python chatbot/cli.py             # terminal chatbot
python concepts/01_sequential_workflow.py   # any concept script
```
