"""Concept 10: persistence with checkpointers.

Shows: separate threads, get_state, get_state_history, time travel (re-running from
an old checkpoint), update_state (editing the past), and fault-tolerant resume.
"""
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END

from common import get_llm

llm = get_llm(temperature=0.9)


# ---------------- Part A: threads, history, time travel ----------------
class QuoteState(TypedDict):
    topic: str
    quote: str
    meaning: str


def write_quote(state: QuoteState):
    return {"quote": llm.invoke(f"Write one original one-line motivational quote about {state['topic']}. Only the quote.").content}


def explain_quote(state: QuoteState):
    return {"meaning": llm.invoke(f"Explain this quote in one sentence: {state['quote']}").content}


builder = StateGraph(QuoteState)
builder.add_node("write_quote", write_quote)
builder.add_node("explain_quote", explain_quote)
builder.add_edge(START, "write_quote")
builder.add_edge("write_quote", "explain_quote")
builder.add_edge("explain_quote", END)
workflow = builder.compile(checkpointer=InMemorySaver())


def part_a():
    config1 = {"configurable": {"thread_id": "1"}}
    config2 = {"configurable": {"thread_id": "2"}}
    workflow.invoke({"topic": "exams"}, config=config1)
    workflow.invoke({"topic": "coding"}, config=config2)

    print("Thread 1 state:", workflow.get_state(config1).values)
    print("Thread 2 state:", workflow.get_state(config2).values)

    history = list(workflow.get_state_history(config1))  # newest first
    print(f"\nThread 1 has {len(history)} checkpoints:")
    for snap in history:
        print("  next =", snap.next, "| keys =", list(snap.values.keys()))

    # Time travel: the checkpoint right before 'write_quote' ran
    before_write = next(s for s in history if s.next == ("write_quote",))
    print("\nTime travel -> replaying from checkpoint", before_write.config["configurable"]["checkpoint_id"])
    replay = workflow.invoke(None, before_write.config)
    print("Replayed quote:", replay["quote"])

    # Update state: change the topic in the past, then resume from the forked checkpoint
    forked_config = workflow.update_state(before_write.config, {"topic": "friendship"})
    forked = workflow.invoke(None, forked_config)
    print("\nAfter update_state(topic='friendship'):", forked["quote"])


# ---------------- Part B: fault tolerance ----------------
class JobState(TypedDict):
    step1: str
    step2: str
    step3: str


CRASH = {"enabled": True}


def step_1(state: JobState):
    print("  step 1 done")
    return {"step1": "done"}


def step_2(state: JobState):
    if CRASH["enabled"]:
        print("  step 2 crashed!")
        raise RuntimeError("Simulated crash in step 2")
    print("  step 2 done")
    return {"step2": "done"}


def step_3(state: JobState):
    print("  step 3 done")
    return {"step3": "done"}


job_builder = StateGraph(JobState)
job_builder.add_node("step_1", step_1)
job_builder.add_node("step_2", step_2)
job_builder.add_node("step_3", step_3)
job_builder.add_edge(START, "step_1")
job_builder.add_edge("step_1", "step_2")
job_builder.add_edge("step_2", "step_3")
job_builder.add_edge("step_3", END)
job = job_builder.compile(checkpointer=InMemorySaver())


def part_b():
    config = {"configurable": {"thread_id": "job-1"}}
    print("\nRunning job (will crash):")
    try:
        job.invoke({}, config=config)
    except RuntimeError as e:
        print("  caught:", e)
    print("Saved progress:", job.get_state(config).values, "| next:", job.get_state(config).next)

    CRASH["enabled"] = False
    print("Resuming - step 1 is NOT re-run:")
    print("Final state:", job.invoke(None, config=config))


if __name__ == "__main__":
    part_a()
    part_b()
