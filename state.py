"""
state.py
Defines the shared state TypedDict for the Exam Coach LangGraph agent.
Every field that any node reads or writes must be declared here.
"""

from typing import TypedDict, List


class ExamCoachState(TypedDict):
    # The user's current question
    question: str

    # Full conversation history as list of dicts: {"role": ..., "content": ...}
    messages: List[dict]

    # Router decision: "retrieve" | "tool" | "memory_only"
    route: str

    # Retrieved context string from ChromaDB (empty string if not used)
    retrieved: str

    # Source topic names for retrieved chunks
    sources: List[str]

    # Result string from tool call (empty string if not used)
    tool_result: str

    # Final answer from the LLM
    answer: str

    # Faithfulness score from eval_node (0.0 - 1.0)
    faithfulness: float

    # Number of eval retries so far
    eval_retries: int

    # User's name (extracted from conversation, if provided)
    user_name: str

    # Exam focus extracted or inferred from conversation
    exam_focus: str