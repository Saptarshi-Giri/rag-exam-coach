"""
nodes.py
All 8 node functions for the Exam Coach LangGraph agent.
Each node is tested in isolation before graph assembly.
"""

import os
from datetime import datetime
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from duckduckgo_search import DDGS

from state import ExamCoachState

load_dotenv()

FAITHFULNESS_THRESHOLD = 0.7
MAX_EVAL_RETRIES = 2
SLIDING_WINDOW = 6  # keep last 6 messages

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.2,
)


# ---------------------------------------------------------------------------
# Node 1: memory_node
# ---------------------------------------------------------------------------
def memory_node(state: ExamCoachState, collection, embedder) -> dict:
    """
    Appends the user question to message history, applies a sliding window,
    and extracts user name or exam focus if mentioned.
    """
    question = state["question"]
    messages = state.get("messages", [])
    user_name = state.get("user_name", "")
    exam_focus = state.get("exam_focus", "")

    # Append current question
    messages.append({"role": "user", "content": question})

    # Sliding window — keep last N messages
    messages = messages[-SLIDING_WINDOW:]

    # Extract user name
    q_lower = question.lower()
    if "my name is" in q_lower:
        parts = q_lower.split("my name is")
        if len(parts) > 1:
            name_candidate = parts[1].strip().split()[0].capitalize()
            user_name = name_candidate

    # Extract exam focus
    for exam in ["gate", "upsc", "gre"]:
        if exam in q_lower:
            exam_focus = exam.upper()

    return {
        "messages": messages,
        "user_name": user_name,
        "exam_focus": exam_focus,
    }


# ---------------------------------------------------------------------------
# Node 2: router_node
# ---------------------------------------------------------------------------
def router_node(state: ExamCoachState) -> dict:
    """
    Uses the LLM to decide the route:
      - retrieve  → question needs knowledge base context
      - tool      → question needs current web data or date/time
      - memory_only → casual greeting or follow-up answered from conversation
    """
    question = state["question"]

    prompt = f"""You are a routing agent for a competitive exam coaching assistant.
Decide how to handle the following user question.

Routes:
- retrieve: The question asks about exam syllabus, strategy, study tips, concepts, negative marking rules, score ranges, or any topic covered in the knowledge base.
- tool: The question requires CURRENT information such as today's date, latest UPSC notification, latest GRE score percentiles, recent news, or live data.
- memory_only: The question is a casual greeting (hi, hello, thank you) or a follow-up that is clearly answerable from the conversation history alone.

Reply with EXACTLY ONE WORD: retrieve, tool, or memory_only.

Question: {question}
Route:"""

    response = llm.invoke(prompt)
    route = response.content.strip().lower()

    # Sanitise
    if route not in ("retrieve", "tool", "memory_only"):
        route = "retrieve"

    return {"route": route}


# ---------------------------------------------------------------------------
# Node 3: retrieval_node
# ---------------------------------------------------------------------------
def retrieval_node(state: ExamCoachState, collection, embedder) -> dict:
    """
    Embeds the question, queries ChromaDB for top-3 relevant chunks,
    and formats them as a context string with [Topic] labels.
    """
    question = state["question"]
    query_vec = embedder.encode([question]).tolist()

    results = collection.query(query_embeddings=query_vec, n_results=3)
    docs = results["documents"][0]
    metas = results["metadatas"][0]

    context_parts = []
    sources = []
    for doc, meta in zip(docs, metas):
        topic = meta.get("topic", "Unknown Topic")
        context_parts.append(f"[{topic}]\n{doc}")
        sources.append(topic)

    retrieved = "\n\n".join(context_parts)
    return {"retrieved": retrieved, "sources": sources}


# ---------------------------------------------------------------------------
# Node 4: skip_retrieval_node
# ---------------------------------------------------------------------------
def skip_retrieval_node(state: ExamCoachState) -> dict:
    """
    For memory_only routes — returns empty context so answer_node
    does not accidentally use a previous turn's retrieved content.
    """
    return {"retrieved": "", "sources": []}


# ---------------------------------------------------------------------------
# Node 5: tool_node
# ---------------------------------------------------------------------------
def tool_node(state: ExamCoachState) -> dict:
    """
    Handles tool calls. Currently supports:
      - Datetime queries
      - Web search via DuckDuckGo (for current notifications, news)
    Tools NEVER raise exceptions — they return error strings instead.
    """
    question = state["question"].lower()

    # Datetime tool
    if any(word in question for word in ["today", "date", "day", "time", "year", "month"]):
        try:
            now = datetime.now()
            result = (
                f"Today is {now.strftime('%A, %B %d, %Y')}. "
                f"Current time: {now.strftime('%I:%M %p')}."
            )
            return {"tool_result": result}
        except Exception as e:
            return {"tool_result": f"Could not fetch date/time: {str(e)}"}

    # Web search tool
    try:
        with DDGS() as ddgs:
            search_results = list(ddgs.text(state["question"], max_results=3))
        if search_results:
            snippets = [
                f"- {r.get('title', '')}: {r.get('body', '')[:200]}"
                for r in search_results
            ]
            result = "Web search results:\n" + "\n".join(snippets)
        else:
            result = "No web search results found for this query."
        return {"tool_result": result}
    except Exception as e:
        return {"tool_result": f"Web search failed: {str(e)}"}


# ---------------------------------------------------------------------------
# Node 6: answer_node
# ---------------------------------------------------------------------------
def answer_node(state: ExamCoachState) -> dict:
    """
    Generates a grounded answer using Groq LLM.
    Uses retrieved context and/or tool_result, with conversation history.
    On eval retry (eval_retries > 0), escalates the grounding instruction.
    """
    question = state["question"]
    retrieved = state.get("retrieved", "")
    tool_result = state.get("tool_result", "")
    messages = state.get("messages", [])
    user_name = state.get("user_name", "")
    exam_focus = state.get("exam_focus", "")
    eval_retries = state.get("eval_retries", 0)

    # Build context block
    context_block = ""
    if retrieved:
        context_block += f"KNOWLEDGE BASE CONTEXT:\n{retrieved}\n\n"
    if tool_result:
        context_block += f"TOOL RESULT:\n{tool_result}\n\n"

    # Grounding strictness escalates on retry
    if eval_retries == 0:
        grounding_rule = (
            "Answer ONLY using the provided context above. "
            "If the answer is not in the context, say: "
            "'I don't have that information in my knowledge base. "
            "Please consult the official exam website or your trainer.'"
        )
    else:
        grounding_rule = (
            "STRICT MODE (retry attempt): Answer STRICTLY and EXCLUSIVELY from "
            "the provided context. Do NOT add any information from your training data. "
            "If uncertain, respond with: 'I cannot answer this reliably from my knowledge base.'"
        )

    # Build history string (last 4 messages excluding current question)
    history_str = ""
    past = [m for m in messages if m["content"] != question][-4:]
    if past:
        history_str = "\n".join(
            f"{m['role'].capitalize()}: {m['content']}" for m in past
        )

    name_greeting = f"The user's name is {user_name}. " if user_name else ""
    exam_str = f"The user is preparing for {exam_focus}. " if exam_focus else ""

    system_prompt = f"""You are an expert competitive exam coach helping students prepare for GATE, UPSC, and GRE.
{name_greeting}{exam_str}

{grounding_rule}

{context_block}
CONVERSATION HISTORY:
{history_str}

Be concise, structured, and encouraging. Use bullet points for lists. Do not fabricate statistics, dates, or exam rules."""

    response = llm.invoke(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]
    )
    answer = response.content.strip()
    return {"answer": answer}


# ---------------------------------------------------------------------------
# Node 7: eval_node
# ---------------------------------------------------------------------------
def eval_node(state: ExamCoachState) -> dict:
    """
    Rates faithfulness of the answer to the retrieved context on a 0.0-1.0 scale.
    Increments eval_retries. Skips scoring if retrieved context is empty.
    """
    answer = state.get("answer", "")
    retrieved = state.get("retrieved", "")
    eval_retries = state.get("eval_retries", 0)

    # Skip faithfulness check for tool/memory-only routes
    if not retrieved:
        return {"faithfulness": 1.0, "eval_retries": eval_retries}

    prompt = f"""You are a faithfulness evaluator. 
Rate how faithfully the answer below is grounded in the provided context.
Score: 0.0 (completely unfaithful) to 1.0 (completely faithful).
Reply with ONLY a decimal number like 0.85.

CONTEXT:
{retrieved}

ANSWER:
{answer}

Faithfulness score:"""

    try:
        response = llm.invoke(prompt)
        score_str = response.content.strip().split()[0]
        score = float(score_str)
        score = max(0.0, min(1.0, score))
    except Exception:
        score = 1.0  # Default to pass on parse error

    print(f"[eval_node] Faithfulness: {score:.2f} | Retries: {eval_retries}")
    return {"faithfulness": score, "eval_retries": eval_retries + 1}


# ---------------------------------------------------------------------------
# Node 8: save_node
# ---------------------------------------------------------------------------
def save_node(state: ExamCoachState) -> dict:
    """
    Appends the assistant's answer to message history and resets tool/retrieved state.
    """
    answer = state.get("answer", "")
    messages = state.get("messages", [])

    messages.append({"role": "assistant", "content": answer})
    messages = messages[-SLIDING_WINDOW:]

    return {
        "messages": messages,
        "tool_result": "",
        "retrieved": "",
        "sources": [],
    }