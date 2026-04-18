"""
app.py
Streamlit UI for the Competitive Exam Coach agent.
Run with: streamlit run app.py
"""

import streamlit as st
import uuid
from graph import build_graph

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Exam Coach AI",
    page_icon="📚",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Cache: initialise expensive resources only once
# ---------------------------------------------------------------------------
@st.cache_resource
def load_agent():
    """Build the LangGraph app, ChromaDB collection, and embedder once."""
    app, collection, embedder = build_graph()
    return app


agent = load_agent()


# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "graph_state" not in st.session_state:
    st.session_state.graph_state = {
        "question": "",
        "messages": [],
        "route": "",
        "retrieved": "",
        "sources": [],
        "tool_result": "",
        "answer": "",
        "faithfulness": 0.0,
        "eval_retries": 0,
        "user_name": "",
        "exam_focus": "",
    }


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("📚 Exam Coach AI")
    st.markdown(
        "An agentic AI coach for **GATE**, **UPSC**, and **GRE** preparation. "
        "Ask about syllabus, strategy, concepts, study tips, and more."
    )

    st.divider()

    st.markdown("**Topics covered:**")
    topics = [
        "GATE overview & CS syllabus",
        "GATE study strategy",
        "UPSC exam structure",
        "UPSC Prelims GS Paper I",
        "UPSC Mains & optional strategy",
        "GRE overview",
        "GRE Verbal preparation",
        "GRE Quant preparation",
        "GRE Analytical Writing",
        "Study habits & spaced repetition",
        "Exam day tips & stress management",
    ]
    for t in topics:
        st.markdown(f"• {t}")

    st.divider()

    if st.button("🔄 New Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.graph_state = {
            "question": "",
            "messages": [],
            "route": "",
            "retrieved": "",
            "sources": [],
            "tool_result": "",
            "answer": "",
            "faithfulness": 0.0,
            "eval_retries": 0,
            "user_name": "",
            "exam_focus": "",
        }
        st.rerun()

    # Show current session info
    st.divider()
    st.caption(f"Session ID: `{st.session_state.thread_id[:8]}...`")
    user_name = st.session_state.graph_state.get("user_name", "")
    exam_focus = st.session_state.graph_state.get("exam_focus", "")
    if user_name:
        st.caption(f"Student: **{user_name}**")
    if exam_focus:
        st.caption(f"Exam focus: **{exam_focus}**")


# ---------------------------------------------------------------------------
# Main chat interface
# ---------------------------------------------------------------------------
st.title("🎓 Competitive Exam Coach")
st.markdown(
    "Ask me anything about **GATE**, **UPSC**, or **GRE** — "
    "syllabus, strategy, study plans, exam day tips, and more."
)

# Starter prompts
if not st.session_state.messages:
    st.markdown("**Try asking:**")
    cols = st.columns(3)
    starters = [
        "How should I prepare for GATE CS in 6 months?",
        "What are the stages of UPSC Civil Services?",
        "How do I score 160+ in GRE Verbal?",
        "What study habits work for competitive exams?",
        "Explain UPSC Prelims negative marking rules.",
        "What is today's date?",
    ]
    for i, col in enumerate(cols):
        with col:
            if st.button(starters[i], key=f"starter_{i}", use_container_width=True):
                st.session_state._pending_question = starters[i]

# Display message history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📖 Sources used", expanded=False):
                for src in msg["sources"]:
                    st.markdown(f"• {src}")
        if msg.get("faithfulness") is not None and msg["role"] == "assistant":
            score = msg["faithfulness"]
            color = "green" if score >= 0.7 else "orange"
            st.caption(
                f"Faithfulness score: :{color}[{score:.2f}] | "
                f"Route: `{msg.get('route', '-')}`"
            )

# ---------------------------------------------------------------------------
# Handle input
# ---------------------------------------------------------------------------
question = st.chat_input("Ask your exam question here...")

# Handle starter button press
if hasattr(st.session_state, "_pending_question"):
    question = st.session_state._pending_question
    del st.session_state._pending_question

if question:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Invoke agent
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            current_state = st.session_state.graph_state.copy()
            current_state["question"] = question

            result = agent.invoke(current_state, config=config)

            # Update persisted graph state (carries memory across turns)
            st.session_state.graph_state = result

            answer = result.get("answer", "I was unable to generate a response. Please try again.")
            sources = result.get("sources", [])
            faithfulness = result.get("faithfulness", None)
            route = result.get("route", "-")

        st.markdown(answer)

        if sources:
            with st.expander("📖 Sources used", expanded=False):
                for src in sources:
                    st.markdown(f"• {src}")

        if faithfulness is not None:
            score = faithfulness
            color = "green" if score >= 0.7 else "orange"
            st.caption(
                f"Faithfulness score: :{color}[{score:.2f}] | Route: `{route}`"
            )

    # Save to display history
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
        "faithfulness": faithfulness,
        "route": route,
    })