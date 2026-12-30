"""Streamlit demo: the same question answered by plain RAG and by two kinds of agent."""

import html

import streamlit as st

from ragbench.evaluate import build_systems
from ragbench.metrics import exact_match

COLUMNS = {
    "rag_5": ("Plain RAG", "one search, one answer"),
    "agent": ("Free agent", "the model picks every step"),
    "planner": ("Planner", "a plan first, then one lookup per step"),
}

st.set_page_config(page_title="RAG vs Agentic RAG", page_icon="🔎", layout="wide")
st.markdown(
    """<style>
    .block-container {padding: 2.2rem 3rem 1rem}
    h1 {font-size: 2.2rem !important}
    .kind {font-size: 1.25rem; font-weight: 700}
    .how {color: #a79fb8; font-size: .86rem; margin-bottom: 10px}
    .answer {font-size: 1.3rem; font-weight: 700; margin: 4px 0 2px; color: #67e8f9}
    .answer.wrong {color: #fb923c}
    .gold {background: #231e30; border-radius: 14px; padding: 8px 14px; margin-bottom: 4px}
    .cost {color: #a79fb8; font-size: .88rem; margin-bottom: 10px}
    .step {background: #231e30; border-radius: 14px; padding: 8px 13px; margin: 8px 0;
           font-size: .9rem}
    .step b {color: #c084fc; margin-right: 6px}
    .titles {color: #a79fb8; font-size: .78rem; margin-top: 3px}
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the search index and the models...")
def load_systems():
    systems, questions = build_systems()
    systems["rag_5"].retriever.search("warm up", 1)
    return systems, {q.text: q.answers for q in questions}


def titles(system, rows) -> str:
    names = ", ".join(system.passages[i].title for i in rows)
    return f'<div class="titles">read: {html.escape(names)}</div>'


def show(system, result, question: str, right: tuple[str, ...] | None) -> None:
    wrong = right is not None and not exact_match(result.answer, right)
    mark = "" if right is None else "✗ " if wrong else "✓ "
    st.markdown(
        f'<div class="answer {"wrong" if wrong else ""}">{mark}'
        f"{html.escape(result.answer or '(no answer)')}</div>"
        f'<div class="cost">{result.calls} model call{"s" if result.calls > 1 else ""} · '
        f"{result.tokens:,} tokens · "
        f"{result.seconds:.1f} s of model time</div>",
        unsafe_allow_html=True,
    )
    plain = [{"action": "search", "input": question, "found": result.passages}]
    for step in result.trace or plain:
        found = titles(system, step["found"]) if "found" in step else ""
        st.markdown(
            f'<div class="step"><b>{html.escape(step["action"])}</b> '
            f"{html.escape(step['input'])}{found}</div>",
            unsafe_allow_html=True,
        )


systems, answers = load_systems()
st.title("RAG vs Agentic RAG")
st.caption("21,100 Wikipedia passages, one local 4B model. Same question, three strategies.")
question = st.text_input("Question", placeholder="Ask something that needs more than one lookup")

if question.strip():
    right = answers.get(question.strip())
    if right:
        st.markdown(
            '<div class="gold">Right answer in the benchmark: '
            f"<b>{html.escape(right[0])}</b></div>",
            unsafe_allow_html=True,
        )
    for column, (name, (title, how)) in zip(st.columns(3), COLUMNS.items(), strict=True):
        with column:
            st.markdown(
                f'<div class="kind">{title}</div><div class="how">{how}</div>',
                unsafe_allow_html=True,
            )
            with st.spinner("Working..."):
                result = systems[name].answer(question)
            show(systems[name], result, question, right)
    st.markdown('<span class="done"></span>', unsafe_allow_html=True)
