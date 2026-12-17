"""Multi-Agent Customer Support - CrewAI + Streamlit.

Three agents run sequentially:
  1. Assistant            - answers the query from its own knowledge
  2. Web Search Assistant - searches the web (Serper) and answers from the results
  3. Entry Agent          - writes query + both answers to answers.txt and returns both answers

Run:  streamlit run app.py
Keys: OPENAI_API_KEY and SERPER_API_KEY are read from the environment (or a local .env file).
"""

import os
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from crewai import LLM, Agent, Crew, Process, Task
from crewai.tools import tool
from crewai_tools import SerperDevTool

# Pick up a local .env next to this file if present; real environment variables still win.
load_dotenv(Path(__file__).parent / ".env")
# No CrewAI cloud-trace prompt: it blocks each run waiting for console input.
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

ANSWERS_FILE = Path(__file__).parent / "answers.txt"
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
REQUIRED_KEYS = ("OPENAI_API_KEY", "SERPER_API_KEY")


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
@tool("Save support entry")
def save_support_entry(query: str, assistant_answer: str, web_search_answer: str) -> str:
    """Append the user's query, the Assistant answer and the Web Search answer
    to the answers.txt log file. Pass each value as the full, unmodified text."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def clean(text: str) -> str:
        # LLMs often pass newlines as literal "\n" in tool arguments.
        return text.replace("\\r\\n", "\n").replace("\\n", "\n").replace('\\"', '"').strip()

    query, assistant_answer, web_search_answer = map(clean, (query, assistant_answer, web_search_answer))
    entry = (
        f"{'=' * 70}\n"
        f"Timestamp: {timestamp}\n"
        f"Query: {query.strip()}\n\n"
        f"--- Answer 1 (Assistant) ---\n{assistant_answer.strip()}\n\n"
        f"--- Answer 2 (Web Search Assistant) ---\n{web_search_answer.strip()}\n\n"
    )
    with ANSWERS_FILE.open("a", encoding="utf-8") as f:
        f.write(entry)
    return f"Saved entry to {ANSWERS_FILE.name} at {timestamp}"


class SupportResponse(BaseModel):
    """Structured output the Entry Agent hands back to the UI."""

    assistant_answer: str = Field(description="Answer 1, from the Assistant")
    web_search_answer: str = Field(description="Answer 2, from the Web Search Assistant")
    saved_to: str = Field(description="Name of the file the entry was saved to")


# ---------------------------------------------------------------------------
# Crew
# ---------------------------------------------------------------------------
def build_crew(task_callback=None) -> Crew:
    llm = LLM(model=MODEL, temperature=0.3)

    assistant = Agent(
        role="Assistant",
        goal="Answer customer support queries clearly and accurately from your own knowledge.",
        backstory=(
            "You are a friendly, experienced customer support agent. You give concise, "
            "step-by-step help and say so when something depends on the specific product."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )

    web_search_assistant = Agent(
        role="Web Search Assistant",
        goal="Search the web for the customer's query and answer using what the results say.",
        backstory=(
            "You are a research-focused support agent. You always search the web first, "
            "base your answer on the results, and cite the sources you used."
        ),
        tools=[SerperDevTool(n_results=5)],
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )

    entry_agent = Agent(
        role="Entry Agent",
        goal="Record every support interaction in a text file and return both answers to the user.",
        backstory=(
            "You are a meticulous record keeper. You copy text exactly, never summarise "
            "or rewrite it, and always confirm the record was saved."
        ),
        tools=[save_support_entry],
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )

    assistant_task = Task(
        description=(
            "Answer this customer query directly from your own knowledge:\n\n"
            "Query: {query}\n\n"
            "Do not use any tools. Keep it practical and well structured."
        ),
        expected_output="A clear, helpful answer to the query in a few short paragraphs or steps.",
        agent=assistant,
    )

    web_search_task = Task(
        description=(
            "Search the web for this customer query and answer it using the search results:\n\n"
            "Query: {query}\n\n"
            "Base the answer only on what you found, and list the source URLs at the end."
        ),
        expected_output="An answer grounded in web search results, followed by a 'Sources:' list of URLs.",
        agent=web_search_assistant,
        context=[],  # independent second opinion: don't see (and copy) the Assistant's answer
    )

    entry_task = Task(
        description=(
            "You have the original query and the two answers produced by the previous agents "
            "(the Assistant's answer and the Web Search Assistant's answer) in your context.\n\n"
            "Query: {query}\n\n"
            "1. Call the 'Save support entry' tool ONCE with the query, the Assistant's answer "
            "and the Web Search Assistant's answer, each copied exactly and in full.\n"
            "2. Return both answers, unchanged, plus the file name they were saved to."
        ),
        expected_output="Both answers exactly as produced, and the name of the file they were saved to.",
        agent=entry_agent,
        context=[assistant_task, web_search_task],
        output_pydantic=SupportResponse,
    )

    return Crew(
        agents=[assistant, web_search_assistant, entry_agent],
        tasks=[assistant_task, web_search_task, entry_task],
        process=Process.sequential,
        task_callback=task_callback,
        tracing=False,
        verbose=False,
    )


def run_crew(query: str, on_task_done=None) -> dict:
    crew = build_crew(task_callback=on_task_done)
    result = crew.kickoff(inputs={"query": query})

    # Answers as the first two agents produced them (exact text).
    outputs = result.tasks_output
    answers = {
        "assistant_answer": outputs[0].raw,
        "web_search_answer": outputs[1].raw,
        "saved_to": ANSWERS_FILE.name,
    }
    # Prefer the Entry Agent's structured hand-off when it is available.
    if isinstance(result.pydantic, SupportResponse):
        answers["saved_to"] = result.pydantic.saved_to or answers["saved_to"]
    return answers


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Multi-Agent Customer Support", page_icon="🎧", layout="wide")
st.title("🎧 Multi-Agent Customer Support")
st.caption("CrewAI sequential crew: Assistant → Web Search Assistant → Entry Agent")

with st.sidebar:
    st.subheader("Configuration")
    missing = [k for k in REQUIRED_KEYS if not os.getenv(k)]
    for key in REQUIRED_KEYS:
        st.write(f"{'✅' if key not in missing else '❌'} `{key}`")
    st.write(f"Model: `{MODEL}`")
    st.write(f"Log file: `{ANSWERS_FILE.name}`")
    if ANSWERS_FILE.exists():
        st.download_button(
            "Download answers.txt",
            ANSWERS_FILE.read_text(encoding="utf-8"),
            file_name=ANSWERS_FILE.name,
        )

with st.form("query_form"):
    query = st.text_area(
        "Your query or task",
        placeholder="e.g. How do I reset my password?",
        height=100,
    )
    submitted = st.form_submit_button("Ask the crew", type="primary")

if submitted:
    if missing:
        st.error(f"Set these environment variables first: {', '.join(missing)}")
    elif not query.strip():
        st.warning("Please enter a query.")
    else:
        step_labels = [
            "Assistant answered from its own knowledge",
            "Web Search Assistant searched the web and answered",
            f"Entry Agent saved everything to {ANSWERS_FILE.name}",
        ]
        with st.status("The crew is working…", expanded=True) as status:
            st.write("🤖 Assistant is answering…")
            done = {"n": 0}

            def on_task_done(_output):
                i = done["n"]
                done["n"] += 1
                try:
                    st.write(f"✅ {step_labels[i]}")
                    if i + 1 < len(step_labels):
                        nxt = ["", "🔎 Web Search Assistant is searching…", "📝 Entry Agent is saving…"][i + 1]
                        st.write(nxt)
                except Exception:
                    pass  # UI updates are best-effort; never break the crew

            try:
                st.session_state["result"] = run_crew(query.strip(), on_task_done)
                st.session_state["query"] = query.strip()
                status.update(label="Done!", state="complete", expanded=False)
            except Exception as e:
                status.update(label="Something went wrong", state="error")
                st.exception(e)

if "result" in st.session_state:
    res = st.session_state["result"]
    st.markdown(f"**Query:** {st.session_state['query']}")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🤖 Assistant answer")
        st.markdown(res["assistant_answer"])
    with col2:
        st.subheader("🔎 Web Search answer")
        st.markdown(res["web_search_answer"])
    st.success(f"Query and both answers saved to `{res['saved_to']}`")
