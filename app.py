"""Multi-Agent Customer Support - CrewAI + Streamlit.

Three agents run sequentially:
  1. Assistant            - answers the query from its own knowledge
  2. Web Search Assistant - searches the web (Serper) and answers from the results
  3. Entry Agent          - writes query + both answers to answers.txt and returns both answers

Run:  streamlit run app.py
Keys: OPENAI_API_KEY and SERPER_API_KEY are read from the environment (or a local .env file).
"""

import logging
import os
import traceback
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from pydantic import BaseModel, Field, PrivateAttr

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
MAX_QUERY_CHARS = 2000
LLM_TIMEOUT_SECONDS = 60
LLM_MAX_RETRIES = 2  # retries transient OpenAI errors (timeouts, 5xx, rate limits)
AGENT_NAMES = ["Assistant", "Web Search Assistant", "Entry Agent"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("support_crew")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class CrewRunError(Exception):
    """A failure with a message that is safe and useful to show the user."""


def friendly_error(exc: BaseException) -> str:
    """Turn an exception (and anything it wraps) into a plain-language message."""
    chain, seen = [], set()
    e = exc
    while e is not None and id(e) not in seen:  # walk __cause__ / __context__
        seen.add(id(e))
        chain.append(e)
        e = e.__cause__ or e.__context__
    names = " ".join(type(x).__name__ for x in chain).lower()
    text = " ".join(str(x) for x in chain).lower()

    if isinstance(exc, CrewRunError):
        return str(exc)
    if "authentication" in names or "401" in text or "invalid api key" in text or "incorrect api key" in text:
        return "OpenAI rejected the API key. Check OPENAI_API_KEY in your environment or .env file."
    if "insufficient_quota" in text or "quota" in text:
        return "Your OpenAI account is out of credit or quota. Check billing at platform.openai.com."
    if "ratelimit" in names or "429" in text or "rate limit" in text:
        return "OpenAI is rate-limiting requests. Wait a minute and try again."
    if "notfound" in names or "model_not_found" in text or "does not exist" in text:
        return f"The model '{MODEL}' is not available to your account. Set OPENAI_MODEL to a model you can use."
    if "serper" in text:
        return "The web search (Serper) failed. Check SERPER_API_KEY and your Serper credit at serper.dev."
    if "timeout" in names or "timed out" in text:
        return "A request timed out. Check your internet connection and try again."
    if "connection" in names or "connection" in text:
        return "Could not reach OpenAI or Serper. Check your internet connection and try again."
    return f"Unexpected error: {type(exc).__name__}: {exc}"


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
def write_entry(query: str, assistant_answer: str, web_search_answer: str) -> str:
    """Append one entry to answers.txt and return its timestamp. Raises OSError on failure."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = (
        f"{'=' * 70}\n"
        f"Timestamp: {timestamp}\n"
        f"Query: {query.strip()}\n\n"
        f"--- Answer 1 (Assistant) ---\n{assistant_answer.strip()}\n\n"
        f"--- Answer 2 (Web Search Assistant) ---\n{web_search_answer.strip()}\n\n"
    )
    with ANSWERS_FILE.open("a", encoding="utf-8") as f:
        f.write(entry)
    return timestamp


@tool("Save support entry")
def save_support_entry(query: str, assistant_answer: str, web_search_answer: str) -> str:
    """Append the user's query, the Assistant answer and the Web Search answer
    to the answers.txt log file. Pass each value as the full, unmodified text."""

    def clean(text: str) -> str:
        # LLMs often pass newlines as literal "\n" in tool arguments.
        return (text or "").replace("\\r\\n", "\n").replace("\\n", "\n").replace('\\"', '"').strip()

    try:
        timestamp = write_entry(clean(query), clean(assistant_answer), clean(web_search_answer))
    except OSError as e:
        # Report the problem to the agent instead of crashing the crew; the app re-checks the file.
        log.error("Save tool could not write %s: %s", ANSWERS_FILE, e)
        return f"ERROR: could not save to {ANSWERS_FILE.name}: {e}"
    return f"Saved entry to {ANSWERS_FILE.name} at {timestamp}"


class TrackedSerperDevTool(SerperDevTool):
    """SerperDevTool that records whether its searches succeeded.

    When a search fails, CrewAI hands the error to the agent, which may then answer
    from memory. Tracking lets the UI warn that answer 2 isn't based on web results.
    """

    _successes: int = PrivateAttr(default=0)
    _errors: list = PrivateAttr(default_factory=list)

    def _run(self, **kwargs):
        try:
            result = super()._run(**kwargs)
        except Exception as e:
            self._errors.append(f"{type(e).__name__}: {e}")
            log.error("Web search failed: %s", e)
            raise
        self._successes += 1
        return result

    def search_problem(self) -> str | None:
        """None if at least one search worked, otherwise a short description of what went wrong."""
        if self._successes:
            return None
        if not self._errors:
            return "the agent never ran a web search"
        last = self._errors[-1].lower()
        if "401" in last or "403" in last or "unauthorized" in last or "forbidden" in last:
            return "Serper rejected the API key (check SERPER_API_KEY and your Serper credit)"
        if "timeout" in last or "timed out" in last:
            return "the search request timed out"
        if "connection" in last:
            return "could not reach Serper (check your internet connection)"
        return self._errors[-1]


class SupportResponse(BaseModel):
    """Structured output the Entry Agent hands back to the UI."""

    assistant_answer: str = Field(description="Answer 1, from the Assistant")
    web_search_answer: str = Field(description="Answer 2, from the Web Search Assistant")
    saved_to: str = Field(description="Name of the file the entry was saved to")


# ---------------------------------------------------------------------------
# Crew
# ---------------------------------------------------------------------------
def build_crew(task_callback=None, search_tool: SerperDevTool | None = None) -> Crew:
    llm = LLM(model=MODEL, temperature=0.3, timeout=LLM_TIMEOUT_SECONDS, max_retries=LLM_MAX_RETRIES)
    # Cap reasoning loops so a confused agent fails fast instead of running up cost.
    limits = {"max_iter": 6, "max_retry_limit": 2}

    assistant = Agent(
        role="Assistant",
        goal="Answer customer support queries clearly and accurately from your own knowledge.",
        backstory=(
            "You are a friendly, experienced customer support agent. You give concise, "
            "step-by-step help and say so when something depends on the specific product."
        ),
        llm=llm,
        allow_delegation=False,
        **limits,
        verbose=False,
    )

    web_search_assistant = Agent(
        role="Web Search Assistant",
        goal="Search the web for the customer's query and answer using what the results say.",
        backstory=(
            "You are a research-focused support agent. You always search the web first, "
            "base your answer on the results, and cite the sources you used."
        ),
        tools=[search_tool or TrackedSerperDevTool(n_results=5)],
        llm=llm,
        allow_delegation=False,
        **limits,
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
        **limits,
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


def _file_size() -> int:
    try:
        return ANSWERS_FILE.stat().st_size
    except OSError:
        return -1  # file does not exist (yet) or cannot be read


def run_crew(query: str, on_task_done=None) -> dict:
    """Run the crew and return both answers plus where (and whether) they were saved.

    Raises CrewRunError for problems the user should see in plain language.
    """
    size_before = _file_size()
    search_tool = TrackedSerperDevTool(n_results=5)
    crew = build_crew(task_callback=on_task_done, search_tool=search_tool)
    result = crew.kickoff(inputs={"query": query})

    # Answers exactly as the first two agents produced them.
    outputs = result.tasks_output or []
    if len(outputs) < 2:
        raise CrewRunError("The crew stopped before both agents answered. Please try again.")
    assistant_answer = (outputs[0].raw or "").strip()
    web_search_answer = (outputs[1].raw or "").strip()
    if not assistant_answer:
        raise CrewRunError("The Assistant returned an empty answer. Please try again.")
    if not web_search_answer:
        raise CrewRunError("The Web Search Assistant returned an empty answer. Please try again.")

    answers = {
        "assistant_answer": assistant_answer,
        "web_search_answer": web_search_answer,
        "saved_to": ANSWERS_FILE.name,
        "save_warning": None,
        "search_warning": None,
    }
    problem = search_tool.search_problem()
    if problem:
        answers["search_warning"] = (
            f"Web search didn't work: {problem}. "
            "This answer is NOT based on web results; it comes from the model's own knowledge."
        )
    if isinstance(result.pydantic, SupportResponse) and result.pydantic.saved_to:
        answers["saved_to"] = result.pydantic.saved_to

    # Make sure the entry really reached the file: the Entry Agent may have skipped
    # the tool call or the write may have failed. If so, save it ourselves.
    if _file_size() <= size_before:
        log.warning("Entry Agent did not save the entry; writing it directly.")
        try:
            write_entry(query, assistant_answer, web_search_answer)
            answers["saved_to"] = ANSWERS_FILE.name
        except OSError as e:
            log.error("Fallback save failed: %s", e)
            answers["save_warning"] = (
                f"The answers could not be saved to {ANSWERS_FILE.name}: {e}. "
                "Check that the file isn't open in another program and that the folder is writable."
            )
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
        try:
            st.download_button(
                "Download answers.txt",
                ANSWERS_FILE.read_text(encoding="utf-8", errors="replace"),
                file_name=ANSWERS_FILE.name,
            )
        except OSError as e:
            st.warning(f"Can't read {ANSWERS_FILE.name}: {e}")

with st.form("query_form"):
    query = st.text_area(
        "Your query or task",
        placeholder="e.g. How do I reset my password?",
        height=100,
    )
    submitted = st.form_submit_button("Ask the crew", type="primary")

if submitted:
    query = query.strip()
    if missing:
        st.error(f"Set these environment variables first: {', '.join(missing)}")
    elif not query:
        st.warning("Please enter a query.")
    elif len(query) > MAX_QUERY_CHARS:
        st.warning(f"Your query is {len(query):,} characters. Please keep it under {MAX_QUERY_CHARS:,}.")
    else:
        # Clear the previous answer so a failed run never shows stale results.
        st.session_state.pop("result", None)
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

            error = None
            try:
                st.session_state["result"] = run_crew(query, on_task_done)
                st.session_state["query"] = query
                status.update(label="Done!", state="complete", expanded=False)
            except Exception as e:  # show a clear message instead of a raw traceback
                failed_agent = AGENT_NAMES[min(done["n"], len(AGENT_NAMES) - 1)]
                log.exception("Crew failed during %s", failed_agent)
                error = (failed_agent, friendly_error(e), traceback.format_exc())
                status.update(label=f"Stopped: the {failed_agent} step failed", state="error")

        if error:
            failed_agent, message, details = error
            st.error(f"**The {failed_agent} step failed.** {message}")
            with st.expander("Technical details"):
                st.code(details, language="text")

if "result" in st.session_state:
    res = st.session_state["result"]
    st.markdown(f"**Query:** {st.session_state['query']}")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🤖 Assistant answer")
        st.markdown(res["assistant_answer"])
    with col2:
        st.subheader("🔎 Web Search answer")
        if res.get("search_warning"):
            st.warning(res["search_warning"], icon="⚠️")
        st.markdown(res["web_search_answer"])
    if res.get("save_warning"):
        st.warning(res["save_warning"])
    else:
        st.success(f"Query and both answers saved to `{res['saved_to']}`")
