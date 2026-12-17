# Gen AI Architect Program
## Multi-Agent Customer Support (CrewAI + Streamlit)

Three CrewAI agents run **sequentially** behind a Streamlit UI:

| # | Agent | What it does |
|---|-------|--------------|
| 1 | **Assistant** | Answers the query from its own knowledge |
| 2 | **Web Search Assistant** | Searches the web (Serper) and answers from the results |
| 3 | **Entry Agent** | Gets both answers as task context, writes query + answer 1 + answer 2 to `answers.txt` via a tool, and returns both answers to the UI |

The UI shows live progress while the crew runs, then both answers side by side.
Everything lives in a single file: `app.py`.

### Setup

Use Python 3.10–3.13 (newer versions lack prebuilt wheels for some CrewAI dependencies).

```bash
python -m venv venv   # on Windows with several Pythons: py -3.13 -m venv venv
# macOS/Linux: source venv/bin/activate
# Windows PowerShell: venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### API keys (environment variables, never committed)

```bash
# macOS/Linux
export OPENAI_API_KEY="your-openai-key"
export SERPER_API_KEY="your-serper-key"
# Windows PowerShell
$env:OPENAI_API_KEY="your-openai-key"
$env:SERPER_API_KEY="your-serper-key"
```

A local `.env` file also works (it is git-ignored). Optional: `OPENAI_MODEL` (default `gpt-4o-mini`).

### Run

```bash
streamlit run app.py
```

Open http://localhost:8501, ask e.g. *"How do I reset my password?"*.

## How it works

```
User types a query in the Streamlit UI
        │
        ▼
crew.kickoff(inputs={"query": ...})      ← Process.sequential
        │
   1. Assistant             → answers from its own knowledge        (no tools)
   2. Web Search Assistant  → searches Google via Serper, answers   (SerperDevTool)
   3. Entry Agent           → receives both answers, saves them     (save tool)
        │
        ▼
UI shows the Assistant answer and the Web Search answer side by side
```

### 1. Setup
- `load_dotenv(...)` loads `.env`, so `OPENAI_API_KEY`, `SERPER_API_KEY` and `OPENAI_MODEL` become environment variables. No key is written in the code.
- `CREWAI_TRACING_ENABLED=false` (and `tracing=False` on the crew) turns off CrewAI's "View trace?" console prompt, which would otherwise make every run wait 20 seconds.

### 2. The save tool: `save_support_entry`
- The `@tool("Save support entry")` decorator turns a plain Python function into a tool an agent can call. The agent reads the function's description to learn what it does and what inputs it needs.
- It appends the query, answer 1 and answer 2 to `answers.txt` with a timestamp, so the file keeps a history of every query.
- A small `clean()` helper turns literal `\n` text back into real line breaks. LLMs often send line breaks that way in tool arguments.

### 3. The crew: `build_crew`
- **Agents** have a role, goal and backstory, which act as their personality and instructions. Each agent's tools define its job:
  - The **Assistant** has no tools, so it answers only from the model's own knowledge.
  - The **Web Search Assistant** is the only agent with `SerperDevTool`, so it's the only one that can search the web.
  - The **Entry Agent** is the only agent with the save tool.
- **Tasks** are the jobs the agents do. `{query}` in a task description is replaced by the user's question when the crew starts.
- **Context** controls what each task sees. This was the key design decision:
  - The web search task uses `context=[]`, so it does **not** see the Assistant's answer. A sequential crew passes every earlier answer to the next task by default, and without this the web agent just copied answer 1.
  - The entry task uses `context=[assistant_task, web_search_task]`, so the Entry Agent has both answers before it writes the file.
  - `output_pydantic=SupportResponse` makes the Entry Agent return structured data (both answers plus the file name).
- `Process.sequential` runs the tasks strictly in order.

### 4. Running the crew: `run_crew`
- `crew.kickoff(...)` runs all three agents.
- The UI takes the answers from `result.tasks_output[0]` and `[1]`, exactly as agents 1 and 2 wrote them. The answers on screen are never an LLM's copy that might be shortened.

### 5. The Streamlit UI
- **Sidebar:** a ✅/❌ for each API key, the model in use, and a button to download `answers.txt`.
- **Form:** a query box and an "Ask the crew" button, with clear messages for a missing key or an empty query.
- **While the crew runs:** a `st.status` progress panel. CrewAI calls `task_callback` each time an agent finishes, and the UI ticks that step off and shows the next one.
- **Results:** kept in `st.session_state` so they stay on screen when the page reruns. Streamlit reruns the script on every interaction. The two answers appear in two columns.

### 6. Error handling
The app never shows a raw Python traceback to the user. Each kind of failure is handled where it happens:

| Where | What can go wrong | What the app does |
|-------|-------------------|-------------------|
| Before running | API key missing, empty query, query over 2,000 characters | Shows a message and doesn't start the crew |
| LLM calls | Timeouts, temporary OpenAI errors, rate limits | Each call has a 60-second timeout and is retried up to 2 times |
| Agents | An agent gets stuck in a reasoning loop | `max_iter=6` and `max_retry_limit=2` make it fail fast instead of running up cost |
| Any agent fails | Bad OpenAI key, no credit, rate limit, unknown model, network down | `friendly_error()` turns the exception into a plain-language message and names the step that failed (e.g. *"The Assistant step failed. OpenAI rejected the API key…"*). The full traceback is in a "Technical details" expander and the server log |
| Web search | Bad Serper key, no credit, Serper timeout | `TrackedSerperDevTool` records whether any search succeeded. If none did, a ⚠️ warning on the Web Search answer says it is **not** based on web results |
| Saving the file | The Entry Agent skips the tool call, or the write fails | The save tool returns an error to the agent instead of crashing. Afterwards the app checks that `answers.txt` actually grew, and if not, saves the entry itself. If even that fails (file locked, folder read-only), the answers are still shown with a warning |
| Results | An agent returns an empty answer | Treated as a failure with a clear message |
| Old results | A new run fails | Previous answers are cleared first, so stale results are never shown as new ones |

All errors are also written to the console log through Python's `logging` module.

### Design highlights
- **Each agent's tools define its job:** only one agent can search, and only one can write the file.
- **Context decides who sees what:** the web agent answers on its own, and the Entry Agent gets both answers.
- **The answers shown are reliable:** they come straight from the agents' outputs.
- **No keys in the code:** keys come from environment variables, and `.env`, `venv` and `answers.txt` are git-ignored.
- **Fails clearly:** every failure names the step that broke and says what to do, and the query and answers are never silently lost.
