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
