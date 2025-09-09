# LangGraph Email Agent

## Overview

This project is a LangGraph-based intelligent email processing agent that:
- Extracts structured information from regulatory notices using LangChain
- Escalates serious violations to legal teams
- Handles follow-up Q&A loops automatically
- Supports non-regulatory emails via tool-based routing (billing, support, etc.)
- Wraps everything in a stateful LangGraph agent with tool usage and memory

## Tech Stack

- OpenAI (gpt-4o-mini)
- LangGraph: Agent orchestration & state management
- LangChain: LLM chains for extraction, decision-making
- Pydantic: Schema validation
- Python dotenv: Environment variable loading

## Project Structure

```
langgraph_email_agent/
├── example_emails.py             # Sample regulatory & non-reg emails
├── run_notice_graph.py          # Directly run notice-extraction graph
├── run_agent.py                 # Run the full LangGraph LLM agent
├── graphs/
│   ├── notice_extraction.py     # LangGraph StateGraph workflow (regulatory notices)
│   └── email_agent.py           # LangGraph agent w/ tool calls
├── chains/
│   ├── notice_extraction.py     # LangChain LLM chain for parsing notice fields
│   ├── escalation_check.py      # LangChain chain to determine escalation
│   └── binary_questions.py      # LLM chain to handle yes/no follow-up questions
├── utils/
│   ├── logging_config.py        # Clean logging setup
│   └── graph_utils.py           # Simulated internal actions
├── .env                         # Your OpenAI API key
├── requirements.txt
└── .vscode/                     # Launch configs for Run/Debug
```

## How to Run

### 1. Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Set up your .env

Create a `.env` file in the root folder and add your OpenAI key:

```
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxx
```

### 3. Run the notice graph directly

```bash
python run_notice_graph.py
```

### 4. Run the full agent on all emails

```bash
python run_agent.py
```

## Sample Emails

Found in `example_emails.py`:
- Regulatory violations (OSHA-style)
- Billing/invoice emails
- Customer complaints (e.g., HVAC)
- City inspections
- Easily add more

## How It Works

- Regulatory notices invoke a state machine graph:
  1. Parse notice (LLM)
  2. Check escalation (LLM + rules)
  3. Escalate or create legal ticket
  4. Answer follow-ups via looping node
- Non-regulatory emails trigger tools:
  - Forward to billing/support
  - Notify sender

## Visual Flowchart

See `notice_extraction_graph.png` and `email_agent_graph.png`.  
You can generate them using:

```bash
python draw_graph.py
python draw_agent_graph.py
```

## Next Steps

- Add real integrations (Slack, Gmail, Jira, Notion, etc.)
- Replace tools with working APIs
- Store state in a database
- Deploy as a FastAPI app for real-time use