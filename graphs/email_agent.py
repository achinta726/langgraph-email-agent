from __future__ import annotations

import time
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from utils.logging_config import LOGGER
from graphs.notice_extraction import NOTICE_EXTRACTION_GRAPH
from chains.notice_extraction import NoticeEmailExtract

from dotenv import load_dotenv
load_dotenv()

# --- Tools ---
@tool
def forward_email(email_message: str, send_to_email: str) -> bool:
    """Forward an email message internally to send_to_email. Return True on success."""
    LOGGER.info(f"Forwarding the email to {send_to_email}...")
    time.sleep(2)
    LOGGER.info("Email forwarded!")
    return True

@tool
def send_wrong_email_notification_to_sender(sender_email: str, correct_department: str) -> bool:
    """Notify the original sender that they emailed the wrong address; include the correct_department."""
    LOGGER.info(f"Sending wrong email notification to {sender_email}...")
    time.sleep(2)
    LOGGER.info("Email sent!")
    return True

@tool
def extract_notice_data(email: str, escalation_criteria: str) -> NoticeEmailExtract:
    """Extract structured fields from a regulatory notice email and run the notice graph.
    Use this when the email appears to be from a regulator or auditor about a job site.
    After calling this tool, you do not need additional tools.
    """
    LOGGER.info("Calling the email notice extraction graph...")
    initial_state = {
        "notice_message": email,
        "notice_email_extract": None,
        "escalation_text_criteria": escalation_criteria,
        "escalation_dollar_criteria": 100_000,
        "requires_escalation": False,
        "escalation_emails": ["brog@abc.com", "bigceo@company.com"],
    }
    results = NOTICE_EXTRACTION_GRAPH.invoke(initial_state)
    return results["notice_email_extract"]

@tool
def determine_email_action(email: str) -> str:
    """Heuristic for routing non-regulatory emails:
    - If invoice/billing-related: forward to billing@company.com and notify the sender with the correct department (billing@company.com).
    - If customer email: forward to support@company.com, cdetuma@company.com, and ctu@abc.com, and send the sender a 'wrong email' note pointing to support@company.com.
    - Otherwise: send a 'wrong email' note and infer one of billing@company.com, support@company.com, humanresources@company.com, it@company.com as the likely target.
    """
    return "Follow the routing rules in the docstring."

tools = [determine_email_action, forward_email, send_wrong_email_notification_to_sender, extract_notice_data]
tool_node = ToolNode(tools)
EMAIL_AGENT_MODEL = ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools(tools)

# --- Graph ---
def call_agent_model_node(state: MessagesState) -> dict[str, list[AIMessage]]:
    messages = state["messages"]
    response = EMAIL_AGENT_MODEL.invoke(messages)
    return {"messages": [response]}

def route_agent_graph_edge(state: MessagesState) -> str:
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "email_tools"
    return END

workflow = StateGraph(MessagesState)
workflow.add_node("email_agent", call_agent_model_node)
workflow.add_node("email_tools", tool_node)

workflow.add_edge(START, "email_agent")
workflow.add_conditional_edges("email_agent", route_agent_graph_edge, ["email_tools", END])
workflow.add_edge("email_tools", "email_agent")

email_agent_graph = workflow.compile()

# Convenience runner
def run_email_agent_on_text(text: str) -> list[AIMessage]:
    state = {"messages": [HumanMessage(content=text)]}
    final_state = email_agent_graph.invoke(state)
    return final_state["messages"]
