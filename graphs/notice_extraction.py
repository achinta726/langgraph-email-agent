from __future__ import annotations

from typing import TypedDict
from pydantic import EmailStr
from dotenv import load_dotenv; load_dotenv()


from chains.escalation_check import ESCALATION_CHECK_CHAIN
from chains.notice_extraction import NOTICE_PARSER_CHAIN, NoticeEmailExtract
from chains.binary_questions import BINARY_QUESTION_CHAIN
from langgraph.graph import END, START, StateGraph
from utils.graph_utils import create_legal_ticket, send_escalation_email
from utils.logging_config import LOGGER

class GraphState(TypedDict, total=False):
    notice_message: str
    notice_email_extract: NoticeEmailExtract | None
    escalation_text_criteria: str
    escalation_dollar_criteria: float
    requires_escalation: bool
    escalation_emails: list[EmailStr] | None
    follow_ups: dict[str, bool] | None
    current_follow_up: str | None
    critical_fields_missing: bool

workflow = StateGraph(GraphState)

def parse_notice_message_node(state: GraphState) -> GraphState:
    LOGGER.info("Parsing notice...")
    notice_email_extract = NOTICE_PARSER_CHAIN.invoke({"message": state["notice_message"]})
    state["notice_email_extract"] = notice_email_extract
    return state

def check_escalation_status_node(state: GraphState) -> GraphState:
    LOGGER.info("Determining escalation status...")
    text_check = ESCALATION_CHECK_CHAIN.invoke(
        {"escalation_criteria": state["escalation_text_criteria"], "message": state["notice_message"]}
    ).needs_escalation

    fine = 0.0
    if state["notice_email_extract"] and state["notice_email_extract"].max_potential_fine is not None:
        fine = float(state["notice_email_extract"].max_potential_fine)

    state["requires_escalation"] = bool(text_check or (fine >= state["escalation_dollar_criteria"]))
    return state

def send_escalation_email_node(state: GraphState) -> GraphState:
    send_escalation_email(
        notice_email_extract=state["notice_email_extract"],
        escalation_emails=state.get("escalation_emails") or [],
    )
    return state

def create_legal_ticket_node(state: GraphState) -> GraphState:
    follow_up = create_legal_ticket(
        current_follow_ups=state.get("follow_ups"),
        notice_email_extract=state["notice_email_extract"],
    )
    state["current_follow_up"] = follow_up
    return state

def answer_follow_up_question_node(state: GraphState) -> GraphState:
    if state.get("current_follow_up"):
        question = state["current_follow_up"] + " " + state["notice_message"]
        answer = BINARY_QUESTION_CHAIN.invoke({"question": question}).is_true
        if state.get("follow_ups"):
            state["follow_ups"][state["current_follow_up"]] = answer
        else:
            state["follow_ups"] = {state["current_follow_up"]: answer}
    return state

def route_escalation_status_edge(state: GraphState) -> str:
    if state.get("requires_escalation"):
        LOGGER.info("Escalation needed!")
        return "send_escalation_email"
    LOGGER.info("No escalation needed")
    return "create_legal_ticket"

def route_follow_up_edge(state: GraphState) -> str:
    if state.get("current_follow_up"):
        return "answer_follow_up_question"
    return END

# Register nodes
workflow.add_node("parse_notice_message", parse_notice_message_node)
workflow.add_node("check_escalation_status", check_escalation_status_node)
workflow.add_node("send_escalation_email", send_escalation_email_node)
workflow.add_node("create_legal_ticket", create_legal_ticket_node)
workflow.add_node("answer_follow_up_question", answer_follow_up_question_node)

# Edges
workflow.add_edge(START, "parse_notice_message")
workflow.add_edge("parse_notice_message", "check_escalation_status")
workflow.add_conditional_edges(
    "check_escalation_status",
    route_escalation_status_edge,
    {
        "send_escalation_email": "send_escalation_email",
        "create_legal_ticket": "create_legal_ticket",
    },
)
workflow.add_conditional_edges(
    "create_legal_ticket",
    route_follow_up_edge,
    {
        "answer_follow_up_question": "answer_follow_up_question",
        END: END,
    },
)
workflow.add_edge("send_escalation_email", "create_legal_ticket")
workflow.add_edge("answer_follow_up_question", "create_legal_ticket")

NOTICE_EXTRACTION_GRAPH = workflow.compile()
