from graphs.notice_extraction import NOTICE_EXTRACTION_GRAPH
from example_emails import EMAILS

if __name__ == "__main__":
    initial_state = {
        "notice_message": EMAILS[0],
        "notice_email_extract": None,
        "escalation_text_criteria": "Workers explicitly violating safety protocols",
        "escalation_dollar_criteria": 100_000,
        "requires_escalation": False,
        "escalation_emails": ["brog@abc.com", "bigceo@company.com"],
    }
    results = NOTICE_EXTRACTION_GRAPH.invoke(initial_state)
    print("Final state keys:", list(results.keys()))
    print("Extracted:", results.get("notice_email_extract"))
    print("Requires Escalation:", results.get("requires_escalation"))
    print("Follow-ups:", results.get("follow_ups"))
