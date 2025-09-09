from graphs.email_agent import run_email_agent_on_text
from example_emails import EMAILS

if __name__ == "__main__":
    for i, email in enumerate(EMAILS):
        print(f"\n=== Running agent on Email {i} ===")
        messages = run_email_agent_on_text(email)
        for m in messages:
            role = m.__class__.__name__
            print(f"[{role}] {getattr(m, 'content', '')}")
