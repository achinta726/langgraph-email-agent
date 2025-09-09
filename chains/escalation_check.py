
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from dotenv import load_dotenv; load_dotenv()
class EscalationCheck(BaseModel):
    needs_escalation: bool = Field(description="Whether immediate escalation is required.")

escalation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            Determine whether the following notice requires immediate escalation.
            Immediate escalation is required when {escalation_criteria}.

            Here is the notice:
            {message}
            """
        )
    ]
)

_escalation_model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
ESCALATION_CHECK_CHAIN = escalation_prompt | _escalation_model.with_structured_output(EscalationCheck)
