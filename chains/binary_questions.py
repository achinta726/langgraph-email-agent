
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from dotenv import load_dotenv; load_dotenv()

class BinaryAnswer(BaseModel):
    is_true: bool = Field(description='True for "yes", False for "no".')

binary_question_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            Answer the following strictly as True for "yes" and False for "no".
            No other responses are allowed.

            {question}
            """
        )
    ]
)

_binary_model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
BINARY_QUESTION_CHAIN = binary_question_prompt | _binary_model.with_structured_output(BinaryAnswer)
