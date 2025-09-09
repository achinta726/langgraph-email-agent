
from __future__ import annotations

from datetime import datetime, date
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, computed_field
from dotenv import load_dotenv; load_dotenv()

# --- Pydantic schema for structured extraction ---
class NoticeEmailExtract(BaseModel):
    date_of_notice_str: str | None = Field(
        default=None,
        exclude=True,
        repr=False,
        description="The date of the notice as YYYY-mm-dd, if present."
    )
    entity_name: str | None = Field(default=None, description="Name of sending entity.")
    entity_phone: str | None = Field(default=None, description="Phone of sending entity.")
    entity_email: str | None = Field(default=None, description="Email of sending entity.")
    project_id: int | None = Field(default=None, description="Project ID as integer.")
    site_location: str | None = Field(default=None, description="Full site address/location.")
    violation_type: str | None = Field(default=None, description="Type of violation.")
    required_changes: str | None = Field(default=None, description="Required corrective actions.")
    compliance_deadline_str: str | None = Field(
        default=None, exclude=True, repr=False,
        description="Compliance deadline as YYYY-mm-dd if present."
    )
    max_potential_fine: float | None = Field(default=None, description="Maximum potential fine.")

    @staticmethod
    def _parse_date(date_str: str | None) -> date | None:
        if not date_str:
            return None
        try:
            return datetime.strptime(date_str, "%Y-%m-%d").date()
        except Exception:
            return None

    @computed_field
    @property
    def date_of_notice(self) -> date | None:
        return self._parse_date(self.date_of_notice_str)

    @computed_field
    @property
    def compliance_deadline(self) -> date | None:
        return self._parse_date(self.compliance_deadline_str)

# --- Prompt + model chain for extraction ---
info_parse_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a strict information extraction system.
            From the given message, extract these fields:
            - date_of_notice_str (YYYY-mm-dd)
            - entity_name
            - entity_phone
            - entity_email
            - project_id (integer)
            - site_location
            - violation_type
            - required_changes
            - compliance_deadline_str (YYYY-mm-dd)
            - max_potential_fine (float)

            If a field is absent, return null for it.
            Return ONLY the structured object for the schema.
            """
        ),
        ("user", "{message}")
    ]
)

_model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
NOTICE_PARSER_CHAIN = info_parse_prompt | _model.with_structured_output(NoticeEmailExtract)
