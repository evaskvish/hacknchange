from enum import Enum
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)


class HistoryItem(StrictModel):
    role: Literal['user', 'assistant']
    content: str = Field(min_length=1, max_length=6000)


class AnswerRequest(StrictModel):
    question: str = Field(min_length=1, max_length=4000)
    history: list[HistoryItem] = Field(default_factory=list, max_length=20)

    @model_validator(mode='after')
    def reject_duplicate_current_question(self):
        if self.history and self.history[-1].role == 'user' and self.history[-1].content == self.question:
            raise ValueError('Current question is already at the end of history')
        return self

    @field_validator('history')
    @classmethod
    def bound_history(cls, value):
        if sum(len(item.content) for item in value) > 18000:
            raise ValueError('history is too long')
        return value


class AnswerStatus(str, Enum):
    answered = 'answered'
    insufficient_data = 'insufficient_data'
    incorrect_premise = 'incorrect_premise'
    clarification_needed = 'clarification_needed'
    out_of_scope = 'out_of_scope'


class Source(StrictModel):
    documentId: str = Field(min_length=1, max_length=160)
    documentName: str = Field(min_length=1, max_length=500)
    section: str | None = Field(default=None, max_length=200)
    quote: str = Field(min_length=1, max_length=3000)


class AnswerResponse(StrictModel):
    answer: str = Field(min_length=1, max_length=10000)
    status: AnswerStatus
    sources: list[Source] = Field(default_factory=list, max_length=15)


class VerifiedAnswerResponse(AnswerResponse):
    sourceVerification: Literal['verified', 'no_sources']


class DocumentSummary(StrictModel):
    id: str
    name: str


class DocumentPage(StrictModel):
    total: int
    items: list[DocumentSummary]


class DocumentDetail(DocumentSummary):
    model_config = ConfigDict(str_strip_whitespace=False)
    content: str
