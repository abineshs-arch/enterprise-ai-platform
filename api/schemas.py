"""Request bodies for the main API (validated by Pydantic)."""
from typing import Optional

from pydantic import BaseModel, Field, model_validator


class ChurnRequest(BaseModel):
    customer_id: Optional[str] = Field(None, examples=["C00074"])
    features: Optional[dict] = Field(None, description="Raw feature values instead of an ID")

    @model_validator(mode="after")
    def one_of(self):
        if not self.customer_id and not self.features:
            raise ValueError("Send customer_id or features")
        return self


class TicketRequest(BaseModel):
    text: str = Field(min_length=3, max_length=5000)


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    top_k: int = Field(5, ge=1, le=10)


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=2000)


class AgentRunRequest(BaseModel):
    goal: str = Field(min_length=5, max_length=2000)


class ApproveRequest(BaseModel):
    approved: bool
    reviewer: str = Field("human", max_length=64)