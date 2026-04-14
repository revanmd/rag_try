from sqlmodel import SQLModel, Field
from typing import Optional
from datetime import datetime
import uuid


class SearchHistory(SQLModel, table=True):
    __tablename__ = "search_history"

    id: Optional[int] = Field(default=None, primary_key=True)
    uid: str = Field(max_length=100, unique=True, index=True)
    user_id: int = Field(index=True)
    question: str = Field(max_length=1000)
    answer: str = Field(max_length=5000)
    pinned_document_id: Optional[int] = Field(default=None)
    is_pinned: bool = Field(default=False)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: Optional[datetime] = Field(default=None)
    deleted_at: Optional[datetime] = Field(default=None)
