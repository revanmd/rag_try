from pydantic import BaseModel, ConfigDict
from typing import Optional
from datetime import datetime


class SearchHistoryBase(BaseModel):
    user_id: int
    question: str
    answer: str
    pinned_document_id: Optional[int] = None
    is_pinned: bool = False


class SearchHistoryCreate(SearchHistoryBase):
    pass


class SearchHistoryUpdate(BaseModel):
    question: Optional[str] = None
    answer: Optional[str] = None
    pinned_document_id: Optional[int] = None
    is_pinned: Optional[bool] = None


class SearchHistoryRead(SearchHistoryBase):
    id: int
    uid: str
    created_at: datetime
    updated_at: Optional[datetime] = None
    deleted_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)
