from pydantic import BaseModel
from typing import Optional
from datetime import datetime

class GeminiHistoryBase(BaseModel):
    user_id: int
    search_history_id: int
    question: str
    answer: str
    count_question_token: int = 0
    count_answer_token: int = 0

class GeminiHistoryCreate(GeminiHistoryBase):
    pass

class GeminiHistoryRead(GeminiHistoryBase):
    id: int
    created_at: datetime

    class Config:
        orm_mode = True
