from sqlmodel import SQLModel, Field
from typing import Optional
from datetime import datetime
from sqlalchemy import text


class GeminiHistory(SQLModel, table=True):
    __tablename__ = "gemini_history"

    id: Optional[int] = Field(default=None, primary_key=True)
    user_id: int = Field(index=True)
    search_history_id: int = Field(
        index=True, 
        foreign_key="search_history.id"
    )
    
    question: str = Field()
    answer: str = Field()
    count_question_token: int = Field(default=0)
    count_answer_token: int = Field(default=0)
    
    created_at: datetime = Field(
        sa_column_kwargs={
            "server_default": text("GETDATE()")
        }
    )
