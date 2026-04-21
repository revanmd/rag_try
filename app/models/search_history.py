from sqlmodel import SQLModel, Field, text
from typing import Optional
from datetime import datetime
import uuid

class SearchHistory(SQLModel, table=True):
    __tablename__ = "search_history"

    id: Optional[int] = Field(default=None, primary_key=True)
    uid: str = Field(
        default_factory=lambda: str(uuid.uuid4()), 
        max_length=100, 
        unique=True, 
        index=True
    )
    user_id: int = Field(index=True)
    question: str = Field(max_length=1000)
    answer: str = Field(max_length=5000)
    pinned_document_id: Optional[int] = Field(default=None)
    is_pinned: bool = Field(default=False)
    
    # Menggunakan server_default untuk SQL Server
    created_at: datetime = Field(
        sa_column_kwargs={
            "server_default": text("GETDATE()")
        }
    )
    updated_at: Optional[datetime] = Field(default=None)
    deleted_at: Optional[datetime] = Field(default=None)


