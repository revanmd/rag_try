from sqlmodel import SQLModel, Field
from typing import Optional
from datetime import datetime
import uuid


class User(SQLModel, table=True):
    __tablename__ = "aipims_users"

    id: Optional[int] = Field(default=None, primary_key=True)
    uid: str = Field(max_length=100, unique=True, index=True)
    username: str = Field(max_length=100, unique=True, index=True)
    user_id: str = Field(max_length=100, unique=True, index=True)
    token: Optional[str] = Field(default=None, max_length=255)
    is_active: bool = Field(default=True)
    created_at: datetime = Field(default_factory=datetime.utcnow)
