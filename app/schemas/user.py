from pydantic import BaseModel, EmailStr, ConfigDict
from typing import Optional
from datetime import datetime


class UserBase(BaseModel):
    username: str
    user_id: str
    token: Optional[str] = None


class UserCreate(UserBase):
    pass


class UserUpdate(BaseModel):
    username: Optional[str] = None
    user_id: Optional[str] = None
    is_active: Optional[bool] = None


class UserRead(UserBase):
    id: int
    uid: str
    is_active: bool
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
