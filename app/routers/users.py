from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from typing import List
from app.database import get_session
from app.schemas.user import UserCreate, UserUpdate, UserRead
from app.services.user import user_service

router = APIRouter(prefix="/users", tags=["users"])


@router.get("/", response_model=List[UserRead])
def get_users(skip: int = 0, limit: int = 100, session: Session = Depends(get_session)):
    return user_service.get_all(session, skip=skip, limit=limit)


# @router.get("/{user_id}", response_model=UserRead)
# def get_user(user_id: int, session: Session = Depends(get_session)):
#     user = user_service.get_by_id(session, user_id)
#     if not user:
#         raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
#     return user


@router.get("/username/{username}", response_model=UserRead)
def get_user_by_username(username: str, session: Session = Depends(get_session)):
    user = user_service.get_by_username(session, username)
    if not user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
    return user


@router.get("/uid/{uid}", response_model=UserRead)
def get_user_by_uid(uid: str, session: Session = Depends(get_session)):
    user = user_service.get_by_uid(session, uid)
    if not user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
    return user


@router.post("/", response_model=UserRead, status_code=status.HTTP_201_CREATED)
def create_user(user_data: UserCreate, session: Session = Depends(get_session)):
    existing = user_service.get_by_username(session, user_data.username)
    if existing:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Username already exists")
    existing_user_id = user_service.get_by_user_id(session, user_data.user_id)
    if existing_user_id:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="User ID already exists")
        
    return user_service.create(session, user_data)


@router.put("/{uid}", response_model=UserRead)
def update_user(uid: str, user_data: UserUpdate, session: Session = Depends(get_session)):
    user = user_service.update(session, uid, user_data)
    if not user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
    return user


@router.delete("/{uid}", status_code=status.HTTP_204_NO_CONTENT)
def delete_user(uid: str, session: Session = Depends(get_session)):
    success = user_service.delete(session, uid)
    if not success:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
    return None
