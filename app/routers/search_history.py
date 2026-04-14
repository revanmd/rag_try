from fastapi import APIRouter, Depends, HTTPException, status, Query
from sqlalchemy.orm import Session
from typing import List, Optional
from app.database import get_session
from app.schemas.search_history import SearchHistoryCreate, SearchHistoryUpdate, SearchHistoryRead
from app.services.search_history import search_history_service

router = APIRouter(prefix="/search-history", tags=["search-history"])


@router.get("/", response_model=List[SearchHistoryRead])
def get_all_history(skip: int = 0, limit: int = 100, session: Session = Depends(get_session)):
    return search_history_service.get_all(session, skip=skip, limit=limit)


# @router.get("/{history_id}", response_model=SearchHistoryRead)
# def get_history_by_id(history_id: int, session: Session = Depends(get_session)):
#     history = search_history_service.get_by_id(session, history_id)
#     if not history:
#         raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Search history not found")
#     return history


@router.get("/user/{user_id}", response_model=List[SearchHistoryRead])
def get_history_by_user(user_id: int, skip: int = 0, limit: int = 100, session: Session = Depends(get_session)):
    return search_history_service.get_by_user_id(session, user_id, skip=skip, limit=limit)


@router.get("/uid/{uid}", response_model=SearchHistoryRead)
def get_history_by_uid(uid: str, session: Session = Depends(get_session)):
    history = search_history_service.get_by_uid(session, uid)
    if not history:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Search history not found")
    return history


@router.get("/search/", response_model=List[SearchHistoryRead])
def search_history(
    keyword: str = Query(..., min_length=1, description="Keyword to search in question"),
    user_id: Optional[int] = Query(None, description="Filter by user_id (optional)"),
    skip: int = 0,
    limit: int = 100,
    session: Session = Depends(get_session)
):
    return search_history_service.search_by_question(session, keyword, user_id=user_id, skip=skip, limit=limit)


@router.get("/pinned/{user_id}", response_model=List[SearchHistoryRead])
def get_pinned_history(user_id: int, session: Session = Depends(get_session)):
    return search_history_service.get_pinned(session, user_id)


@router.post("/", response_model=SearchHistoryRead, status_code=status.HTTP_201_CREATED)
def create_history(history_data: SearchHistoryCreate, session: Session = Depends(get_session)):
    return search_history_service.create(session, history_data)


@router.put("/{uid}", response_model=SearchHistoryRead)
def update_history(uid: str, history_data: SearchHistoryUpdate, session: Session = Depends(get_session)):
    history = search_history_service.update(session, uid, history_data)
    if not history:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Search history not found")
    return history


@router.patch("/{uid}/pinned", response_model=SearchHistoryRead)
def update_pinned_status(uid: str, is_pinned: bool = Query(..., description="Pinned status"), session: Session = Depends(get_session)):
    history = search_history_service.update_pinned_status(session, uid, is_pinned)
    if not history:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Search history not found")
    return history


@router.delete("/{uid}", status_code=status.HTTP_204_NO_CONTENT)
def delete_history(uid: str, hard_delete: bool = Query(False, description="Set to true for permanent deletion"), session: Session = Depends(get_session)):
    if hard_delete:
        success = search_history_service.hard_delete(session, uid)
    else:
        success = search_history_service.soft_delete(session, uid)
    if not success:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Search history not found")
    return None
