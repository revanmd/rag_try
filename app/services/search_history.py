from sqlmodel import Session, select
from typing import List, Optional
from datetime import datetime
from app.models.search_history import SearchHistory
from app.schemas.search_history import SearchHistoryCreate, SearchHistoryUpdate
import uuid


class SearchHistoryService:
    def get_all(self, session: Session, skip: int = 0, limit: int = 100) -> List[SearchHistory]:
        statement = select(SearchHistory).where(SearchHistory.deleted_at.is_(None)).offset(skip).limit(limit).order_by(SearchHistory.id.desc())
        return session.exec(statement).all()

    def get_by_id(self, session: Session, history_id: int) -> Optional[SearchHistory]:
        history = session.get(SearchHistory, history_id)
        if history and history.deleted_at is None:
            return history
        return None

    def get_by_uid(self, session: Session, uid: str) -> Optional[SearchHistory]:
        statement = select(SearchHistory).where(
            SearchHistory.uid == uid,
            SearchHistory.deleted_at.is_(None)
        )
        return session.exec(statement).first()

    def get_by_user_id(self, session: Session, user_id: int, skip: int = 0, limit: int = 100) -> List[SearchHistory]:
        statement = select(SearchHistory).where(
            SearchHistory.user_id == user_id,
            SearchHistory.deleted_at.is_(None)
        ).offset(skip).limit(limit).order_by(SearchHistory.id.desc())
        return session.exec(statement).all()

    def search_by_question(self, session: Session, keyword: str, user_id: Optional[int] = None, skip: int = 0, limit: int = 100) -> List[SearchHistory]:
        query = select(SearchHistory).where(
            SearchHistory.question.ilike(f"%{keyword}%"),
            SearchHistory.deleted_at.is_(None)
        )
        if user_id is not None:
            query = query.where(SearchHistory.user_id == user_id)
        query = query.offset(skip).limit(limit).order_by(SearchHistory.id.desc())
        return session.exec(query).all()

    def get_pinned(self, session: Session, user_id: int) -> List[SearchHistory]:
        statement = select(SearchHistory).where(
            SearchHistory.user_id == user_id,
            SearchHistory.is_pinned == True,
            SearchHistory.deleted_at.is_(None)
        ).order_by(SearchHistory.id.desc())
        return session.exec(statement).all()

    def create(self, session: Session, history_data: SearchHistoryCreate) -> SearchHistory:
        history_data_dict = history_data.model_dump()
        history_data_dict['uid'] = str(uuid.uuid4())
        history = SearchHistory(**history_data_dict)
        session.add(history)
        session.commit()
        session.refresh(history)
        return history

    def update(self, session: Session, uid: str, history_data: SearchHistoryUpdate) -> Optional[SearchHistory]:
        history = self.get_by_uid(session, uid)
        if not history:
            return None
        update_data = history_data.model_dump(exclude_unset=True)
        update_data["updated_at"] = datetime.utcnow()
        for key, value in update_data.items():
            setattr(history, key, value)
        session.add(history)
        session.commit()
        session.refresh(history)
        return history

    def update_pinned_status(self, session: Session, uid: str, is_pinned: bool) -> Optional[SearchHistory]:
        history = self.get_by_uid(session, uid)
        if not history:
            return None
        history.is_pinned = is_pinned
        history.updated_at = datetime.utcnow()
        session.add(history)
        session.commit()
        session.refresh(history)
        return history

    def soft_delete(self, session: Session, uid: str) -> bool:
        history = self.get_by_uid(session, uid)
        if not history:
            return False
        history.deleted_at = datetime.utcnow()
        session.add(history)
        session.commit()
        return True

    def hard_delete(self, session: Session, uid: str) -> bool:
        history = self.get_by_uid(session, uid)
        if not history:
            return False
        session.delete(history)
        session.commit()
        return True


search_history_service = SearchHistoryService()
