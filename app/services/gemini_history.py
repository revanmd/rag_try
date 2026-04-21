from sqlmodel import Session, select
from typing import List, Optional
from datetime import datetime
from app.models.gemini_history import GeminiHistory
from app.schemas.gemini_history import GeminiHistoryCreate

class GeminiHistoryService:
    def create(self, session: Session, history_data: GeminiHistoryCreate) -> GeminiHistory:
        history = GeminiHistory(**history_data.model_dump())
        session.add(history)
        session.commit()
        session.refresh(history)
        return history

    def get_by_id(self, session: Session, history_id: int) -> Optional[GeminiHistory]:
        return session.get(GeminiHistory, history_id)

    def get_by_user_id(self, session: Session, user_id: int, skip: int = 0, limit: int = 100) -> List[GeminiHistory]:
        statement = select(GeminiHistory).where(
            GeminiHistory.user_id == user_id
        ).offset(skip).limit(limit).order_by(GeminiHistory.id.desc())
        return session.exec(statement).all()

    def get_by_search_history_id(self, session: Session, search_history_id: int, skip: int = 0, limit: int = 100) -> List[GeminiHistory]:
        statement = select(GeminiHistory).where(
            GeminiHistory.search_history_id == search_history_id
        ).offset(skip).limit(limit).order_by(GeminiHistory.id.desc())
        return session.exec(statement).all()

    def delete(self, session: Session, history_id: int) -> bool:
        history = self.get_by_id(session, history_id)
        if not history:
            return False
        session.delete(history)
        session.commit()
        return True


gemini_history_service = GeminiHistoryService()
