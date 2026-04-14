from sqlmodel import Session, select
from typing import List, Optional
from app.models.user import User
from app.schemas.user import UserCreate, UserUpdate
import uuid


class UserService:
    def get_all(self, session: Session, skip: int = 0, limit: int = 100) -> List[User]:
        statement = select(User).offset(skip).limit(limit).order_by(User.id.desc())
        return session.exec(statement).all()

    def get_by_id(self, session: Session, user_id: int) -> Optional[User]:
        return session.get(User, user_id)

    def get_by_uid(self, session: Session, uid: str) -> Optional[User]:
        statement = select(User).where(User.uid == uid)
        return session.exec(statement).first()

    def get_by_username(self, session: Session, username: str) -> Optional[User]:
        statement = select(User).where(User.username == username)
        return session.exec(statement).first()

    def get_by_user_id(self, session: Session, user_id: str) -> Optional[User]:
        statement = select(User).where(User.user_id == user_id)
        return session.exec(statement).first()

    def create(self, session: Session, user_data: UserCreate) -> User:
        user_data_dict = user_data.model_dump()
        user_data_dict['uid'] = str(uuid.uuid4())
        user = User(**user_data_dict)
        session.add(user)
        session.commit()
        session.refresh(user)
        return user

    def update(self, session: Session, uid: str, user_data: UserUpdate) -> Optional[User]:
        user = self.get_by_uid(session, uid)
        if not user:
            return None
        update_data = user_data.model_dump(exclude_unset=True)
        for key, value in update_data.items():
            setattr(user, key, value)
        session.add(user)
        session.commit()
        session.refresh(user)
        return user

    def delete(self, session: Session, uid: str) -> bool:
        user = self.get_by_uid(session, uid)
        if not user:
            return False
        session.delete(user)
        session.commit()
        return True


user_service = UserService()
