from fastapi import APIRouter, HTTPException, status, Depends
from sqlmodel import Session
from app.database import get_session
from app.services.gemini import gemini_service
from app.services.gemini_history import gemini_history_service
from app.schemas.gemini import GeminiRequest, GeminiResponse
from app.schemas.gemini_history import GeminiHistoryCreate

router = APIRouter(prefix="/gemini", tags=["gemini"])


@router.post("/generate", response_model=GeminiResponse)
async def generate_answer(request: GeminiRequest, session: Session = Depends(get_session)):
    answer = await gemini_service.generate_answer(
        context=request.context,
        question=request.question
    )

    question_str = str(request.question)
    answer_str = str(answer)

    question_tokens = len(question_str.split())
    answer_tokens = len(answer_str.split())
        
    # Save to history
    history_data = GeminiHistoryCreate(
        user_id=request.user_id,
        search_history_id=request.search_history_id,
        question=question_str,
        answer=answer_str,
        count_question_token=question_tokens,
        count_answer_token=answer_tokens
    )
    gemini_history_service.create(session, history_data)
    
    return GeminiResponse(answer=answer)