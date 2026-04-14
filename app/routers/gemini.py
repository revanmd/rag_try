from fastapi import APIRouter, HTTPException, status
from app.services.gemini import gemini_service
from app.schemas.gemini import GeminiRequest, GeminiResponse

router = APIRouter(prefix="/gemini", tags=["gemini"])


@router.post("/generate", response_model=GeminiResponse)
async def generate_answer(request: GeminiRequest):
    answer = await gemini_service.generate_answer(
        context=request.context,
        question=request.question
    )
    return GeminiResponse(answer=answer)