from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel
from app.services.rag import rag_service
from app.schemas.rag import DocumentRequest

router = APIRouter(prefix="/rag", tags=["rag"])

@router.post("/document")
async def generate_answer(request: DocumentRequest):
    answer = rag_service.search_document(
        query=request.query,
        mode_filter=request.mode_filter,
        user_id=request.user_id,
        page_number=request.page_number,
        limit=request.limit,
        limit_dense=request.limit_dense
    )
    return answer

