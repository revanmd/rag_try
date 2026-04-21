from pydantic import BaseModel

class GeminiRequest(BaseModel):
    search_history_id:int
    user_id:int
    context: str
    question: str

class GeminiResponse(BaseModel):
    answer: str