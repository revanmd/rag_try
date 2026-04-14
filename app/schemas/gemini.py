from pydantic import BaseModel

class GeminiRequest(BaseModel):
    context: str
    question: str

class GeminiResponse(BaseModel):
    answer: str