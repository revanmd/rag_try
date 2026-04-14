from pydantic import BaseModel
class DocumentRequest(BaseModel):
    query: str = ""
    mode_filter: str = "private"  # document atau title
    user_id: str = ""
    page_number: int = 1
    limit: int = 10
    limit_dense: int = 50


# class DocumentResponse(BaseModel):
#     data: any
#     meta: dict
