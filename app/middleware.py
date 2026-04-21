from fastapi import Request, HTTPException, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from app.config.api import RAG_API_KEY

class APIKeyMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        # Allow requests to /docs, /redoc, /openapi.json without API key
        if request.url.path in ["/docs", "/redoc", "/openapi.json", "/", "/health"]:
            return await call_next(request)

        api_key_header = request.headers.get("x-rag-key")
        
        if not RAG_API_KEY:
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={"detail": "RAG_API_KEY is not configured on the server."}
            )

        if api_key_header != RAG_API_KEY:
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "Invalid or missing x-rag-key header"}
            )

        response = await call_next(request)
        return response
