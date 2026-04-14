from fastapi import FastAPI
from contextlib import asynccontextmanager
from app.database import create_db_and_tables
from app.routers import users, search_history, gemini, rag


@asynccontextmanager
async def lifespan(app: FastAPI):
    create_db_and_tables()
    yield


app = FastAPI(
    title="My Project API",
    description="FastAPI project with SQLModel and SQL Server",
    version="1.0.0",
    lifespan=lifespan
)

app.include_router(users.router)
app.include_router(search_history.router)
app.include_router(gemini.router)
app.include_router(rag.router)


@app.get("/")
def root():
    return {"message": "Welcome to My Project API"}


@app.get("/health")
def health_check():
    return {"status": "healthy"}
