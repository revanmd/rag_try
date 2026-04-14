import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.0-flash")

MILVUS_HOST = os.getenv("MILVUS_HOST", "localhost")
MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")

COLLECTION_DOCUMENT = os.getenv("COLLECTION_DOCUMENT", "aipims")
COLLECTION_TITLE = os.getenv("COLLECTION_TITLE", "titlepims")
