"""FastAPI backend entry point for the SVD Interactive Research Website.

Start from project root using:
    .\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --port 8000
"""

import os
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.api.routes import router  # noqa: E402

app = FastAPI(
    title="SVD Neural Network Compression API",
    description=(
        "Connects the interactive React research experience to the real "
        "PyTorch/NumPy Truncated SVD and Randomized SVD prototype (22MAT230)."
    ),
    version="1.0.0",
)

# Allow local Vite servers plus any comma-separated origins in ALLOWED_ORIGINS env var
_default_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]
_extra_origins = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_default_origins + _extra_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/")
def root():
    return {
        "name": "SVD Neural Network Compression API",
        "docs": "/docs",
        "health": "/api/health",
    }
