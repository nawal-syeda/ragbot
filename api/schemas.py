"""
api/schemas.py — Pydantic request/response models for all endpoints.
"""

from pydantic import BaseModel, EmailStr
from datetime import datetime


# ------------------------------------------------------------------ #
# AUTH
# ------------------------------------------------------------------ #

class RegisterRequest(BaseModel):
    email: EmailStr
    password: str


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class RefreshRequest(BaseModel):
    refresh_token: str


class UserResponse(BaseModel):
    id: str
    email: str
    created_at: datetime

    class Config:
        from_attributes = True


# ------------------------------------------------------------------ #
# PAPERS
# ------------------------------------------------------------------ #

class PaperResponse(BaseModel):
    id: str
    filename: str
    document_id: str
    tier: str
    chunk_count: int
    status: str
    created_at: datetime

    class Config:
        from_attributes = True


class PaperListResponse(BaseModel):
    papers: list[PaperResponse]
    total: int


# ------------------------------------------------------------------ #
# CHAT
# ------------------------------------------------------------------ #

class AskRequest(BaseModel):
    question: str
    mode: str = "fast"
    history: list[dict] = []


class SourceChunk(BaseModel):
    section: str
    topic: str
    pages: str
    source: str
    score: float | None = None


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    mode: str