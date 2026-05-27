"""
db/crud.py — Database operations for User and Paper.
"""

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from .models import User, Paper


# ------------------------------------------------------------------ #
# USER
# ------------------------------------------------------------------ #

async def get_user_by_email(db: AsyncSession, email: str) -> User | None:
    result = await db.execute(select(User).where(User.email == email))
    return result.scalar_one_or_none()


async def get_user_by_id(db: AsyncSession, user_id: str) -> User | None:
    result = await db.execute(select(User).where(User.id == user_id))
    return result.scalar_one_or_none()


async def create_user(db: AsyncSession, email: str, hashed_password: str) -> User:
    user = User(email=email, hashed_password=hashed_password)
    db.add(user)
    await db.flush()
    return user


# ------------------------------------------------------------------ #
# PAPER
# ------------------------------------------------------------------ #

async def get_papers_by_user(db: AsyncSession, user_id: str) -> list[Paper]:
    result = await db.execute(
        select(Paper)
        .where(Paper.user_id == user_id)
        .order_by(Paper.created_at.desc())
    )
    return list(result.scalars().all())


async def get_paper_by_id(db: AsyncSession, paper_id: str, user_id: str) -> Paper | None:
    result = await db.execute(
        select(Paper).where(Paper.id == paper_id, Paper.user_id == user_id)
    )
    return result.scalar_one_or_none()


async def count_user_papers(db: AsyncSession, user_id: str) -> int:
    result = await db.execute(
        select(func.count()).where(Paper.user_id == user_id)
    )
    return result.scalar_one()


async def create_paper(
    db: AsyncSession,
    user_id: str,
    filename: str,
    document_id: str,
    source_path: str,
    tier: str = "fast",
) -> Paper:
    paper = Paper(
        user_id=user_id,
        filename=filename,
        document_id=document_id,
        source_path=source_path,
        tier=tier,
        status="processing",
    )
    db.add(paper)
    await db.flush()
    return paper


async def update_paper_status(
    db: AsyncSession,
    paper_id: str,
    status: str,
    chunk_count: int = 0,
) -> Paper | None:
    paper = await db.get(Paper, paper_id)
    if paper:
        paper.status = status
        paper.chunk_count = chunk_count
        await db.flush()
    return paper


async def delete_paper(db: AsyncSession, paper_id: str, user_id: str) -> bool:
    paper = await get_paper_by_id(db, paper_id, user_id)
    if not paper:
        return False
    await db.delete(paper)
    await db.flush()
    return True