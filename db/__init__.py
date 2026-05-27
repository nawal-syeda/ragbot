# db/__init__.py
from .database import Base, get_db, create_tables
from .models import User, Paper
from .crud import (
    get_user_by_email,
    get_user_by_id,
    create_user,
    get_papers_by_user,
    get_paper_by_id,
    count_user_papers,
    create_paper,
    update_paper_status,
    delete_paper,
)