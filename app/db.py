import sqlite3
import os
from app.config import settings


def get_connection():
    """
    Create SQLite connection.
    """
    os.makedirs(os.path.dirname(settings.sqlite_db_path) or ".", exist_ok=True)

    conn = sqlite3.connect(settings.sqlite_db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """
    Initialize database tables.
    """
    conn = get_connection()
    cursor = conn.cursor()

    # Documents table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS documents (
        doc_id TEXT PRIMARY KEY,
        title TEXT,
        tags TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    # Chunks table (important for RAG tracking)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS chunks (
        chunk_id TEXT PRIMARY KEY,
        doc_id TEXT,
        chunk_index INTEGER,
        text TEXT,
        title TEXT,
        tags TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(doc_id) REFERENCES documents(doc_id)
    )
    """)

    # Quiz history table (optional but useful)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS quiz_attempts (
        attempt_id TEXT PRIMARY KEY,
        doc_id TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        quiz_json TEXT
    )
    """)

    conn.commit()
    conn.close()


# Initialize database automatically
init_db()