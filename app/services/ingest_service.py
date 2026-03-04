import uuid
from typing import List

from app.rag.chunking import process_document
from app.rag.embeddings import get_openai_embeddings
from app.rag.vectorstore import store
from app.db import get_connection


async def ingest_document(title: str, text: str, tags: List[str]) -> tuple[str, int]:
    """
    Ingest a document:
    1. Store document metadata
    2. Chunk document
    3. Embed chunks
    4. Store vectors in Chroma
    5. Store chunk metadata in SQLite
    """

    doc_id = str(uuid.uuid4())

    # Store document
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "INSERT INTO documents (doc_id, title, tags) VALUES (?, ?, ?)",
        (doc_id, title, ",".join(tags))
    )

    conn.commit()

    # Process chunks
    chunks = process_document(doc_id, text, {"title": title, "tags": tags})

    if not chunks:
        conn.close()
        return doc_id, 0

    texts = [c["text"] for c in chunks]

    # Generate embeddings
    embeddings = await get_openai_embeddings(texts)

    chunk_ids = []
    metadatas = []

    for idx, chunk in enumerate(chunks):
        chunk_id = chunk["chunk_id"]
        chunk_ids.append(chunk_id)
        metadatas.append(chunk["metadata"])

        # Store chunk metadata in SQLite
        cursor.execute(
            """
            INSERT INTO chunks (chunk_id, doc_id, chunk_index, text, title, tags)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                chunk_id,
                doc_id,
                idx,
                chunk["text"],
                chunk["metadata"].get("title", ""),
                ",".join(chunk["metadata"].get("tags", [])),
            )
        )

    conn.commit()
    conn.close()

    # Store embeddings in Chroma
    store.add_chunks(
        chunk_ids,
        embeddings,
        texts,
        metadatas
    )

    return doc_id, len(chunks)