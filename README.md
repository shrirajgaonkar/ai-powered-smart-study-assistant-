# AI-Powered Smart Study Assistant

An AI-powered study assistant that helps students learn faster by transforming their notes into intelligent summaries, answers, and quizzes using **Retrieval-Augmented Generation (RAG)**.

The system ingests user notes, converts them into embeddings, stores them in a **vector database (ChromaDB)**, and uses **Large Language Models (OpenAI / Anthropic)** to generate accurate responses grounded in the user's study material.

---

# Features

## Document Ingestion

Upload your study materials and turn them into searchable knowledge.

Supported formats:

- `.txt`
- `.md`

The system automatically:

- Cleans the text
- Splits it into chunks
- Generates embeddings
- Stores them in a vector database

---

# AI Summarization

Generate summaries of your notes.

Available modes:

• **Quick Summary** – Short overview  
• **Detailed Summary** – Structured explanation  
• **Terms Mode** – Key concepts extracted

All summaries include **source chunk references** to maintain accuracy.

---

# Ask Questions About Your Notes (RAG)

Ask questions like:

```
What is Python?
Explain neural networks.
```

The system will:

1. Retrieve relevant chunks from the vector database
2. Use them as context
3. Generate grounded answers using an LLM

If the information does not exist in your notes, the system responds:

```
Not found in your notes.
```

This prevents hallucinations.

---

# AI Quiz Generator

Automatically generate quizzes from your study materials.

Supported question types:

• Multiple Choice  
• True / False  
• Short Answer

Each quiz question includes:

- explanation
- difficulty level
- source chunk references

---

# System Architecture

```
User Notes
   │
   ▼
Chunking + Cleaning
   │
   ▼
Embedding Generation
   │
   ▼
Chroma Vector Database
   │
   ▼
Semantic Retrieval
   │
   ▼
LLM (OpenAI / Anthropic)
   │
   ▼
Answer / Summary / Quiz
```

---

# Tech Stack

### Backend

- Python
- FastAPI
- Pydantic
- SQLite
- ChromaDB (Vector Database)
- OpenAI API
- Anthropic Claude API

### Frontend

- Next.js
- TypeScript
- React

### Testing

- Pytest

---

# Project Structure

```
repo/
 ├── backend
 │   ├── app
 │   │   ├── main.py
 │   │   ├── config.py
 │   │   ├── db.py
 │   │   ├── models.py
 │   │   ├── services
 │   │   ├── rag
 │   │   ├── llm
 │   │   └── prompts
 │
 ├── frontend
 │
 ├── sample_data
 │
 └── README.md
```

---

# Backend API

### Endpoints

```
POST /api/ingest/text
POST /api/ingest/file
POST /api/summarize
POST /api/qa
POST /api/quiz
GET  /api/docs
```

Built using **FastAPI + ChromaDB + httpx**.

---

# Installation

## Clone Repository

```
git clone https://github.com/shrirajgaonkar/ai-powered-smart-study-assistant-.git
cd ai-powered-smart-study-assistant-
```

---

# Backend Setup

```
cd repo/backend
python -m venv .venv
```

Activate environment

Windows:

```
.venv\Scripts\activate
```

Install dependencies:

```
pip install -r requirements.txt
```

---

# Environment Variables

Create a `.env` file inside `backend`.

```
OPENAI_API_KEY=your_openai_key
ANTHROPIC_API_KEY=your_anthropic_key
CHROMA_PERSIST_DIR=./storage/chroma
SQLITE_DB_PATH=./storage/metadata.db
```

---

# Run Backend Server

```
uvicorn app.main:app --reload --port 8000
```

API documentation available at:

```
http://127.0.0.1:8000/docs
```

---

# Example API Request

### Ingest Notes

```
POST /api/ingest/text
```

Example body:

```
{
"title": "Python Notes",
"text": "Python is a high level programming language.",
"tags": ["python","programming"]
}
```

---

# Future Improvements

- Flashcard generation
- Personalized learning analytics
- Streaming responses
- Docker deployment
- Redis caching
- Study progress tracking

---

# Author

Shriraj Gaonkar

AI / Machine Learning / Backend Systems Projects
