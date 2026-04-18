# Autonomous Research AI Agent

Production-ready multi-agent research system using Streamlit, Gemini API, FAISS RAG, and PostgreSQL.

## Features

- Planner agent: topic -> 5-10 sub-questions
- Research agent: Gemini + web search + FAISS retrieval
- Critic agent: validates claims and returns confidence score
- Writer agent: produces final structured report
- PostgreSQL persistence for reports, sections, sub-questions, and sources
- Streamlit UI for full workflow

## Tech Stack

- Python 3.10+
- Streamlit
- Gemini API
- FAISS
- PostgreSQL (SQLAlchemy + psycopg2)

## Project Structure

ai_research_agent/
- app.py
- agents/
  - planner.py
  - researcher.py
  - critic.py
  - writer.py
- tools/
  - gemini_client.py
  - web_search.py
  - rag.py
- db/
  - db.py
  - schema.sql
- utils/
  - helpers.py
- requirements.txt
- README.md

## Environment Variables

Create a .env file in ai_research_agent/:

GEMINI_API_KEY=AIzaSyBe1e-tPBIZArYiTY1ViAJExRqmDxOu9uA
DATABASE_URL=postgresql+psycopg2://postgres:postgres@localhost:5432/research_agent

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

pip install -r requirements.txt

3. Ensure PostgreSQL database exists (example database name: research_agent).
4. Run app:

streamlit run app.py
~
## PostgreSQL Schema

Tables are auto-created from db/schema.sql on startup:

- research_reports
- sub_questions
- sections
- sources

## Notes

- If Gemini API fails, requests are retried with exponential backoff.
- If data is weak or missing, the system returns "Insufficient data".
- Uploaded .txt and .md documents are chunked and added into FAISS for retrieval.
