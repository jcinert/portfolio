# Semantic News Retrieval

## Description

A semantic retrieval system for news articles using Azure OpenAI embeddings, ChromaDB vector storage, and FastAPI. This project implements a full retrieval pipeline with document ingestion, semantic search, and evaluation. Includes an automated evaluation pipeline for measuring retrieval quality using LLM-generated question-answer pairs.

## Tech Stack

- Python
- Azure OpenAI
- LangChain
- ChromaDB
- FastAPI
- Pydantic
- python-dotenv

## How to Run

```bash
git clone <repository-url>
cd llm/semantic-news-retrieval
uv sync
cp env_template.env .env  # Add your Azure OpenAI credentials
uv run uvicorn api:app --reload
```

## Project Structure

```
.
├── config/
│   ├── __init__.py
│   └── settings.py
├── img/
│   ├── eval_pipeline_prod.png
│   ├── eval_pipeline.png
│   ├── qa_results.png
│   ├── retriever_pipeline_prod.png
│   ├── retriever_pipeline_prod2.png
│   └── retriever_pipeline.png
├── retrieval/
│   ├── __init__.py
│   ├── embeddings.py
│   ├── retriever.py
│   └── vector_store.py
├── api.py
├── config.json
├── env_template.env
├── evaluate.py
├── evaluation_generator.py
├── main.py
├── test.py
├── pyproject.toml
└── README.md
```
