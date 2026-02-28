# RAG Chat with Local Files

## Description

Retrieval-Augmented Generation (RAG) chatbot for querying local documentation files. This project implements a conversational AI that ingests local documents (Kafka, React, Spark documentation), creates vector embeddings using ChromaDB, and answers questions using Google Gemini via LangChain. Includes a batch QA evaluation pipeline for measuring answer quality.

## Tech Stack

- Python
- Google Gemini
- LangChain
- ChromaDB
- Streamlit
- python-dotenv

## How to Run

```bash
git clone <repository-url>
cd llm/rag-chat-local-files
uv sync
cp env_tepmlate.env .env  # Add your API keys
uv run python main.py
```

## Project Structure

```
.
├── context_files/
│   ├── kafka/
│   ├── react/
│   └── spark/
├── evaluate/
│   ├── transcripts_qa/
│   ├── config_qa.json
│   ├── output_qa.json
│   └── questions_batch.json
├── img/
│   └── architecture2.png
├── src/
│   ├── chat_chain.py
│   ├── prompts.py
│   ├── rag_qa.py
│   └── vector_db.py
├── .env_template
├── config.json
├── environment.yml
├── main_qa.py
├── main.py
├── pyproject.toml
└── README.md
```
