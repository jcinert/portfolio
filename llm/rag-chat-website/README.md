# RAG Chat with Website

## Description

Retrieval-Augmented Generation (RAG) chatbot for querying web content using Azure OpenAI, ChromaDB, and Streamlit. This project implements a conversational AI that scrapes and indexes web pages, creates vector embeddings, and answers questions with source citations. Features include agent-based web search integration, a Streamlit chat interface, and batch QA evaluation.

## Tech Stack

- Python
- Azure OpenAI
- LangChain
- ChromaDB
- Streamlit
- BeautifulSoup
- python-dotenv

## How to Run

```bash
git clone <repository-url>
cd llm/rag-chat-website
uv sync
cp env_tepmlate.env .env  # Add your Azure OpenAI credentials
uv run streamlit run chat_app.py
```

## Project Structure

```
.
├── docs/
│   ├── architecture.png
│   ├── architecture.pptx
│   └── architecture2.png
├── evaluate/
│   ├── output_qa.json
│   └── questions_batch.json
├── src/
│   ├── chat_agent_search_rag.py
│   ├── chat_chain.py
│   ├── config_qa.json
│   ├── prompts.py
│   ├── rag_qa.py
│   └── vector_db.py
├── chat_app.py
├── config.json
├── env_tepmlate.env
├── main_qa.py
├── main.py
├── rag_web_agent.ipynb
├── pyproject.toml
└── README.md
```
