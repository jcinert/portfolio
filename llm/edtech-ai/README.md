# EdTech AI

## Description

Common Core Learning Standards (CCSS) assessment generation and evaluation using Azure OpenAI. This project implements an end-to-end pipeline for generating educational assessments aligned to Common Core standards, including an AI Teacher for question generation, an AI Student for answer simulation, and batch QA evaluation for quality assurance.

## Tech Stack

- Python
- Azure OpenAI
- python-dotenv

## How to Run

```bash
git clone <repository-url>
cd llm/edtech-ai
uv sync
cp .env_sample .env  # Add your Azure OpenAI credentials
uv run python main.py
```

## Project Structure

```
.
├── _images/
│   ├── e2e_flow.png
│   └── gen_flow.png
├── test_data/
│   ├── output_qa.json
│   ├── output.json
│   ├── qa_summary.txt
│   └── sample_inputs.json
├── .env_sample
├── CCSS_AIStudent.py
├── CCSS_AITeacher.py
├── CCSS_Assessment_Generator.py
├── CCSS_BatchQA.py
├── config_qa.json
├── config.json
├── main_qa.py
├── main.py
├── prompt_examples.py
├── pyproject.toml
└── README.md
```
