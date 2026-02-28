# Topic Modeling Tweets

## Description

NLP topic modeling on Twitter/X data using both BERTopic and LLM-based approaches. This project compares traditional embedding-based topic modeling (BERTopic) with large language model approaches for discovering topics in social media text. Includes community detection for topic relationships and a fine-tuned tech issue classifier.

## Tech Stack

- Python
- BERTopic
- OpenAI API
- Hugging Face Transformers
- pandas
- scikit-learn
- NetworkX
- Matplotlib
- Jupyter

## How to Run

```bash
git clone <repository-url>
cd nlp/topic-modeling-tweets
uv sync
cp .env_sample .env  # Add your API keys
uv run jupyter notebook
```

## Project Structure

```
.
├── tech_issue_classifier/
│   ├── checkpoint-200/
│   └── checkpoint-300/
├── .env_sample
├── requirements.txt
├── topic_community_detector.py
├── topic_modelling_bertopic.ipynb
├── topic_modelling_llm.ipynb
├── pyproject.toml
└── README.md
```
