# Process Mining

Exploratory data analysis of invoice processing event logs. Includes datetime preprocessing, activity sequence analysis, and comparison of synthetic vs. original process mining data with visualizations.

## Tech Stack

- pandas
- NumPy
- Matplotlib
- Jupyter

## How to Run

### Prerequisites

- [uv](https://docs.astral.sh/uv/getting-started/installation/) package manager

### Setup

`ash
# Install dependencies
uv sync

# Open notebooks
uv run jupyter notebook
`

### Notebooks

- `eda_and_fix.ipynb` — EDA notebook that fixes datetime format and analyzes activity order in synthetic invoice process data
- `synthetic_data_analysis.ipynb` — Compares synthetic vs original process mining data with visualizations

## Project Structure

```
process-mining/
├── eda_and_fix.ipynb              # EDA and datetime fixing
├── synthetic_data_analysis.ipynb  # Synthetic vs original data comparison
├── pyproject.toml                 # Dependencies (uv)
└── README.md
```
