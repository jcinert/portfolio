# Bitcoin Price Prediction

## Description

LSTM-based time series forecasting for Bitcoin price prediction with Azure ML pipeline integration. This project implements deep learning models for cryptocurrency price forecasting, featuring Triple Barrier Labeling for trade signal generation, configurable LSTM architectures, and automated training/evaluation pipelines via Azure ML.

## Tech Stack

- Python
- TensorFlow / Keras (LSTM)
- Azure ML Pipelines
- pandas
- NumPy
- Matplotlib
- scikit-learn
- yfinance
- Jupyter

## How to Run

```bash
git clone <repository-url>
cd time-series/bitcoin-price-prediction
uv sync
uv run jupyter notebook
```

## Project Structure

```
.
├── v3/
│   ├── src/
│   │   ├── data_processing/
│   │   ├── lstm/
│   │   ├── TripleBarrierLabel/
│   │   └── common_functions.py
│   ├── config.yaml
│   ├── lstm-config.yaml
│   └── main_daily.ipynb
├── v3-aml/
│   ├── environment/
│   │   ├── environment.ipynb
│   │   └── environment.yaml
│   └── pipeline-singlestep-train-eval/
│       ├── ccb_pipeline_create_schedule.ipynb
│       └── ccb_pipeline.yml
├── license
├── pyproject.toml
└── README.md
```
