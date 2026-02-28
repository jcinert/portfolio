# Prophet Forecasting

## Description

Time series forecasting using Facebook Prophet with Azure ML pipeline integration. This project demonstrates demand forecasting with hyperparameter tuning via Azure ML sweep jobs, MLflow experiment tracking, and automated training pipelines.

## Tech Stack

- Python
- Facebook Prophet
- Azure ML
- MLflow
- pandas
- NumPy
- Matplotlib
- Jupyter

## How to Run

```bash
git clone <repository-url>
cd time-series/prophet-forecasting
uv sync
uv run jupyter notebook
```

## Project Structure

```
.
├── aml_jobs/
│   ├── conda-yamls/
│   ├── src/
│   ├── aml_train.yml
│   ├── env-fbp-sample.yml
│   ├── env-fbp-sweep.yml
│   ├── env-sample.yml
│   ├── fbp_sweep.ipynb
│   ├── hello-mlflow.yml
│   ├── job_fbp_sample_train.yml
│   ├── job_fbp_sweep.yml
│   ├── train_kickoff.ipynb
│   ├── train_sweep.py
│   └── train.sh
├── main_tbl.ipynb
├── main.ipynb
├── process_raw.py
├── test_accuracy.ipynb
├── train_config.yaml
├── train_predict.py
├── pyproject.toml
└── README.md
```
