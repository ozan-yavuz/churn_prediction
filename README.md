# Retail Churn Retention Policy

This repository is a compact portfolio project that builds a retail churn workflow end to end:

- understand the transaction panel and churn target
- search and freeze a small feature set
- tune an XGBoost model on time-based validation folds
- simulate a retention policy on a final holdout fold

## Notebooks

- `01_data_understanding_and_eda.ipynb`
- `02_feature_search_and_selection.ipynb`
- `03_model_tuning.ipynb`
- `04_policy_simulation.ipynb`

## Project Structure

- `configs/`: lightweight config containers
- `feature_engineering/`: base panel and feature builders
- `model_analysis/`: forward feature search
- `pipelines/`: preprocessing and model pipeline
- `validation/`: time-based fold generation and evaluation helpers
- `artifacts/`: frozen outputs used by later notebooks

## Data

The repository includes a compressed data bundle in `artifacts/bundled_data/retail_churn_data.zip`.

The first notebook extracts the three CSV files into `data/` automatically when they are missing.

## Environment

Install the Python dependencies with:

```bash
pip install -r requirements.txt
```

## Reproducing the Workflow

Run the notebooks in order:

1. `01_data_understanding_and_eda.ipynb`
2. `02_feature_search_and_selection.ipynb`
3. `03_model_tuning.ipynb`
4. `04_policy_simulation.ipynb`

The repository keeps the frozen artifacts needed by the later notebooks:

- bundled raw-data archive for automatic extraction
- selected features from feature search
- saved Optuna study from model tuning
- tuning summary files

## Notes

- The validation logic is time-aware and avoids random splits.
- The final policy notebook uses the tuned study artifact and a fixed `n_estimators = 468`.
