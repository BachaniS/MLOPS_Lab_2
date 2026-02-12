# Airflow Lab 1 - Credit Limit Prediction

This project runs an Apache Airflow DAG that trains a regression model to predict `CREDIT_LIMIT` from customer behavior features. It is an original modification of the baseline clustering lab: the pipeline is now supervised, uses a different feature set, and evaluates model quality.

## Project Structure

```
MLOPS_Lab_2/
├── dags/
│   ├── airflow.py
│   ├── data/
│   │   ├── file.csv
│   │   └── test.csv
│   ├── model/
│   └── src/
│       └── lab.py
├── logs/
├── plugins/
├── working_data/
├── docker-compose.yaml
└── .env
```

## DAG Overview

DAG ID: `airflow_lab1_credit_limit`

Tasks:
1. `load_data` - read CSV and pass data via XCom.
2. `split_data` - train/test split.
3. `train_regressor` - train model and save to `dags/model/model.sav`.
4. `predict_credit_limit` - run prediction for `dags/data/test.csv` and return metrics.

## Setup

1. Install Docker Desktop and allocate at least 4GB memory.
2. Create the environment file:

```
AIRFLOW_UID=<your uid>
_AIRFLOW_WWW_USER_USERNAME=airflow2
_AIRFLOW_WWW_USER_PASSWORD=airflow2
_PIP_ADDITIONAL_REQUIREMENTS=pandas scikit-learn kneed
```

3. Start Airflow:

```
docker compose up airflow-init
docker compose up
```

4. Open `http://localhost:8080` and log in with `airflow2 / airflow2`.

5. Trigger the DAG `airflow_lab1_credit_limit`.

## Test Input

`dags/data/test.csv` contains the single-row example used for prediction. You can modify this file to test other inputs.

## Notes

- Logs are in `logs/`.
- Model artifacts are saved in `dags/model/`.
