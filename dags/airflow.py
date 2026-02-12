from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

from src.lab import build_save_model, load_data, predict_credit_limit, split_data


default_args = {
    "owner": "someshbachani",
    "start_date": datetime(2026, 2, 10),
    "retries": 0,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id="airflow_lab1_credit_limit",
    default_args=default_args,
    description="Credit limit regression pipeline for Airflow Lab 1",
    schedule_interval=None,
    catchup=False,
    tags=["lab1", "regression"],
) as dag:
    task_load_data = PythonOperator(
        task_id="load_data",
        python_callable=load_data,
    )

    task_split = PythonOperator(
        task_id="split_data",
        python_callable=split_data,
        op_args=[task_load_data.output],
    )

    task_train = PythonOperator(
        task_id="train_regressor",
        python_callable=build_save_model,
        op_args=[task_split.output, "model.sav"],
    )

    task_predict = PythonOperator(
        task_id="predict_credit_limit",
        python_callable=predict_credit_limit,
        op_args=[task_train.output],
    )

    task_load_data >> task_split >> task_train >> task_predict


if __name__ == "__main__":
    dag.test()
