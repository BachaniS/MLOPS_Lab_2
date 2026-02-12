FROM apache/airflow:2.5.1

USER airflow
RUN pip install --no-cache-dir pandas scikit-learn kneed
