import os
import pendulum

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import ShortCircuitOperator

# The repository is mounted here inside every Airflow container (see docker-compose).
PROJECT = '/opt/airflow/project'

# Training needs an out-of-time split on *labelled* data. Labels are only known at
# 6 months on book (MOB=6) and are stamped back to the application month, so the
# label store stays empty until the backfill reaches the first maturity month
# (~2023-07) and then gains one labelled application-month per run. Gate on the
# number of labelled months, not feature months, so train/predict/monitor only
# start once there is enough labelled history for a meaningful train/test split.
MIN_MONTHS = 6


def enough_history():
    import pandas as pd

    labels = os.path.join(PROJECT, 'datamart', 'gold', 'labels')
    if not os.path.exists(labels):
        return False
    try:
        months = pd.read_parquet(labels, columns=['snapshot_date'])['snapshot_date'].nunique()
    except Exception:
        return False
    print(f'gold labels cover {months} labelled months (need {MIN_MONTHS})')
    return months >= MIN_MONTHS


default_args = {
    'owner': 'mle',
    'retries': 1,
    'retry_delay': pendulum.duration(minutes=2),
}


def stage(task_id, command):
    return BashOperator(task_id=task_id, bash_command=f'cd {PROJECT} && {command}')


with DAG(
    dag_id='loan_default_ml_pipeline',
    description='Medallion ETL, then train, predict and monitor the loan default model',
    schedule='@monthly',
    start_date=pendulum.datetime(2023, 1, 1, tz='UTC'),
    end_date=pendulum.datetime(2024, 6, 1, tz='UTC'),
    catchup=True,
    max_active_runs=1,
    default_args=default_args,
    tags=['mle', 'credit-default'],
) as dag:

    # Bronze and silver land one snapshot month at a time so a backfill accumulates
    # history. Gold rebuilds in full from all accumulated silver, so the feature and
    # label stores always hold every month processed so far.
    bronze = stage('bronze', 'python main.py --stage bronze --date {{ ds }}')
    silver = stage('silver', 'python main.py --stage silver --date {{ ds }}')
    gold = stage('gold', 'python main.py --stage gold')

    gate = ShortCircuitOperator(task_id='enough_history', python_callable=enough_history)

    train = stage('train', 'python train.py')
    predict = stage('predict', 'python predict.py')
    monitor = stage('monitor', 'python monitor.py')

    bronze >> silver >> gold >> gate >> train >> predict >> monitor
