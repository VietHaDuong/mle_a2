import os
import argparse
from pyspark.sql import SparkSession
import utils.bronze_preprocess as bp
import utils.silver_preprocess as sp
import utils.gold_preprocess as gp


def create_session():
    return SparkSession.builder \
        .appName('Table_preprocessing') \
        .config('spark.sql.shuffle.partitions', '8') \
        .getOrCreate()


def make_bronze_table(spark, date):
    bronze_dir = 'datamart/bronze'
    os.makedirs(bronze_dir, exist_ok=True)

    PATH = "./data"
    for file in os.listdir(PATH):
        input_path = os.path.join(PATH, file)
        file_name = os.path.splitext(os.path.basename(file))[0]
        output_path = os.path.join(bronze_dir, file_name)
        bp.process_bronze_table(spark, input_path, output_path, date)


def make_silver_table(spark, date):
    silver_dir = 'datamart/silver'
    os.makedirs(silver_dir, exist_ok=True)
    sp.process_silver_tables(spark, 'datamart/bronze', silver_dir, date)


def make_gold_table(spark, date):
    gold_dir = 'datamart/gold'
    os.makedirs(gold_dir, exist_ok=True)
    gp.process_gold_tables(spark, 'datamart/silver', gold_dir, date)


STAGES = ['bronze', 'silver', 'gold']


def main(date, stage):
    spark = create_session()
    run = STAGES if stage == 'all' else [stage]

    if 'bronze' in run:
        make_bronze_table(spark, date)
    if 'silver' in run:
        make_silver_table(spark, date)
    if 'gold' in run:
        make_gold_table(spark, date)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--date', type=str, default=None)
    parser.add_argument('--stage', type=str, default='all', choices=STAGES + ['all'])
    args = parser.parse_args()

    main(args.date, args.stage)
