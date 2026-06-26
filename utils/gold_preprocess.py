import os
from pyspark.sql.functions import col, when


def join_features(spark, input_path):
    fa = spark.read.option("recursiveFileLookup", "true").parquet(os.path.join(input_path, 'features_attributes'))
    fc = spark.read.option("recursiveFileLookup", "true").parquet(os.path.join(input_path, 'feature_clickstream'))
    ff = spark.read.option("recursiveFileLookup", "true").parquet(os.path.join(input_path, 'features_financials'))

    return fa.join(fc, on=['Customer_ID', 'snapshot_date'], how='inner') \
        .join(ff, on=['Customer_ID', 'snapshot_date'], how='inner')


def feature_store(spark, input_path, output_path, date):
    features = join_features(spark, input_path)
    if date is not None:
        features = features.filter(features.snapshot_date == date)
    features.write.mode('overwrite').parquet(output_path)


def label_store(spark, input_path, output_path, date):
    lms = spark.read.option("recursiveFileLookup", "true").parquet(os.path.join(input_path, 'lms_loan_daily'))

    # Default is measured at 6 months on book, then stamped with the application
    # month so the label shares a key with the feature store.
    mob6 = lms.filter(col('installment_num') == 6)
    labels = mob6.withColumn('label', when(col('overdue_amt') > 0, 1).otherwise(0)) \
        .drop('snapshot_date') \
        .withColumnRenamed('loan_start_date', 'snapshot_date')

    if date is not None:
        labels = labels.filter(labels.snapshot_date == date)

    labels.select('Customer_ID', 'snapshot_date', 'label') \
        .write.mode('overwrite').parquet(output_path)


def process_gold_tables(spark, input_path, output_path, date):
    feature_store(spark, input_path, os.path.join(output_path, 'features'), date)
    label_store(spark, input_path, os.path.join(output_path, 'labels'), date)
