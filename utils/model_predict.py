import os
import json
from datetime import datetime

import joblib
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from utils.model_train import KEYS, feature_columns


def load_features(features_path):
    features = pd.read_parquet(features_path)
    numeric_cols, _ = feature_columns(features)
    features[numeric_cols] = features[numeric_cols].apply(pd.to_numeric, errors='coerce')
    return features


def read_model_meta(model_card_path):
    if model_card_path and os.path.exists(model_card_path):
        with open(model_card_path) as f:
            card = json.load(f)
        return card.get('best_model', 'unknown'), card.get('trained_at', 'unknown')
    return 'unknown', 'unknown'


def score(model, features, model_name, model_version, threshold):
    numeric_cols, categorical_cols = feature_columns(features)
    feature_cols = numeric_cols + categorical_cols

    proba = model.predict_proba(features[feature_cols])[:, 1]

    preds = features[KEYS].copy()
    preds['model_name'] = model_name
    preds['model_version'] = model_version
    preds['prediction_proba'] = proba
    preds['prediction_label'] = (proba >= threshold).astype(int)
    preds['created_at'] = datetime.now().isoformat(timespec='seconds')
    return preds


def write_predictions(preds, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    table = pa.Table.from_pandas(preds, preserve_index=False)
    # delete_matching only replaces the snapshot_date partitions present in this
    # batch, so a full run rewrites everything and a single-date run rewrites one.
    pq.write_to_dataset(
        table, root_path=out_dir, partition_cols=['snapshot_date'],
        existing_data_behavior='delete_matching')


def make_prediction_store(features_path, model_path, out_dir, model_card_path,
                          threshold=0.5, snapshot_date=None):
    features = load_features(features_path)
    if snapshot_date is not None:
        features = features[features['snapshot_date'] == snapshot_date].copy()

    model = joblib.load(model_path)
    model_name, model_version = read_model_meta(model_card_path)

    preds = score(model, features, model_name, model_version, threshold)
    write_predictions(preds, out_dir)
    return preds
