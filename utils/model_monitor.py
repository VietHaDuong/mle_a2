import os
import json
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pyarrow as pa
import pyarrow.parquet as pq

from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score, precision_score,
    recall_score, accuracy_score,
)

from utils.model_train import KEYS, LABEL


def load_predictions(pred_path):
    return pd.read_parquet(pred_path)


def load_labels(labels_path):
    return pd.read_parquet(labels_path)


def read_oot_cutoff(model_card_path):
    if model_card_path and os.path.exists(model_card_path):
        with open(model_card_path) as f:
            card = json.load(f)
        return card.get('oot_cutoff')
    return None


def baseline_bins(scores, n_bins=10):
    """Fixed bin edges from the baseline score quantiles, reused for every month."""
    quantiles = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.quantile(scores, quantiles))
    edges[0] = -np.inf
    edges[-1] = np.inf
    counts = np.histogram(scores, bins=edges)[0]
    pct = counts / counts.sum()
    return edges, pct


def psi(expected_pct, actual_pct, eps=1e-6):
    expected = np.clip(expected_pct, eps, None)
    actual = np.clip(actual_pct, eps, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def score_psi(month_scores, edges, baseline_pct):
    counts = np.histogram(month_scores, bins=edges)[0]
    total = counts.sum()
    if total == 0:
        return float('nan')
    return psi(baseline_pct, counts / total)


def stability_flag(value):
    if pd.isna(value):
        return 'unknown'
    if value < 0.1:
        return 'stable'
    if value < 0.25:
        return 'moderate shift'
    return 'significant shift'


def _safe(metric, y_true, y_score):
    """Return the metric, or None when the month has no labels or one class only."""
    if len(y_true) == 0 or y_true.nunique() < 2:
        return None
    return float(metric(y_true, y_score))


def _month_row(group, edges, baseline_pct, created_at):
    labeled = group.dropna(subset=[LABEL])
    y_true = labeled[LABEL].astype(int)
    proba = labeled['prediction_proba']
    pred = labeled['prediction_label']

    return {
        'model_name': group['model_name'].iloc[0],
        'model_version': group['model_version'].iloc[0],
        'n_scored': int(len(group)),
        'n_labeled': int(len(labeled)),
        'actual_positive_rate': float(y_true.mean()) if len(y_true) else None,
        'predicted_positive_rate': float(group['prediction_label'].mean()),
        'mean_proba': float(group['prediction_proba'].mean()),
        'roc_auc': _safe(roc_auc_score, y_true, proba),
        'pr_auc': _safe(average_precision_score, y_true, proba),
        'f1': _safe(f1_score, y_true, pred),
        'precision': _safe(precision_score, y_true, pred),
        'recall': _safe(recall_score, y_true, pred),
        'accuracy': _safe(accuracy_score, y_true, pred),
        'psi': score_psi(group['prediction_proba'].values, edges, baseline_pct),
        'created_at': created_at,
    }


def monthly_report(preds, labels, edges, baseline_pct):
    joined = preds.merge(labels, on=KEYS, how='left')
    created_at = datetime.now().isoformat(timespec='seconds')

    rows = []
    for snapshot_date, group in joined.groupby('snapshot_date'):
        row = {'snapshot_date': snapshot_date}
        row.update(_month_row(group, edges, baseline_pct, created_at))
        row['stability_flag'] = stability_flag(row['psi'])
        rows.append(row)

    report = pd.DataFrame(rows).sort_values('snapshot_date').reset_index(drop=True)
    return report


def write_monitoring(report, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    table = pa.Table.from_pandas(report, preserve_index=False)
    pq.write_to_dataset(
        table, root_path=out_dir, partition_cols=['snapshot_date'],
        existing_data_behavior='delete_matching')


METRIC_COLS = ['roc_auc', 'pr_auc', 'f1', 'precision', 'recall', 'accuracy']


def save_summary(report, report_dir):
    os.makedirs(report_dir, exist_ok=True)
    cols = ['snapshot_date', 'n_scored', 'n_labeled', 'actual_positive_rate',
            'predicted_positive_rate'] + METRIC_COLS + ['psi', 'stability_flag']

    header = '| ' + ' | '.join(cols) + ' |'
    divider = '|' + '---|' * len(cols)
    lines = ['# Model monitoring across time', '',
             'Performance is measured against the gold labels; stability is the PSI '
             'of the predicted-probability distribution versus the training baseline '
             '(< 0.1 stable, 0.1 to 0.25 moderate, > 0.25 significant).', '',
             header, divider]
    for _, r in report.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append('' if pd.isna(v) else f'{v:.3f}')
            else:
                cells.append(str(v))
        lines.append('| ' + ' | '.join(cells) + ' |')
    with open(os.path.join(report_dir, 'monitoring_summary.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')

    report.to_csv(os.path.join(report_dir, 'monitoring_summary.csv'), index=False)


def save_plots(report, report_dir):
    plots = os.path.join(report_dir, 'monitoring')
    os.makedirs(plots, exist_ok=True)
    months = report['snapshot_date'].astype(str)

    plt.figure(figsize=(9, 4))
    for m in ['roc_auc', 'pr_auc', 'f1']:
        plt.plot(months, report[m], marker='o', label=m)
    plt.xticks(rotation=45, ha='right')
    plt.ylabel('score')
    plt.title('Model performance across time')
    plt.legend()
    plt.savefig(os.path.join(plots, 'performance_over_time.png'), bbox_inches='tight', dpi=120)
    plt.close()

    plt.figure(figsize=(9, 4))
    plt.bar(months, report['psi'], color='#4c72b0')
    plt.axhline(0.1, color='orange', linestyle='--', label='0.1 moderate')
    plt.axhline(0.25, color='red', linestyle='--', label='0.25 significant')
    plt.xticks(rotation=45, ha='right')
    plt.ylabel('PSI')
    plt.title('Score stability (PSI) across time')
    plt.legend()
    plt.savefig(os.path.join(plots, 'stability_psi.png'), bbox_inches='tight', dpi=120)
    plt.close()

    plt.figure(figsize=(9, 4))
    plt.plot(months, report['actual_positive_rate'], marker='o', label='actual default rate')
    plt.plot(months, report['predicted_positive_rate'], marker='o', label='predicted positive rate')
    plt.xticks(rotation=45, ha='right')
    plt.ylabel('rate')
    plt.title('Predicted versus actual positive rate across time')
    plt.legend()
    plt.savefig(os.path.join(plots, 'positive_rate_over_time.png'), bbox_inches='tight', dpi=120)
    plt.close()


def make_monitoring_store(pred_path, labels_path, model_card_path, out_dir, report_dir,
                          snapshot_date=None):
    preds = load_predictions(pred_path)
    labels = load_labels(labels_path)

    cutoff = read_oot_cutoff(model_card_path)
    if cutoff is not None:
        baseline = preds[preds['snapshot_date'].astype(str) < str(cutoff)]
    else:
        baseline = preds[preds['snapshot_date'] == preds['snapshot_date'].min()]
    if baseline.empty:
        baseline = preds
    edges, baseline_pct = baseline_bins(baseline['prediction_proba'].values)

    if snapshot_date is not None:
        preds = preds[preds['snapshot_date'] == snapshot_date].copy()

    report = monthly_report(preds, labels, edges, baseline_pct)
    write_monitoring(report, out_dir)

    # Build the summary and plots from the full table on disk so a single-month
    # run refreshes its partition without shrinking the report to one month.
    full = pd.read_parquet(out_dir).sort_values('snapshot_date').reset_index(drop=True)
    save_summary(full, report_dir)
    save_plots(full, report_dir)
    return report
