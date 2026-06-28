import os
import json
import shutil
from datetime import datetime

import joblib
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score, precision_score,
    recall_score, accuracy_score, confusion_matrix, roc_curve, precision_recall_curve,
)

from utils.models import all_specs

KEYS = ['Customer_ID', 'snapshot_date']
CATEGORICAL = ['Occupation', 'Credit_Mix', 'Payment_of_Min_Amount', 'Payment_Behaviour']
LABEL = 'label'


def load_training_data(features_path, labels_path):
    features = pd.read_parquet(features_path)
    labels = pd.read_parquet(labels_path)
    df = features.merge(labels, on=KEYS, how='inner')

    numeric_cols, _ = feature_columns(df)
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors='coerce')
    return df


def feature_columns(df):
    cats = [c for c in CATEGORICAL if c in df.columns]
    nums = [c for c in df.columns if c not in KEYS + [LABEL] + cats]
    return nums, cats


def split_out_of_time(df, date_col='snapshot_date', test_frac=0.2, cutoff=None):
    months = sorted(df[date_col].unique())
    if cutoff is None:
        idx = min(int(len(months) * (1 - test_frac)), len(months) - 1)
        cutoff = months[idx]
    train_df = df[df[date_col] < cutoff].copy()
    test_df = df[df[date_col] >= cutoff].copy()
    return train_df, test_df, cutoff


def build_preprocessor(numeric_cols, categorical_cols):
    numeric = Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('scale', StandardScaler()),
    ])
    categorical = Pipeline([
        ('impute', SimpleImputer(strategy='most_frequent')),
        ('encode', OneHotEncoder(handle_unknown='ignore')),
    ])
    return ColumnTransformer([
        ('num', numeric, numeric_cols),
        ('cat', categorical, categorical_cols),
    ])


def build_search(spec, numeric_cols, categorical_cols, cv):
    """Wrap a model spec in its preprocessor and a cross-validated search."""
    pipe = Pipeline([
        ('pre', build_preprocessor(numeric_cols, categorical_cols)),
        ('clf', spec['estimator']),
    ])
    common = dict(scoring='roc_auc', cv=cv, n_jobs=-1, refit=True)
    if spec.get('search') == 'random':
        return RandomizedSearchCV(
            pipe, spec['param_grid'],
            n_iter=spec.get('n_iter', 20), random_state=42, **common)
    return GridSearchCV(pipe, spec['param_grid'], **common)


def clean_params(params):
    """Drop the pipeline step prefixes so the saved params read cleanly."""
    out = {}
    for key, value in params.items():
        name = key.replace('clf__estimator__', '').replace('clf__', '')
        out[name] = value
    return out


def evaluate(model, X, y):
    proba = model.predict_proba(X)[:, 1]
    pred = model.predict(X)
    return {
        'roc_auc': float(roc_auc_score(y, proba)),
        'pr_auc': float(average_precision_score(y, proba)),
        'f1': float(f1_score(y, pred)),
        'precision': float(precision_score(y, pred)),
        'recall': float(recall_score(y, pred)),
        'accuracy': float(accuracy_score(y, pred)),
        'confusion_matrix': confusion_matrix(y, pred).tolist(),
    }


def train_and_select(train_df, test_df, cutoff, out_dir, cv=3):
    numeric_cols, categorical_cols = feature_columns(train_df)
    feature_cols = numeric_cols + categorical_cols

    X_train, y_train = train_df[feature_cols], train_df[LABEL]
    X_test, y_test = test_df[feature_cols], test_df[LABEL]

    fitted, results, best_params = {}, {}, {}
    for spec in all_specs():
        name = spec['name']
        print(f'tuning {name} ...')
        search = build_search(spec, numeric_cols, categorical_cols, cv)
        search.fit(X_train, y_train)

        fitted[name] = search.best_estimator_
        results[name] = evaluate(search.best_estimator_, X_test, y_test)
        # Overfit diagnostic: compare train-fold and cross-val roc_auc against the
        # out-of-time test. A large train-minus-OOT gap means the model memorised the
        # past instead of generalising — watched most closely for the boosted trees.
        results[name]['train_roc_auc'] = evaluate(search.best_estimator_, X_train, y_train)['roc_auc']
        results[name]['cv_roc_auc'] = float(search.best_score_)
        results[name]['roc_auc_gap'] = results[name]['train_roc_auc'] - results[name]['roc_auc']
        best_params[name] = clean_params(search.best_params_)
        print(f"  cv roc_auc={search.best_score_:.3f}  oot roc_auc={results[name]['roc_auc']:.3f}  "
              f"train-oot gap={results[name]['roc_auc_gap']:.3f}  best params={best_params[name]}")

    best = max(results, key=lambda n: (results[n]['roc_auc'], results[n]['pr_auc']))
    save_artifacts(fitted, results, best_params, best, train_df, test_df, feature_cols, cutoff, out_dir)
    return results, best


def save_artifacts(fitted, results, best_params, best, train_df, test_df, feature_cols, cutoff, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    for name, model in fitted.items():
        joblib.dump(model, os.path.join(out_dir, f'{name}.pkl'))
    shutil.copyfile(os.path.join(out_dir, f'{best}.pkl'), os.path.join(out_dir, 'best_model.pkl'))

    with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
        json.dump({'best_model': best, 'best_params': best_params, 'models': results}, f, indent=2)

    save_summary(results, best_params, best, out_dir)

    card = {
        'trained_at': datetime.now().isoformat(timespec='seconds'),
        'label_definition': 'default = overdue_amt > 0 at installment_num == 6 (MOB=6), anchored to application month',
        'split': 'out-of-time by snapshot_date',
        'oot_cutoff': str(cutoff),
        'selection_metric': 'roc_auc (tie-break pr_auc)',
        'best_model': best,
        'best_hyperparameters': best_params,
        'n_train': int(len(train_df)),
        'n_test': int(len(test_df)),
        'train_positive_rate': round(float(train_df[LABEL].mean()), 4),
        'test_positive_rate': round(float(test_df[LABEL].mean()), 4),
        'n_features': len(feature_cols),
        'features': feature_cols,
    }
    with open(os.path.join(out_dir, 'model_card.json'), 'w') as f:
        json.dump(card, f, indent=2)

    _save_plots(fitted, results, test_df[feature_cols], test_df[LABEL], out_dir)


METRIC_COLS = ['roc_auc', 'pr_auc', 'f1', 'precision', 'recall', 'accuracy']


def _format_params(params):
    return ', '.join(f'{k}={v}' for k, v in params.items())


def save_summary(results, best_params, best, out_dir):
    """Write the model comparison as a markdown table and a CSV alongside it."""
    ranked = sorted(results, key=lambda n: results[n]['roc_auc'], reverse=True)

    extra_cols = ['train_roc_auc', 'roc_auc_gap']
    header = ['model'] + METRIC_COLS + extra_cols + ['hyperparameters']
    lines = [
        '# Model comparison (out-of-time test)',
        '',
        f'Best model: **{best}** (selected on roc_auc, tie-break pr_auc).',
        '',
        'train_roc_auc and roc_auc_gap (train minus OOT roc_auc) are an overfit check: '
        'a small gap means the out-of-time score generalises rather than being memorised.',
        '',
        '| ' + ' | '.join(header) + ' |',
        '|' + '---|' * len(header),
    ]
    for name in ranked:
        label = f'{name} (best)' if name == best else name
        scores = [f"{results[name][m]:.3f}" for m in METRIC_COLS]
        extra = [f"{results[name].get(c, float('nan')):.3f}" for c in extra_cols]
        row = [label] + scores + extra + [_format_params(best_params[name])]
        lines.append('| ' + ' | '.join(row) + ' |')
    with open(os.path.join(out_dir, 'summary.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')

    rows = []
    for name in ranked:
        row = {'model': name, 'is_best': name == best}
        row.update({m: results[name][m] for m in METRIC_COLS})
        row['train_roc_auc'] = results[name].get('train_roc_auc')
        row['cv_roc_auc'] = results[name].get('cv_roc_auc')
        row['roc_auc_gap'] = results[name].get('roc_auc_gap')
        row['hyperparameters'] = _format_params(best_params[name])
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, 'summary.csv'), index=False)


def _save_plots(fitted, results, X_test, y_test, out_dir):
    plots = os.path.join(out_dir, 'plots')
    os.makedirs(plots, exist_ok=True)

    plt.figure()
    for name, model in fitted.items():
        proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC={results[name]['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.4)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC curves — out-of-time test')
    plt.legend()
    plt.savefig(os.path.join(plots, 'roc_curves.png'), bbox_inches='tight', dpi=120)
    plt.close()

    plt.figure()
    for name, model in fitted.items():
        proba = model.predict_proba(X_test)[:, 1]
        prec, rec, _ = precision_recall_curve(y_test, proba)
        plt.plot(rec, prec, label=f"{name} (AP={results[name]['pr_auc']:.3f})")
    plt.axhline(float(y_test.mean()), color='k', linestyle='--', alpha=0.4, label='baseline')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall curves — out-of-time test')
    plt.legend()
    plt.savefig(os.path.join(plots, 'pr_curves.png'), bbox_inches='tight', dpi=120)
    plt.close()

    metrics = ['roc_auc', 'pr_auc', 'f1']
    names = list(results)
    x = range(len(names))
    width = 0.25
    plt.figure()
    for i, m in enumerate(metrics):
        plt.bar([p + i * width for p in x], [results[n][m] for n in names], width=width, label=m)
    plt.xticks([p + width for p in x], names, rotation=15)
    plt.ylabel('score')
    plt.title('Model comparison — out-of-time test')
    plt.legend()
    plt.savefig(os.path.join(plots, 'model_comparison.png'), bbox_inches='tight', dpi=120)
    plt.close()
