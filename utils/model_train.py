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
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score, precision_score,
    recall_score, accuracy_score, confusion_matrix, roc_curve, precision_recall_curve,
)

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


def build_models(numeric_cols, categorical_cols):
    def pipe(clf):
        return Pipeline([('pre', build_preprocessor(numeric_cols, categorical_cols)), ('clf', clf)])

    return {
        'logistic_regression': pipe(LogisticRegression(class_weight='balanced', max_iter=1000)),
        'random_forest': pipe(RandomForestClassifier(
            n_estimators=300, class_weight='balanced', random_state=42, n_jobs=-1)),
        'svm': pipe(CalibratedClassifierCV(
            SVC(class_weight='balanced', random_state=42), ensemble=False)),
    }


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


def train_and_select(train_df, test_df, cutoff, out_dir):
    numeric_cols, categorical_cols = feature_columns(train_df)
    feature_cols = numeric_cols + categorical_cols

    X_train, y_train = train_df[feature_cols], train_df[LABEL]
    X_test, y_test = test_df[feature_cols], test_df[LABEL]

    fitted, results = {}, {}
    for name, model in build_models(numeric_cols, categorical_cols).items():
        model.fit(X_train, y_train)
        fitted[name] = model
        results[name] = evaluate(model, X_test, y_test)

    best = max(results, key=lambda n: (results[n]['roc_auc'], results[n]['pr_auc']))
    save_artifacts(fitted, results, best, train_df, test_df, feature_cols, cutoff, out_dir)
    return results, best


def save_artifacts(fitted, results, best, train_df, test_df, feature_cols, cutoff, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    for name, model in fitted.items():
        joblib.dump(model, os.path.join(out_dir, f'{name}.pkl'))
    shutil.copyfile(os.path.join(out_dir, f'{best}.pkl'), os.path.join(out_dir, 'best_model.pkl'))

    with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
        json.dump({'best_model': best, 'models': results}, f, indent=2)

    card = {
        'trained_at': datetime.now().isoformat(timespec='seconds'),
        'label_definition': 'default = overdue_amt > 0 at installment_num == 6 (MOB=6), anchored to application month',
        'split': 'out-of-time by snapshot_date',
        'oot_cutoff': str(cutoff),
        'selection_metric': 'roc_auc (tie-break pr_auc)',
        'best_model': best,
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
