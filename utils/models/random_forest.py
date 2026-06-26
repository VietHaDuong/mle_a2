from sklearn.ensemble import RandomForestClassifier


def spec():
    estimator = RandomForestClassifier(
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
    )
    param_grid = {
        'clf__n_estimators': [200, 400, 600, 800],
        'clf__max_depth': [None, 6, 10, 16, 24],
        'clf__min_samples_leaf': [1, 5, 10, 20],
        'clf__min_samples_split': [2, 10, 20],
        'clf__max_features': ['sqrt', 'log2', 0.5],
    }
    return {
        'name': 'random_forest',
        'estimator': estimator,
        'param_grid': param_grid,
        'search': 'random',
        'n_iter': 30,
    }
