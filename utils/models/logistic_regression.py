from sklearn.linear_model import LogisticRegression


def spec():
    estimator = LogisticRegression(
        class_weight='balanced',
        solver='saga',
        max_iter=5000,
    )
    param_grid = {
        'clf__C': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
        'clf__l1_ratio': [0.0, 0.25, 0.5, 0.75, 1.0],
    }
    return {
        'name': 'logistic_regression',
        'estimator': estimator,
        'param_grid': param_grid,
        'search': 'grid',
    }
