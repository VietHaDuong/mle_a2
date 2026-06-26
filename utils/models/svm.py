from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV


def spec():
    base = SVC(class_weight='balanced', random_state=42)
    estimator = CalibratedClassifierCV(base, ensemble=False)
    param_grid = {
        'clf__estimator__C': [0.1, 1.0, 10.0],
        'clf__estimator__gamma': ['scale', 'auto'],
        'clf__estimator__kernel': ['rbf'],
    }
    return {
        'name': 'svm',
        'estimator': estimator,
        'param_grid': param_grid,
        'search': 'grid',
    }
