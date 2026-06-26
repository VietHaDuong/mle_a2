from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV


def spec():
    base = SVC(class_weight='balanced', random_state=42)
    estimator = CalibratedClassifierCV(base, ensemble=False)
    param_grid = {
        'clf__estimator__C': [0.1, 1.0, 10.0, 100.0],
        'clf__estimator__gamma': ['scale', 'auto', 0.01, 0.1, 1.0],
        'clf__estimator__kernel': ['rbf'],
    }
    # The calibration wrapper refits the SVM many times, so we sample the grid
    # at random and cap the number of combinations instead of trying all 20.
    return {
        'name': 'svm',
        'estimator': estimator,
        'param_grid': param_grid,
        'search': 'random',
        'n_iter': 12,
    }
